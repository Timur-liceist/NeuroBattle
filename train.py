"""Обучение: своя нейросеть у каждого бойца и нейросеть-командир, алгоритм PPO.

    python train.py                    обе команды — нейросети, учатся друг против друга
    python train.py --teams blue       учить только синих, красные — готовый скрипт (--opponent)
    python train.py --resume           продолжить прошлое обучение
    python train.py --eval 40          проверить синих против скрипта на 40 боях
    python train.py --reward win=5 --reward damage=0.02     изменить награды

Остановить можно в любой момент (Ctrl+C): сети сохраняются в models/squad.pt,
ход обучения — в models/squad_log.csv, подробная статистика каждые 100 боёв —
в папке models/squad_stats, полная запись каждого десятого боя — в models/squad_battles. Смотреть на странице: python dashboard.py
"""
import argparse
import itertools
import csv
import json
import random
import shutil
import time
from collections import deque
from pathlib import Path

from neural_units import INFANTRY, MEDICS, Minds, Squad, think

import torch

from battle_log import Trace
from commander import KIND_TEXT, KINDS, LOST_SHARE, VERDICTS, summarize, summary_text
from experiment import append_csv, eval_row, evals_path, log_run
from neurobattle import Game, UnitApi, open_headless
from stats import StatsWriter

# --- Награды ---
REWARDS = {
    # Личные: только бойцу, который это сделал
    "damage": 0.03,      # за 1 HP урона врагу
    "heal": 0.03,        # за 1 HP, вылеченный союзнику
    # Общие: всем бойцам команды (и погибшим) и командиру, только после победы
    "win": 1.0,          # за победу
    "survivors": 1.0,    # если выжили все; выжила половина — половина этого числа
}
# За выполнение рекомендаций командира наград нет. Командир получает только общие.

# --- Бой ---
# Численность команд: случайная [от, до], у обеих одинаковая. Больше INFANTRY и MEDICS нельзя:
# на каждого бойца нужна своя сеть.
SQUADS = {"infantry": [6, INFANTRY], "medics": [2, MEDICS]}
SMALL_ARENA, FULL_ARENA = (800, 500), (1600, 900)
GROW_AT, GROW_BY = 0.6, 0.1   # поле растёт на 10% пути, когда побед в последних боях больше 60%
TANK_LEVEL = 0.5              # танк появляется, когда поле выросло наполовину: иначе он решает исход боя
# Большие карты с танками. Начинаются, когда поле выросло наполовину, и занимают MAP_SHARE боёв
MAPS = {"mine": "Рудник", "salt": "Солеварня", "dome": "Обсерватория", "sawmill": "Лесопилка",
        "greenhouse": "Теплицы", "depot": "Депо", "vineyard": "Виноградник"}
ARENA = "standard"            # «Арена» со случайными укрытиями
MAP_NAMES = {ARENA: "Арена", **MAPS}
MAP_SHARE = 0.85
TICKS, DT = 5, 1 / 30         # сеть решает 6 раз за секунду боя
TIME_LIMIT = 120              # секунд боя, дальше побеждает тот, у кого больше выживших

# --- Обучение ---
ROLLOUT = 128                 # решений в каждой игре между обновлениями бойцов
COMMANDER_BATCH = 200         # рекомендаций между обновлениями командира
GAMMA, LAMBDA = 0.997, 0.95
COMMANDER_GAMMA = 0.97        # решения командира реже, поэтому и множитель другой
EPOCHS, BATCHES, CLIP = 4, 4, 0.2
LEARNING_RATE, ENTROPY = 3e-4, 0.01
TEAM_SIZE = INFANTRY + MEDICS


def arena_size(level):
    """level 0 — маленькое поле, 1 — полное."""
    return [round(a + (b - a) * level) for a, b in zip(SMALL_ARENA, FULL_ARENA)]


OPPONENTS = {"tactic": "visionPatrol", "random": "random", "tank": "tankCrew"}  # шаблоны из игры


def set_opponent(game, teams, opponent):
    """Командой без нейросетей управляет готовый скрипт игры."""
    for team in {"blue", "red"} - set(teams):
        game.admin.setTeamPreset(team, OPPONENTS[opponent])


def winner_of(blue, red, seconds):
    """Исход по числу живых: 'blue', 'red', 'draw' или None, если бой продолжается."""
    if blue and red and seconds < TIME_LIMIT:
        return None
    if blue == red:
        return "draw"
    return "blue" if blue > red else "red"


def choose_map(level, rng=random):
    if level >= TANK_LEVEL and rng.random() < MAP_SHARE:
        return rng.choice(list(MAPS))
    return ARENA


def set_field(game, level, name):
    game.map.loadPreset(name)
    if name == ARENA:  # у больших карт размер свой
        game.map.setSize(*arena_size(level))
    game.admin.setRules({"initialTanks": int(level >= TANK_LEVEL), **SQUADS})


class Battle:
    """Одна невидимая игра."""

    def __init__(self, minds, rewards, level, opponent, lost_share=LOST_SHARE, only_map=None, tracing=False,
                 random_commander=False, forced=False):
        self.tracing = tracing  # записывать ход боя по шагам
        self.rewards, self.level, self.only_map = rewards, level, only_map
        self.squad = Squad(minds, TIME_LIMIT, lost_share, random_commander, forced)
        self.teams = minds.teams
        self.fights = []  # подробные итоги боёв, их забирает take_fights()
        self.game = Game(port=0, open_browser=False, quiet=True)
        self.close_browser = open_headless(self.game.url)
        self.game.start_stepping(self.teams)
        set_opponent(self.game, self.teams, opponent)
        self.reset()

    def close(self):
        self.game.close()
        self.close_browser()

    def reset(self, seed=None):
        if seed is not None:
            self.game.admin.setSeed(seed)
        # При проверке карта зависит от номера боя, поэтому серии одинаковы
        self.map = self.only_map or choose_map(self.level, random if seed is None else random.Random(seed))
        set_field(self.game, self.level, self.map)
        self.game.admin.resetBattle()
        self.game.send_step({}, 0, DT)
        self._read()
        self.started = {team: self.count(team) for team in ("blue", "red")}
        self.soldiers = {}  # id -> что сделал за бой, обе команды
        self.first_loss = ""  # на какой секунде погиб первый
        self.tanks = {}     # id танка -> команда экипажа
        self.tanks_lost = {"blue": 0, "red": 0}
        self.slots = {}     # номер сети -> id
        self._watch()
        self.trace = Trace(self.state, self.squad) if self.tracing else None

    def count(self, team):
        return sum(u.team == team and u.role != "tank" for u in self.squad.units.values())

    def _watch(self):
        """Копит подробности боя для статистики."""
        now = self.state["time"]
        for unit in self.squad.units.values():
            if unit.role != "tank":
                old = self.soldiers.get(unit.id, {"tank_time": 0.0})
                self.soldiers[unit.id] = {**unit.stats, "team": unit.team, "lived": now,
                                          "tank_time": old["tank_time"] + (unit.vehicleId is not None) * TICKS * DT}
        for tank, team in self.tanks.items():
            if tank not in self.squad.units and team:
                self.tanks_lost[team] += 1
        self.tanks = {u.id: u.team for u in self.squad.units.values() if u.role == "tank"}
        self.slots.update({slot: unit.id for slot, (unit, _) in self.squad.mine.items()})
        if self.first_loss == "" and self.count("blue") + self.count("red") < sum(self.started.values()):
            self.first_loss = now

    def _record(self, winner):
        sides = {}
        for team in ("blue", "red"):
            mine = [s for s in self.soldiers.values() if s["team"] == team]
            sides[team] = {"start": self.started[team], "alive": self.count(team),
                           "tanks_lost": self.tanks_lost[team],
                           **{k: sum(s[k] for s in mine) for k in ("damage", "kills", "healed", "tank_time")}}
        fighters = {slot: {**self.soldiers[i], "survived": i in self.squad.units} for slot, i in self.slots.items()}
        return {"map": self.map, "arena": self.state["arena"], "winner": winner, "seconds": self.state["time"],
                "first_loss": self.first_loss, "sides": sides, "fighters": fighters,
                "trace": self.trace}

    def _read(self):
        self.state = self.game.wait_step()
        self.squad.update(self.game.units(self.state), self.state, UnitApi)

    def receive(self):
        """Личные награды бойцов, общие награды команд, исход: 'blue', 'red', 'draw' или None."""
        before = {slot: unit for slot, (unit, _) in self.squad.mine.items()}
        self._read()
        alive = [u.team for u in self.squad.units.values() if u.role != "tank"]
        winner = winner_of(alive.count("blue"), alive.count("red"), self.state["time"])

        self._watch()
        if self.trace:
            self.trace.add(self.state, self.squad)
        if winner:
            self.fights.append(self._record(winner))

        r = self.rewards
        own = [0.0] * len(self.teams) * TEAM_SIZE
        for slot, (new, _) in self.squad.mine.items():
            if slot in before:
                old = before[slot].stats
                own[slot] = (r["damage"] * (new.stats["damage"] - old["damage"])
                             + r["heal"] * (new.stats["healed"] - old["healed"]))
        shared = [r["win"] + r["survivors"] * alive.count(team) / self.started[team] if team == winner else 0.0
                  for team in self.teams]
        if winner:
            for commander in self.squad.commanders:
                commander.radio.close_all()
        return own, shared, winner

    def take_fights(self):
        fights, self.fights = self.fights, []
        return fights

    def take_reports(self):
        reports = [r for c in self.squad.commanders for r in c.radio.take_reports()]
        if self.trace:
            self.trace.add_results(reports)
        return reports


def advantages_of(rewards, values, last, going, gamma):
    """GAE: насколько действие оказалось лучше ожидаемого."""
    result = torch.zeros_like(rewards)
    running = torch.zeros_like(last)
    for t in reversed(range(len(rewards))):
        following = values[t + 1] if t + 1 < len(rewards) else last
        delta = rewards[t] + gamma * following * going[t] - values[t]
        running = delta + gamma * LAMBDA * going[t] * running
        result[t] = running
    return result


class Trainer:
    def __init__(self, minds, battles):
        self.minds, self.battles = minds, battles
        self.unit_opt = torch.optim.Adam(minds.units.parameters(), lr=LEARNING_RATE, eps=1e-5)
        self.commander_opt = torch.optim.Adam(minds.commanders.parameters(), lr=LEARNING_RATE, eps=1e-5)
        self.map_results = deque(maxlen=400)  # (карта, исход)
        self.pending = [[] for _ in battles]  # решения командиров: [данные, награда, продолжается ли бой]

    def collect(self):
        """Играет ROLLOUT решений во всех боях."""
        steps, rewards, going = [], [], []
        outcomes, reports, own_total = [], [], 0.0
        for _ in range(ROLLOUT):
            commands, data, orders = think(self.minds, [b.squad for b in self.battles])
            for i, order in orders.items():
                self.pending[i].append([order, torch.zeros(len(self.minds.teams)), 1.0])
            for battle, c in zip(self.battles, commands):
                battle.game.send_step(c, TICKS, DT)
            results = [b.receive() for b in self.battles]
            steps.append(data)
            going.append([0.0 if winner else 1.0 for *_, winner in results])
            step_rewards = []
            for i, (own, shared, winner) in enumerate(results):
                own_total += sum(own)
                step_rewards.append([o + shared[s // TEAM_SIZE] for s, o in enumerate(own)])
                self.pending[i][-1][1] += torch.tensor(shared)
                reports += self.battles[i].take_reports()
                if winner:
                    self.pending[i][-1][2] = 0.0
                    outcomes.append(winner)
                    self.map_results.append((self.battles[i].map, winner))
                    self.battles[i].reset()
            rewards.append(step_rewards)

        obs, masks, alive, moves, acts, log_prob, values = (torch.stack(x) for x in zip(*steps))
        rewards = torch.tensor(rewards)
        going = torch.tensor(going).unsqueeze(-1)
        with torch.no_grad():
            last = self.minds.units.value(torch.tensor([b.squad.inputs()[0] for b in self.battles]))
        # Погибший не действует, но его награда за победу доходит до его прошлых решений
        adv = advantages_of(rewards, values, last, going, GAMMA)
        data = [x.flatten(0, 1) for x in (obs, masks, alive, moves, acts, log_prob, adv, adv + values)]
        return data, outcomes, reports, own_total

    def improve_units(self, data):
        def evaluate(index):
            move_dist, act_dist = self.minds.units(obs[index], masks[index])
            return (move_dist.log_prob(moves[index]) + act_dist.log_prob(acts[index]),
                    move_dist.entropy() + act_dist.entropy(), self.minds.units.value(obs[index]))

        obs, masks, alive, moves, acts, log_prob, adv, returns = data
        ppo(self.minds.units, self.unit_opt, evaluate, alive.float(), log_prob, adv, returns)

    def improve_commanders(self):
        """Учит командиров, когда накопилось достаточно решений. Возвращает True, если учил."""
        if self.battles[0].squad.random_commander:  # случайного командира учить нечему
            self.pending = [items[-1:] for items in self.pending]
            return False
        if sum(len(p) for p in self.pending) < COMMANDER_BATCH:
            return False
        parts = []
        for i, items in enumerate(self.pending):
            # Последнее решение ещё действует: его награда пока неизвестна
            ready = items if items and items[-1][2] == 0 else items[:-1]
            self.pending[i] = items[len(ready):]
            if not ready:
                continue
            data = [torch.stack(x) for x in zip(*(item[0] for item in ready))]
            rewards = torch.stack([item[1] for item in ready])
            going = torch.tensor([[item[2]] for item in ready])
            values = data[-1]
            last = self.pending[i][0][0][-1] if self.pending[i] else torch.zeros_like(values[0])
            adv = advantages_of(rewards, values, last, going, COMMANDER_GAMMA)
            parts.append(data[:-1] + [adv, adv + values])
        obs, masks, alive, kinds, zones, log_prob, adv, returns = (torch.cat(x) for x in zip(*parts))
        nets = self.minds.commanders

        def evaluate(index):
            dists = nets(obs[index], masks[index])
            return (nets.log_prob(dists, kinds[index], zones[index]),
                    dists[0].entropy() + dists[1].entropy(), nets.value(obs[index]))

        ppo(nets, self.commander_opt, evaluate, alive.float(), log_prob, adv, returns)
        return True


def ppo(nets, optimizer, evaluate, weight, old_log_prob, advantages, returns):
    """Обновление PPO. Потери сетей складываются, поэтому каждая учится только на своём опыте.

    У командира weight и log_prob имеют ещё одно измерение: по бойцам, которым он писал.
    """
    mean, std = advantages.mean(0), advantages.std(0)
    scaled = (advantages - mean) / (std + 1e-6)
    if weight.dim() > scaled.dim():
        scaled = scaled.unsqueeze(-1)
    for _ in range(EPOCHS):
        for index in torch.randperm(len(returns)).chunk(BATCHES):
            log_prob, entropy, value = evaluate(index)
            ratio = (log_prob - old_log_prob[index]).exp()
            policy = torch.min(ratio * scaled[index], ratio.clamp(1 - CLIP, 1 + CLIP) * scaled[index])
            w = weight[index]
            count = w.sum(0).clamp(min=1)
            loss = (-(policy + ENTROPY * entropy) * w).sum(0) / count
            loss = loss.sum() + 0.5 * ((value - returns[index]) ** 2).mean(0).sum()
            optimizer.zero_grad()
            loss.backward()
            clip_each(nets)
            optimizer.step()


def clip_each(nets, limit=0.5):
    """Ограничивает градиент каждой сети отдельно, чтобы они не влияли друг на друга."""
    norm = torch.cat([p.grad.flatten(1) for p in nets.parameters()], 1).norm(dim=1)
    scale = (limit / (norm + 1e-6)).clamp(max=1)
    for p in nets.parameters():
        p.grad *= scale.view(-1, *[1] * (p.dim() - 1))


def play_series(minds, battles, count, lost_share, seed):
    """Играет count одинаковых для всех боёв (seed, seed + 1, ...)."""
    torch.manual_seed(seed)
    random.seed(seed)
    outcomes, survivors, reports, seeds = [], [], [], list(range(seed, seed + count))
    active = battles[:count]
    for battle in active:
        battle.squad.lost_share = lost_share
        battle.reset(seeds.pop(0))
    while active:
        commands, *_ = think(minds, [b.squad for b in active])
        for battle, c in zip(active, commands):
            battle.game.send_step(c, TICKS, DT)
        for battle in list(active):
            winner = battle.receive()[2]
            if winner:
                outcomes.append(winner)
                if winner in battle.teams:
                    survivors.append(battle.count(winner) / battle.started[winner])
                reports += battle.take_reports()
                if seeds:
                    battle.reset(seeds.pop(0))
                else:
                    active.remove(battle)
    return rates_of(outcomes), sum(survivors) / max(1, len(survivors)), reports


def rates_of(outcomes):
    return {k: outcomes.count(k) / max(1, len(outcomes)) for k in ("blue", "red", "draw")}


def show(rates):
    return f"синие {rates['blue']:.0%}, красные {rates['red']:.0%}, ничьи {rates['draw']:.0%}"


def reward_option(text):
    name, _, value = text.partition("=")
    if name not in REWARDS:
        raise argparse.ArgumentTypeError(f"есть только награды: {', '.join(REWARDS)}")
    return name, float(value)


def main():
    parser = argparse.ArgumentParser(description="Обучение бойцов и командира")
    parser.add_argument("--teams", choices=["blue", "red", "both"], default="both",
                        help="кто нейросети; при blue и red другой командой управляет скрипт")
    parser.add_argument("--opponent", choices=OPPONENTS, help="скрипт противника для --eval и --teams blue; по умолчанию tactic")
    parser.add_argument("--minutes", type=float, help="сколько учить; по умолчанию до Ctrl+C")
    parser.add_argument("--games", type=int, default=4, help="сколько боёв идёт одновременно")
    parser.add_argument("--resume", action="store_true", help="продолжить обучение из файла")
    parser.add_argument("--eval", type=int, metavar="N", help="только проверить на N боях")
    parser.add_argument("--level", type=float, help="размер поля: от 0 (800x500) до 1 (1600x900)")
    parser.add_argument("--commander", choices=["trained", "random"],
                        help="random — командир советует наугад (для сравнения); по умолчанию как в файле")
    parser.add_argument("--obey", choices=["free", "forced"],
                        help="forced — бойцы обязаны выполнять советы (для сравнения); по умолчанию как в файле")
    parser.add_argument("--seed", type=int, help="начальное случайное число; при --eval — номер первого боя (1000)")
    parser.add_argument("--checkpoint-every", type=int, default=100, metavar="N",
                        help="сохранять копию сетей каждые N итераций (по умолчанию 100; 0 — не сохранять)")
    parser.add_argument("--stats-every", type=int, default=100, metavar="N",
                        help="сохранять подробную статистику каждые N боёв (по умолчанию 100)")
    parser.add_argument("--log-every", type=int, default=10, metavar="N",
                        help="полностью записывать каждый N-й бой (по умолчанию 10; 0 — не записывать)")
    parser.add_argument("--map", choices=MAP_NAMES, help="играть только на этой карте; по умолчанию — на разных")
    parser.add_argument("--reward", type=reward_option, action="append", default=[], metavar="ИМЯ=ЧИСЛО",
                        help="изменить награду: " + ", ".join(f"{k}={v}" for k, v in REWARDS.items()))
    parser.add_argument("--file", type=Path, default=Path(__file__).with_name("models") / "squad.pt")
    args = parser.parse_args()

    torch.set_num_threads(4)
    if args.seed is None:
        args.seed = 1000 if args.eval else random.SystemRandom().randrange(1, 10 ** 6)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if args.file.exists() and not args.resume and not args.eval:
        parser.error(f"{args.file} уже есть: добавьте --resume, чтобы продолжить, "
                     "или --file с другим именем, чтобы начать заново")
    if args.resume or args.eval:
        minds, saved = Minds.load(args.file, both=args.resume and args.teams == "both")
        if args.resume and len(minds.teams) == 2 and saved["teams"] != minds.teams:
            backup = args.file.with_name(args.file.stem + "_one_team.pt")
            if not backup.exists():
                shutil.copy2(args.file, backup)
                print(f"Прежние сети одной команды сохранены в {backup.name}")
        if args.eval and len(minds.teams) == 2:
            # Друг против друга команды выигрывают примерно поровну, поэтому успехи видны только против скрипта
            minds = minds.side()
    else:
        minds, saved = Minds(["blue", "red"] if args.teams == "both" else [args.teams]), {}
    rewards = {**REWARDS, **dict(args.reward)}
    level = args.level if args.level is not None else saved.get("level", 0.0)

    opponent = args.opponent or saved.get("opponent", "tactic")
    # Условия эксперимента сохраняются в файле модели, чтобы продолжить обучение в тех же
    args.commander = args.commander or saved.get("commander", "trained")
    args.obey = args.obey or saved.get("obey", "free")
    battles, seeds = [], itertools.count(args.seed)

    def open_battles():
        for battle in battles:
            battle.close()
        battles.clear()
        for _ in range(args.games):
            battles.append(Battle(minds, rewards, level, opponent, only_map=args.map,
                                  tracing=not args.eval and args.log_every > 0,
                                  random_commander=args.commander == "random", forced=args.obey == "forced"))
            battles[-1].game.admin.setSeed(next(seeds))

    try:
        open_battles()
        if args.eval:
            evaluate(args, minds, saved, battles, level, opponent)
            return
        train(args, minds, saved, battles, level, opponent, open_battles)
    finally:
        for battle in battles:
            battle.close()


def evaluate(args, minds, saved, battles, level, opponent):
    """Три серии на одних и тех же боях. Результат дописывается в evals.csv."""
    print(f"Карты: {MAP_NAMES[args.map] if args.map else 'разные'}, противник {opponent}, боёв в серии {args.eval}")
    print(f"Командир: {'случайные советы' if args.commander == 'random' else 'обученный'}, "
          f"бойцы: {'обязаны слушаться' if args.obey == 'forced' else 'решают сами'}")
    rows = []
    for name, title, lost in (("with", "С командиром", 0.0), ("without", "Без командира", 1.0),
                              ("obedience", "Измерение послушания, доходит половина советов", 0.5)):
        rates, survivors, reports = play_series(minds, battles, args.eval, lost, args.seed)
        row = eval_row(reports, rates, args.eval, file=args.file.name, iteration=saved.get("update", 0),
                       trained_battles=saved.get("battles", 0), series=name, lost_share=lost,
                       commander=args.commander, obey=args.obey, opponent=opponent, map=args.map or "mix",
                       level=round(level, 2), seed=args.seed, survivors=survivors)
        rows.append(row)
        print(f"{title}: {show(rates)}", end="")
        if name == "obedience":
            total = summarize(reports)
            print(f"\n  выполнено {total['done']:.0%}, без доставки {total['done_lost']:.0%}, "
                  f"послушание {row['obedience']:+.1%} ± {row['obedience_error']:.1%}\n  "
                  + ", ".join(f"{v} {total[v]:.0%}" for v in VERDICTS), flush=True)
        else:
            print(f"; погрешность ±{row['blue_error']:.0%}, выживших при победе {survivors:.0%}", flush=True)
    path = evals_path(args.file)
    try:
        append_csv(path, rows)
        print(f"Записано в {path.name}")
    except PermissionError:
        print(f"Не записано: закройте {path.name} в Excel и повторите")


def fighter_table(names, fights, reports):
    """Средние показатели каждого бойца за последние бои."""
    rows = []
    for slot, name in enumerate(names):
        mine = [f[slot] for f in fights if slot in f]
        orders = summarize([r for r in reports if r.slot == slot])
        count = max(1, len(mine))
        rows.append({"name": name, "battles": len(mine),
                     **{k: sum(f[k] for f in mine) / count for k in ("damage", "kills", "healed", "survived")},
                     "orders": orders["orders"], "done": orders["done"], **{v: orders[v] for v in VERDICTS}})
    return rows


def save_trace(trace, folder, number, update, fight):
    try:
        trace.save(folder, number, update=update, saved=time.strftime("%Y-%m-%d %H:%M:%S"),
                   map=MAP_NAMES[fight["map"]], winner=fight["winner"], seconds=fight["seconds"],
                   sides=fight["sides"])
    except OSError as err:  # например, кончилось место: обучение важнее записи
        print(f"Запись боя {number} не сохранилась: {err}", flush=True)


def write_status(path, status):
    """Снимок для dashboard.py. Если файл сейчас читают, просто пропускаем."""
    part = path.with_suffix(".part")
    try:
        part.write_text(json.dumps(status, ensure_ascii=False), encoding="utf-8")
        part.replace(path)
    except OSError:
        pass


def train(args, minds, saved, battles, level, opponent, open_battles):
    trainer = Trainer(minds, battles)
    if "unit_opt" in saved:
        trainer.unit_opt.load_state_dict(saved["unit_opt"])
        trainer.commander_opt.load_state_dict(saved["commander_opt"])
    update, fought = saved.get("update", 0), saved.get("battles", 0)

    def save():
        part = args.file.with_suffix(".tmp")
        minds.save(part, unit_opt=trainer.unit_opt.state_dict(), commander_opt=trainer.commander_opt.state_dict(),
                   update=update, battles=fought, level=level, opponent=opponent,
                   commander=args.commander, obey=args.obey)
        for attempt in range(20):  # файл может как раз читать play.py
            try:
                part.replace(args.file)
                return
            except PermissionError:
                time.sleep(0.1)
        print("Не удалось обновить файл сетей, попробую при следующем сохранении", flush=True)

    def checkpoint():
        """Копия сетей, которая не перезаписывается: по ним видно, как менялось поведение."""
        folder = args.file.with_name(args.file.stem + "_checkpoints")
        try:
            folder.mkdir(parents=True, exist_ok=True)
            minds.save(folder / f"iter_{update:06d}.pt", update=update, battles=fought, level=level,
                       opponent=opponent, commander=args.commander, obey=args.obey)
        except OSError as err:
            print(f"Копия сетей не сохранилась: {err}", flush=True)

    print("Награды:", ", ".join(f"{k}={v}" for k, v in battles[0].rewards.items()))
    if len(minds.teams) == 1:
        print(f"Противник: скрипт {opponent}")
    print(f"Бойцов: {len(minds.names)}, командиров: {len(minds.teams)}, боёв одновременно: {args.games}. "
          "Ctrl+C — остановить.")
    print(f"Командир: {args.commander}, бойцы: {args.obey}, случайное число: {args.seed}")
    recent, recent_reports = deque(maxlen=100), deque(maxlen=2000)
    args.file.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.file.with_name(args.file.stem + "_log.csv")
    status_path = args.file.with_name(args.file.stem + "_status.json")
    details = StatsWriter(args.file.with_name(args.file.stem + "_stats"), args.stats_every,
                          minds.names, MAP_NAMES, TEAM_SIZE, append=args.resume)
    recent_fights, fought_before, start = deque(maxlen=100), fought, time.time()
    changed = False
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    log_run(args.file, "start", update=update, battles=fought, teams=minds.teams, settings=settings,
            rewards=battles[0].rewards, level=level, opponent=opponent if len(minds.teams) == 1 else None,
            rules={"squads": SQUADS, "time_limit": TIME_LIMIT, "after_time_limit": "больше выживших",
                   "maps": list(MAPS), "map_share": MAP_SHARE, "tank_level": TANK_LEVEL,
                   "small_arena": SMALL_ARENA, "full_arena": FULL_ARENA, "grow_at": GROW_AT, "step_seconds": TICKS * DT},
            learning={"rollout": ROLLOUT, "commander_batch": COMMANDER_BATCH, "gamma": GAMMA, "lambda": LAMBDA,
                      "commander_gamma": COMMANDER_GAMMA, "epochs": EPOCHS, "batches": BATCHES, "clip": CLIP,
                      "learning_rate": LEARNING_RATE, "entropy": ENTROPY})
    if args.checkpoint_every and update == 0:
        checkpoint()  # необученные сети — точка отсчёта

    def report(state):
        reports = list(recent_reports)
        write_status(status_path, {
            "state": state, "time": time.time(), "started": start, "update": update, "battles": fought,
            "battles_now": fought - fought_before, "games": args.games, "teams": minds.teams,
            "opponent": opponent if len(minds.teams) == 1 else None, "rewards": battles[0].rewards,
            "level": level, "arena": arena_size(level), "full_arena": FULL_ARENA, "grow_at": GROW_AT,
            "tanks": level >= TANK_LEVEL, "tank_level": TANK_LEVEL, "squads": SQUADS,
            "maps": [{"name": title, "battles": len(found), **rates_of(found)} for name, title in MAP_NAMES.items()
                     for found in [[w for m, w in trainer.map_results if m == name]]],
            "recent": len(recent), "rates": rates_of(recent), "orders": summarize(reports),
            "kinds": [{"name": KIND_TEXT[k], **summarize([r for r in reports if r.kind == k])} for k in KINDS[1:]],
            "fighters": fighter_table(minds.names, recent_fights, reports)})

    try:
        # utf-8-sig, чтобы Excel правильно показал русские заголовки
        with open(log_path, "a" if args.resume else "w", newline="", encoding="utf-8-sig") as log_file:
            log = csv.writer(log_file)
            if log_file.tell() == 0:
                log.writerow(["update", "battles", "arena_width", "blue_win", "red_win", "draw",
                              "personal_reward", "done", "done_lost", "obedience", *VERDICTS])
            report("training")
            while args.minutes is None or time.time() - start < args.minutes * 60:
                try:
                    data, outcomes, reports, own = trainer.collect()
                except ConnectionError:  # например, компьютер засыпал
                    print("Связь с игрой прервалась, открываю игры заново", flush=True)
                    open_battles()
                    for battle in battles:
                        battle.level = level
                    trainer.pending = [[] for _ in battles]
                    continue
                trainer.improve_units(data)
                trainer.improve_commanders()
                changed = True
                update += 1
                fought += len(outcomes)
                recent.extend(outcomes)
                recent_reports.extend(reports)
                fights = [f for battle in battles for f in battle.take_fights()]
                for number, fight in enumerate(fights, fought - len(fights) + 1):
                    trace = fight.pop("trace")
                    if trace and number % args.log_every == 0:
                        save_trace(trace, args.file.with_name(args.file.stem + "_battles"), number, update, fight)
                recent_fights.extend(f["fighters"] for f in fights)
                details.add(fights, reports, fought, update)
                rates, orders = rates_of(recent), summarize(recent_reports)
                own /= args.games * ROLLOUT * TICKS * DT / 60  # за минуту одного боя
                log.writerow([update, fought, arena_size(level)[0], *(round(v, 3) for v in rates.values()),
                              round(own, 3), *(round(orders[k], 3) for k in
                                               ("done", "done_lost", "obedience", *VERDICTS))])
                log_file.flush()
                report("training")
                if args.checkpoint_every and update % args.checkpoint_every == 0:
                    checkpoint()
                if update % 10 == 0:
                    save()
                    print(f"[{update}] {time.time() - start:.0f} с, боёв {fought}, поле {arena_size(level)[0]} | "
                          f"{show(rates)} | личная награда {own:.2f}/мин\n"
                          f"      командир: {summary_text(orders)}", flush=True)
                # Против рандома считаем победы, при обучении обеих команд — бои без ничьей
                success = rates[minds.teams[0]] if len(minds.teams) == 1 else 1 - rates["draw"]
                if level < 1 and len(recent) >= 50 and success > GROW_AT:
                    level = min(1.0, level + GROW_BY)
                    recent.clear()
                    for battle in battles:
                        battle.level = level  # со следующего боя
                    print(f"Поле выросло до {'x'.join(map(str, arena_size(level)))}", flush=True)
        save()
    except KeyboardInterrupt:
        if changed:
            save()
        print("Остановлено, сети сохранены")
    finally:
        details.save()  # и неполный период тоже
        report("stopped")
        log_run(args.file, "stop", update=update, battles=fought, level=level)


if __name__ == "__main__":
    main()
