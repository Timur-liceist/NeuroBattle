"""Нейросети юнитов: что юнит видит, что может сделать и сама сеть.

У каждого юнита своя сеть со своими весами. Сеть получает только то, что юнит
видит сам (и помнит), плюс рекомендацию командира, и выбирает два действия:
куда двигаться и что делать. Командир — ещё одна сеть (см. commander.py).
"""
import math
import warnings
from dataclasses import dataclass, field

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")  # NumPy здесь не нужен

import torch
from torch import nn

from commander import (ATTACK, HEAL, HOLD, HOLD_RADIUS, KINDS, MOVE, ORDER_SIZE, ORDER_STEPS, POINT_RADIUS, TANK,
                       ZONES, Commander)

INFANTRY, MEDICS = 12, 4  # самый большой состав команды: столько у неё сетей
SEEN_ENEMIES, SEEN_ALLIES = 5, 4  # сколько ближайших врагов и союзников различает боец
# О себе и стенах 17, враги, союзники, их число 2, танк 4, память 5, рекомендация командира
OBS_SIZE = 17 + 6 * SEEN_ENEMIES + 5 * SEEN_ALLIES + 2 + 4 + 5 + ORDER_SIZE
ENEMIES = INFANTRY + MEDICS + 1  # сколько врагов помещается в сводку командира
MOVES = 11  # 0 — стоять, 1..8 — идти (0°, 45°, ... от взгляда), 9/10 — повернуться
ENTER, LEAVE = SEEN_ENEMIES + 1, SEEN_ENEMIES + 2
ACTS = SEEN_ENEMIES + 3  # 0 — ничего, 1..5 — стрелять в цель / лечить цель, 6 — сесть в танк, 7 — выйти


def unit_names(teams):
    return [f"{team}_{role}_{i + 1}" for team in teams
            for role, count in (("infantry", INFANTRY), ("medic", MEDICS)) for i in range(count)]


def slot_of(unit, units, names):
    """Номер сети юнита. Закрепляется за ним до конца боя."""
    if "slot" not in unit.memory:
        same = sorted(u.id for u in units if u.team == unit.team and u.role == unit.role)
        count = INFANTRY if unit.role == "infantry" else MEDICS
        number = same.index(unit.id) % count + 1
        unit.memory["slot"] = names.index(f"{unit.team}_{unit.role}_{number}")
    return unit.memory["slot"]


def get_targets(unit, api):
    """Ближайшие видимые цели: враги для стрелка, раненые свои для медика."""
    if unit.vehicleSeat == "driver":
        return []
    if unit.role == "medic" and unit.vehicleSeat is None:
        found, limit = [u for u in api.getVisibleAllies() if u.hp < u.maxHp], SEEN_ALLIES
    else:
        found, limit = api.getVisibleEnemies(), SEEN_ENEMIES
    return sorted(found, key=api.distanceTo)[:limit]


def boardable_tank(unit, api):
    tank = api.getNearestVehicle(api.visionRange)
    return tank if tank and api.canSee(tank) else None


def observe(unit, api, time, order=None):
    """Возвращает (наблюдение, допустимые движения, допустимые действия)."""
    vision = api.visionRange
    side = -1 if unit.team == "red" else 1  # обе команды видят поле так, будто их база слева

    def relative(target):
        turn = api.angleTo(target) - unit.angle
        return [1.0, api.distanceTo(target) / vision, math.cos(turn), math.sin(turn)]

    targets = get_targets(unit, api)
    enemies = sorted(api.getVisibleEnemies(), key=api.distanceTo)
    allies = sorted(api.getVisibleAllies(), key=lambda u: (u not in targets, api.distanceTo(u)))
    status = api.getVehicleStatus()
    tank = boardable_tank(unit, api)
    cooldown = status.cooldown if status else unit.cooldown

    obs = [
        unit.hp / unit.maxHp,
        float(unit.role == "medic"),
        float(unit.vehicleSeat == "driver"),
        float(unit.vehicleSeat == "gunner"),
        min(cooldown, 2.0),
        side * math.cos(unit.angle), side * math.sin(unit.angle),
        side * (2 * unit.x / api.arena["width"] - 1), side * (2 * unit.y / api.arena["height"] - 1),
    ]
    reach = 90 if status else 45
    obs += [float(api.isBlockedAhead(unit.angle + k * math.pi / 4, reach)) for k in range(8)]
    for i in range(SEEN_ENEMIES):
        obs += relative(enemies[i]) + [enemies[i].hp / enemies[i].maxHp, float(enemies[i].role == "tank")] \
            if i < len(enemies) else [0.0] * 6
    for i in range(SEEN_ALLIES):
        obs += relative(allies[i]) + [allies[i].hp / allies[i].maxHp] if i < len(allies) else [0.0] * 5
    obs += [len(enemies) / 10, len(allies) / 10]  # все видимые, даже если их больше, чем мест выше
    obs += relative(tank) if tank else [0.0] * 4

    # Память: где последний раз был виден враг
    if enemies:
        unit.memory["enemy"] = (enemies[0], time)
    seen = unit.memory.get("enemy")
    obs += relative(seen[0]) + [min((time - seen[1]) / 10, 1.0)] if seen else [0.0] * 5

    obs += order.encode(unit, time, vision) if order else [0.0] * ORDER_SIZE

    near = tank and api.distanceTo(tank) <= tank.radius + unit.radius + 16
    moves = [unit.vehicleSeat != "gunner" or m in (0, 9, 10) for m in range(MOVES)]
    acts = [True] + [i < len(targets) for i in range(SEEN_ENEMIES)] + [bool(near), status is not None]
    return obs, moves, acts


def steps_toward(unit, api, order):
    """Движения, которые ведут к цели совета. У стены — в обход, в одну и ту же сторону."""
    turn = math.atan2(order.y - unit.y, order.x - unit.x) - unit.angle
    reach = 90 if unit.vehicleId is not None else 45
    side = unit.memory.get("detour", 1)
    ways = []
    for k in range(8):
        off = math.remainder(k * math.pi / 4 - turn, math.tau)
        if not api.isBlockedAhead(unit.angle + k * math.pi / 4, reach):
            # При равных условиях предпочитаем сторону, в которую уже обходим
            ways.append((abs(off) + (0.8 if off * side < 0 else 0), off, k + 1))
    if not ways:
        return list(range(1, 9))
    ways.sort()
    straight = [move for _, off, move in ways if abs(off) <= math.pi / 3]
    if straight:
        return straight
    unit.memory["detour"] = 1 if ways[0][1] > 0 else -1
    return [ways[0][2]]


def obey(unit, api, order, moves, acts):
    """Обязательное послушание: оставляет сети только действия, выполняющие совет.

    Режим для сравнения (H5). В обычном режиме не используется.
    """
    def only(options, allowed):
        kept = [ok and i in allowed for i, ok in enumerate(options)]
        return kept if any(kept) else options

    far = math.hypot(order.x - unit.x, order.y - unit.y)
    go = unit.vehicleSeat != "gunner"
    if order.kind == MOVE:
        if far > POINT_RADIUS and go:
            moves = only(moves, steps_toward(unit, api, order))
    elif order.kind == HOLD:
        if go:
            moves = only(moves, steps_toward(unit, api, order) if far > HOLD_RADIUS else (0, 9, 10))
    elif order.kind in (ATTACK, HEAL):
        ids = [t.id for t in get_targets(unit, api)]
        if order.target_id in ids:
            acts = only(acts, [ids.index(order.target_id) + 1])
        elif go:
            moves = only(moves, steps_toward(unit, api, order))
        if order.kind == HEAL and far > api.healRange - 15 and go:
            moves = only(moves, steps_toward(unit, api, order))
    elif order.kind == TANK and unit.vehicleId is None:
        tank = boardable_tank(unit, api)
        if acts[ENTER] and tank.id == order.target_id:
            acts = only(acts, [ENTER])
        else:
            moves = only(moves, steps_toward(unit, api, order))
    return moves, acts


def act(unit, api, move, action):
    """Превращает выбор сети в команды API. Возвращает id цели, если действие по ней."""
    targets = get_targets(unit, api)
    target = targets[action - 1] if 1 <= action <= len(targets) else None

    if unit.vehicleSeat == "gunner":
        turret = api.getVehicleStatus().turretAngle
        if target:
            angle = api.angleTo(target)
            aimed = abs(math.remainder(angle - turret, math.tau)) < 0.12
            (api.shoot if aimed else api.aimAt)(angle)
        elif move >= 9:
            api.aimAt(turret + (0.8 if move == 10 else -0.8))
    else:
        if 1 <= move <= 8:
            api.move(unit.angle + (move - 1) * math.pi / 4)
        elif move >= 9:
            api.turnTo(unit.angle + (0.6 if move == 10 else -0.6))
        elif target:
            api.turnTo(api.angleTo(target))
        if target and unit.role == "medic":
            api.heal(target)
        elif target:
            api.shoot(api.angleTo(target))

    if action == ENTER:
        tank = boardable_tank(unit, api)
        if tank:
            api.enterVehicle(tank)
    elif action == LEAVE:
        api.exitVehicle()
    return target.id if target else None


class SeparateLinear(nn.Module):
    """Слой для N независимых сетей сразу: у каждой свои веса, обмена между ними нет."""

    def __init__(self, count, inputs, outputs, gain):
        super().__init__()
        weight = torch.stack([nn.init.orthogonal_(torch.empty(outputs, inputs), gain).T
                              for _ in range(count)])
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(torch.zeros(count, outputs))

    def forward(self, x):  # x: [батч, N, входы]
        return torch.einsum("bni,nio->bno", x, self.weight) + self.bias


class SeparateNets(nn.Module):
    """N отдельных сетей, сложенных вместе ради скорости: policy выбирает, value оценивает."""

    def __init__(self, count, inputs, outputs, hidden):
        super().__init__()

        def body(size, gain):
            return nn.Sequential(SeparateLinear(count, inputs, hidden, 2 ** 0.5), nn.Tanh(),
                                 SeparateLinear(count, hidden, hidden, 2 ** 0.5), nn.Tanh(),
                                 SeparateLinear(count, hidden, size, gain))
        self.policy = body(outputs, 0.01)
        self.critic = body(1, 1.0)  # нужна только при обучении

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


def choice(logits, mask):
    return torch.distributions.Categorical(logits=logits.masked_fill(~mask, -1e9))


class UnitNets(SeparateNets):
    """Сети бойцов."""

    def __init__(self, count, hidden=64):
        super().__init__(count, OBS_SIZE, MOVES + ACTS, hidden)

    def forward(self, obs, masks):
        """Распределения движений и действий; недопустимые варианты исключены."""
        logits = self.policy(obs)
        return (choice(logits[..., :MOVES], masks[..., :MOVES]),
                choice(logits[..., MOVES:], masks[..., MOVES:]))


class CommanderNets(SeparateNets):
    """Сети командиров, по одной на команду. Для каждого бойца: вид рекомендации и зона."""

    def __init__(self, teams, slots, hidden=128):
        super().__init__(teams, Commander.obs_size(slots, ENEMIES), slots * (len(KINDS) + ZONES), hidden)
        self.slots = slots

    def forward(self, obs, masks):
        logits = self.policy(obs).unflatten(-1, (self.slots, len(KINDS) + ZONES))
        return (choice(logits[..., :len(KINDS)], masks),
                torch.distributions.Categorical(logits=logits[..., len(KINDS):]))

    @staticmethod
    def log_prob(dists, kinds, zones):
        """Зона учитывается, только если она важна для этого вида рекомендации."""
        uses_zone = (kinds == MOVE) | (kinds == ATTACK) | (kinds == HEAL)
        return dists[0].log_prob(kinds) + dists[1].log_prob(zones) * uses_zone


def widen_view(weights):
    """Переносит сети, которые различали 3 врагов и 2 союзников.

    Новые данные сначала ни на что не влияют (веса 0). Стрелять в 4-ю и 5-ю цель
    новая сеть готова так же, как старая — в 3-ю.
    """
    allies = 17 + 6 * SEEN_ENEMIES
    tail = allies + 5 * SEEN_ALLIES + 2
    places = [*range(17), *range(17, 35), *range(allies, allies + 10), *range(tail, tail + 9 + ORDER_SIZE)]
    actions = [*range(MOVES + 4), *[MOVES + 3] * (SEEN_ENEMIES - 3), MOVES + 4, MOVES + 5]
    result = dict(weights)
    for name in ("units.policy.0.weight", "units.critic.0.weight"):
        old = weights[name]
        result[name] = old.new_zeros(old.shape[0], OBS_SIZE, old.shape[2])
        result[name][:, places] = old
    for name in ("units.policy.4.weight", "units.policy.4.bias"):
        result[name] = weights[name][..., actions]
    return result


def resize_squad(weights, teams, old, fresh):
    """Переносит обученные сети в команду другого размера.

    Новые бойцы получают копии сетей старых бойцов той же роли. Командир советует новичку
    то же, что его образцу, а их собственное состояние сначала не учитывает (веса 0).
    """
    old_infantry, old_medics = old
    old_size = old_infantry + old_medics
    source = [i % old_infantry for i in range(INFANTRY)] + \
             [old_infantry + i % old_medics for i in range(MEDICS)]
    kept = [(new, old_slot) for new, old_slot in enumerate(source)
            if (new if new < INFANTRY else new - INFANTRY) == (old_slot if new < INFANTRY else old_slot - old_infantry)]
    result = {}
    rows = [t * old_size + s for t in range(teams) for s in source]
    for name, value in weights.items():
        if name.startswith("units."):
            result[name] = value[rows]
        elif name.endswith(".0.weight"):  # вход командира: бойцы, враги, остальное
            w = torch.zeros_like(fresh[name])
            for new, slot in kept:
                w[:, 9 * new:9 * new + 9] = value[:, 9 * slot:9 * slot + 9]
            old_enemies = old_size + 1
            count = 6 * min(old_enemies, ENEMIES)
            a, b = 9 * (INFANTRY + MEDICS), 9 * old_size
            w[:, a:a + count] = value[:, b:b + count]
            w[:, -5:] = value[:, -5:]
            result[name] = w
        elif name.startswith("commanders.policy.4."):  # выход командира: по бойцам
            parts = value.unflatten(-1, (old_size, len(KINDS) + ZONES))
            result[name] = parts[..., source, :].flatten(-2)
        else:
            result[name] = value
    return result


def add_team(weights):
    """Вторая команда получает копию сетей первой, дальше они учатся порознь."""
    return {name: torch.cat([value, value]) for name, value in weights.items()}


def without_optimizers(data):
    """Накопленное состояние оптимизаторов к сетям другого размера не подходит."""
    return {k: v for k, v in data.items() if not k.endswith("_opt")}


class Minds(nn.Module):
    """Все сети вместе: бойцы и командиры."""

    def __init__(self, teams):
        super().__init__()
        self.teams, self.names = list(teams), unit_names(teams)
        self.units = UnitNets(len(self.names))
        self.commanders = CommanderNets(len(self.teams), INFANTRY + MEDICS)

    def save(self, path, **extra):
        torch.save({"teams": self.teams, "obs": OBS_SIZE, "squad": [INFANTRY, MEDICS],
                    "weights": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, both=False):
        """Возвращает (сети, содержимое файла). both — добавить вторую команду, если её нет."""
        data = torch.load(path, weights_only=True)
        size = data.get("obs")
        if size not in (OBS_SIZE, 64):
            raise SystemExit(f"{path}: сети от прежней версии (без командира) не подходят, обучите новые")
        if size != OBS_SIZE:
            data["weights"] = widen_view(data["weights"])
            data = without_optimizers(data)
            print(f"Бойцы теперь различают {SEEN_ENEMIES} врагов и {SEEN_ALLIES} союзников, обученное сохранено")
        minds = cls(data["teams"])
        old = tuple(data.get("squad", (5, 2)))
        if old != (INFANTRY, MEDICS):
            data["weights"] = resize_squad(data["weights"], len(data["teams"]), old, minds.state_dict())
            data = without_optimizers(data)
            print(f"Сетей в команде было {sum(old)}, стало {INFANTRY + MEDICS}: новички начинают с опыта старых")
        minds.load_state_dict(data["weights"])
        if both and len(minds.teams) == 1:
            grown = cls(["blue", "red"])
            grown.load_state_dict(add_team(minds.state_dict()))
            print("Вторая команда получила копию обученных сетей первой")
            return grown, without_optimizers(data)
        return minds, data

    def side(self, index=0):
        """Сети только одной команды — чтобы проверить их против скрипта."""
        size = INFANTRY + MEDICS
        one = Minds([self.teams[index]])
        one.load_state_dict({name: value[index * size:(index + 1) * size] if name.startswith("units.")
                             else value[index:index + 1] for name, value in self.state_dict().items()})
        return one


@dataclass
class Squad:
    """Один бой глазами наших сетей. Используется и при обучении, и при показе."""

    minds: Minds
    time_limit: float
    lost_share: float = 0.0
    random_commander: bool = False  # советы наугад (H2)
    forced: bool = False            # бойцы обязаны выполнять советы (H5)
    battle: int | None = None
    mine: dict = field(default_factory=dict)  # номер сети -> (юнит, api)
    choices: dict = field(default_factory=dict)  # последние решения: движение, действие, id цели
    sent: list = field(default_factory=list)     # советы, отправленные на последнем шаге

    def update(self, units, state, make_api):
        """Принимает новое состояние и оценивает, как выполнялись рекомендации."""
        previous, self.mine = self.mine, {}
        self.units, self.state = units, state
        teams, names = self.minds.teams, self.minds.names
        for unit in units.values():
            if unit.team in teams and unit.role != "tank" and hasattr(unit, "visibleUnits"):
                self.mine[slot_of(unit, units.values(), names)] = (unit, make_api(unit, units, state))

        if state["battleId"] != self.battle:
            self.battle, self.step, self.used = state["battleId"], 0, {}
            size = INFANTRY + MEDICS
            self.commanders = [Commander(team, range(i * size, (i + 1) * size), ENEMIES, self.lost_share)
                               for i, team in enumerate(teams)]
        else:
            for commander in self.commanders:
                for slot, order in commander.radio.orders.items():
                    if slot in previous and slot in self.mine:
                        order.judge_step(previous[slot][0], self.mine[slot][0], units, self.used.get(slot))
        for commander in self.commanders:
            commander.look(self.of(commander), units, state["time"])

    def of(self, commander):
        return {s: v for s, v in self.mine.items() if s in commander.slots}

    def command(self, moves, acts, influence, lift):
        """Команды для игры по выбору сетей."""
        commands, self.used, self.choices = {}, {}, {}
        for slot, (unit, api) in self.mine.items():
            self.used[slot] = act(unit, api, moves[slot], acts[slot])
            self.choices[slot] = (moves[slot], acts[slot], self.used[slot])
            commands[unit.id] = api._commands
            order = self.order(slot)
            if order:
                order.influence += influence[slot]
                order.lift += lift[slot]
        self.step += 1
        return commands

    def order(self, slot):
        """Рекомендация, которую слышит боец."""
        return self.commanders[slot // (INFANTRY + MEDICS)].radio.received(slot)

    def inputs(self):
        n = len(self.minds.names)
        obs, masks = [[0.0] * OBS_SIZE] * n, [[True] * (MOVES + ACTS)] * n
        for slot, (unit, api) in self.mine.items():
            order = self.order(slot)
            obs[slot], moves, acts = observe(unit, api, self.state["time"], order)
            if self.forced and order:
                moves, acts = obey(unit, api, order, moves, acts)
            masks[slot] = moves + acts
        return obs, masks, [slot in self.mine for slot in range(n)]


def think(minds, squads):
    """Командиры и бойцы всех боёв принимают решения.

    Возвращает (команды по боям, данные бойцов для обучения, данные командиров {бой: ...}).
    """
    orders = {}
    due = [i for i, s in enumerate(squads) if s.step % ORDER_STEPS == 0]
    for squad in squads:
        squad.sent = []
    with torch.no_grad():
        if due:
            seen = [[c.observe(squads[i].of(c), squads[i].state["arena"], squads[i].state["time"],
                               squads[i].time_limit) for c in squads[i].commanders] for i in due]
            obs = torch.tensor([[t[0] for t in s] for s in seen])
            masks = torch.tensor([[t[1] for t in s] for s in seen])
            if squads[0].random_commander:  # любой возможный совет с равной вероятностью
                dists = (choice(torch.zeros(masks.shape), masks),
                         torch.distributions.Categorical(logits=torch.zeros(*masks.shape[:-1], ZONES)))
            else:
                dists = minds.commanders(obs, masks)
            kinds, zones = dists[0].sample(), dists[1].sample()
            log_prob = minds.commanders.log_prob(dists, kinds, zones)
            value = minds.commanders.value(obs)
            for k, i in enumerate(due):
                squad = squads[i]
                alive = []
                for c, ks, zs in zip(squad.commanders, kinds[k].tolist(), zones[k].tolist()):
                    squad.sent += c.give_orders(squad.of(c), ks, zs, squad.state["arena"], squad.state["time"])
                    alive.append([slot in squad.mine for slot in c.slots])
                orders[i] = (obs[k], masks[k], torch.tensor(alive), kinds[k], zones[k], log_prob[k], value[k])

        seen = [s.inputs() for s in squads]
        obs, masks, alive = (torch.tensor(x) for x in zip(*seen))
        move_dist, act_dist = minds.units(obs, masks)
        moves, acts = move_dist.sample(), act_dist.sample()
        log_prob = move_dist.log_prob(moves) + act_dist.log_prob(acts)
        value = minds.units.value(obs)

        # Что сети сделали бы без сообщения командира
        silent = obs.clone()
        silent[..., -ORDER_SIZE:] = 0
        silent_move, silent_act = minds.units(silent, masks)
        kl = torch.distributions.kl_divergence
        influence = kl(move_dist, silent_move) + kl(act_dist, silent_act)
        lift = log_prob - silent_move.log_prob(moves) - silent_act.log_prob(acts)

    commands = [s.command(*x) for s, *x in
                zip(squads, moves.tolist(), acts.tolist(), influence.tolist(), lift.tolist())]
    return commands, (obs, masks, alive, moves, acts, log_prob, value), orders
