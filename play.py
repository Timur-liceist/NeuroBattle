"""Просмотр боёв на последней итерации обучения.

Бои идут один за другим. Перед каждым подхватываются свежие сети, если train.py
их сохранил, поэтому просмотр можно оставить открытым на всё время обучения.

    python play.py                     сети из models/squad.pt
    python play.py models/другие.pt

Рекомендации командира видны линиями на поле и строками во вкладке «Рация».
"""
import io
import sys
import time
from pathlib import Path

from neural_units import Minds, Squad, think

from commander import COINCIDED, IGNORED, OBEYED, REFUSED
from neurobattle import Game, UnitApi
from train import DT, TICKS, MAP_NAMES, TIME_LIMIT, choose_map, set_field, set_opponent, winner_of

# Решения принимаются с той же частотой, что и при обучении
HZ = 1 / (TICKS * DT)
PAUSE = 4  # секунд между боями
COLORS = {OBEYED: "#34d399", COINCIDED: "#94a3b8", REFUSED: "#f87171", IGNORED: "#fbbf24"}
TEAM_COLORS = {"blue": "#60a5fa", "red": "#fca5a5"}
TEAM_TEXT = {"blue": "синий", "red": "красный"}
ROLE_TEXT = {"infantry": "пехотинец", "medic": "медик"}


def name_text(name):
    team, role, number = name.split("_")
    return f"{TEAM_TEXT[team]} {ROLE_TEXT[role]} {number}"


class Show:
    """Бои подряд. Перед каждым боем подхватывает последние сохранённые сети."""

    def __init__(self, path):
        self.path = path
        self.game = None
        self.score = {"blue": 0, "red": 0, "draw": 0}
        self.changed = None
        self.battle = None     # какой бой идёт
        self.finished = None   # когда закончился
        self.result = ""
        self.load()

    def load(self):
        """Читает файл, если train.py его обновил. Возвращает True, если сети новые."""
        changed = self.path.stat().st_mtime
        if changed == self.changed:
            return False
        # Читаем сразу целиком, чтобы не мешать train.py сохранять
        self.minds, self.saved = Minds.load(io.BytesIO(self.path.read_bytes()))
        self.changed = changed
        self.names = [name_text(n) for n in self.minds.names]
        print(f"Итерация {self.saved.get('update', 0)}, обучались {self.saved.get('battles', 0)} боёв")
        return True

    def start(self, game):
        """Новый бой на свежих сетях."""
        self.game = game
        try:
            self.load()
        except (OSError, RuntimeError) as err:
            print(f"Новые сети пока не прочитались, играют прежние: {err}")
        game.set_teams(self.minds.teams, HZ)
        set_opponent(game, self.minds.teams, self.saved.get("opponent", "tactic"))
        level = self.saved.get("level", 1.0)
        self.map = choose_map(level)
        set_field(game, level, self.map)
        self.squad = Squad(self.minds, TIME_LIMIT, random_commander=self.saved.get("commander") == "random",
                           forced=self.saved.get("obey") == "forced")
        game.admin.resetBattle()

    def title(self):
        score = f"синие {self.score['blue']} : {self.score['red']} красные"
        if self.score["draw"]:
            score += f", ничьих {self.score['draw']}"
        return f"Итерация {self.saved.get('update', 0)} · {MAP_NAMES[self.map]} · {score}{self.result}"

    def check_end(self, units, state):
        """Засчитывает исход и через несколько секунд начинает следующий бой."""
        if state["battleId"] != self.battle:  # новый бой, в том числе по кнопке в игре
            self.battle, self.finished, self.result = state["battleId"], None, ""
        if self.finished is None:
            alive = [u.team for u in units.values() if u.role != "tank"]
            blue, red = alive.count("blue"), alive.count("red")
            winner = winner_of(blue, red, state["time"])
            if winner is None:
                return
            self.score[winner] += 1
            self.result = " · " + {"blue": "победили синие", "red": "победили красные", "draw": "ничья"}[winner]
            if blue and red:
                self.result += f" по выжившим, {blue} : {red}"
            self.finished = time.monotonic()
        elif time.monotonic() - self.finished > PAUSE:
            self.start(self.game)

    def on_state(self, units, state):
        if state["paused"]:
            self.game.show_radio([], [], self.title() + " · пауза")
            return {}
        self.check_end(units, state)
        if state["battleId"] != self.battle or self.finished is not None:
            self.game.show_radio([], [], self.title())
            return {}
        squad, names = self.squad, self.names
        squad.update(units, state, UnitApi)
        if not squad.mine:
            return {}
        (commands,), _, new_orders = think(self.minds, [squad])

        lines, lights = [], []
        for commander in squad.commanders:
            radio = commander.radio
            for order in radio.take_reports():
                lines.append({"color": COLORS[order.verdict],
                              "text": f"{state['time']:.0f} с  {names[order.slot]}: {order.verdict} "
                                      f"({order.text()}, соответствие {order.share:.0%})"})
            for slot, order in radio.orders.items():
                if slot in squad.mine:
                    lights.append({"unitId": squad.mine[slot][0].id, "x": order.x, "y": order.y,
                                   "text": order.text(), "color": TEAM_COLORS[commander.team]})
                    if new_orders:
                        lines.append({"color": TEAM_COLORS[commander.team],
                                      "text": f"{state['time']:.0f} с  👑 → {names[slot]}: {order.text()}"})
        self.game.show_radio(lights, lines, self.title())
        return commands


def main():
    args = [a for a in sys.argv[1:] if a != "--no-browser"]
    path = Path(args[0]) if args else Path(__file__).with_name("models") / "squad.pt"
    if not path.exists():
        sys.exit(f"Нет файла {path}: сначала запустите train.py")
    show = Show(path)
    try:
        game = Game(open_browser="--no-browser" not in sys.argv)
    except OSError:
        sys.exit("Просмотр уже запущен (или работает example_bot.py). Откройте http://127.0.0.1:8765/?python")
    game.run(teams=show.minds.teams, on_state=show.on_state, on_start=show.start, hz=HZ)


if __name__ == "__main__":
    main()
