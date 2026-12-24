"""Подробная статистика обучения: каждые N боёв дописывается в таблицы CSV.

Папка models/<модель>_stats/, файлы открываются в Excel:
    battles.csv   каждый бой отдельной строкой
    maps.csv      итоги по картам за период
    fighters.csv  каждый боец за период
    orders.csv    советы командиров по видам за период

Период — N боёв, данные разных периодов не пересекаются. Столбец battles — номер
последнего боя периода, по нему таблицы связываются между собой.
"""
import time

from commander import KIND_TEXT, KINDS, VERDICTS, summarize
from experiment import append_csv, obedience_of

TEAMS = ("blue", "red")
TOTALS = ("damage", "kills", "healed")


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


class StatsWriter:
    def __init__(self, folder, every, names, map_names, team_size, append):
        self.folder, self.every, self.names = folder, every, names
        self.map_names, self.team_size = map_names, team_size
        self.battles, self.reports = [], []
        self.queue = []  # что не удалось записать
        if not append and folder.exists():
            for file in folder.glob("*.csv"):  # новое обучение начинает таблицы заново
                file.unlink()

    def add(self, battles, reports, number, update):
        """number — сколько боёв сыграно всего, update — номер обновления сетей."""
        for i, battle in enumerate(battles):
            self.battles.append({"number": number - len(battles) + i + 1, "update": update, **battle})
        self.reports += reports
        if len(self.battles) >= self.every:
            self.save()

    def save(self):
        """Дописывает накопленное. Если таблица открыта в Excel, попробует в следующий раз."""
        if not self.battles:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        # Незаписанные таблицы остаются в очереди, записанные второй раз не пишутся
        self.queue += [("battles", self.battle_rows()), ("maps", self.map_rows()),
                       ("fighters", self.fighter_rows()), ("orders", self.order_rows())]
        first, last = self.battles[0]["number"], self.battles[-1]["number"]
        self.battles, self.reports = [], []
        left = []
        for name, rows in self.queue:
            try:
                self.append(name, rows)
            except PermissionError:
                left.append((name, rows))
        self.queue = left
        if left:
            print(f"Статистика: {', '.join(sorted({n for n, _ in left}))}.csv заняты другой программой, "
                  "допишу позже", flush=True)
        else:
            print(f"Подробная статистика боёв {first}–{last} сохранена в {self.folder.name}", flush=True)

    def append(self, name, rows):
        append_csv(self.folder / f"{name}.csv", [
            {k: "" if v is None else round(v, 3) if isinstance(v, float) else v for k, v in row.items()}
            for row in rows])

    def period(self):
        return {"battles": self.battles[-1]["number"], "update": self.battles[-1]["update"]}

    def battle_rows(self):
        now = time.strftime("%Y-%m-%d %H:%M")
        rows = []
        for b in self.battles:
            row = {"battle": b["number"], "update": b["update"], "saved": now, "map": self.map_names[b["map"]],
                   "width": b["arena"]["width"], "height": b["arena"]["height"], "winner": b["winner"],
                   "seconds": b["seconds"], "first_loss": b["first_loss"]}
            for team in TEAMS:
                side = b["sides"][team]
                row.update({f"{team}_{k}": side[k] for k in
                            ("start", "alive", *TOTALS, "tank_time", "tanks_lost")})
            rows.append(row)
        return rows

    def map_rows(self):
        rows = []
        for key, title in self.map_names.items():
            found = [b for b in self.battles if b["map"] == key]
            if not found:
                continue
            row = {**self.period(), "map": title, "played": len(found)}
            for result in (*TEAMS, "draw"):
                row[f"{result}_share"] = mean(b["winner"] == result for b in found)
            row["seconds"] = mean(b["seconds"] for b in found)
            row["first_loss"] = mean(b["first_loss"] for b in found if b["first_loss"] != "")
            for team in TEAMS:
                sides = [b["sides"][team] for b in found]
                row[f"{team}_survival"] = mean(s["alive"] / s["start"] for s in sides)
                row.update({f"{team}_{k}": mean(s[k] for s in sides) for k in (*TOTALS, "tank_time")})
            rows.append(row)
        return rows

    def fighter_rows(self):
        rows = []
        for slot, name in enumerate(self.names):
            found = [b["fighters"][slot] for b in self.battles if slot in b["fighters"]]
            orders = summarize([r for r in self.reports if r.slot == slot])
            team, role, _ = name.split("_")
            rows.append({**self.period(), "fighter": name, "team": team, "role": role, "played": len(found),
                         **{k: mean(f[k] for f in found) for k in (*TOTALS, "survived", "lived", "tank_time")},
                         "orders": orders["orders"], "done": orders["done"], "obedience": orders["obedience"],
                         **{v: orders[v] for v in VERDICTS}})
        return rows

    def order_rows(self):
        rows = []
        teams = [name.split("_")[0] for name in self.names[::self.team_size]]
        for i, team in enumerate(teams):
            mine = [r for r in self.reports if r.slot // self.team_size == i]
            for kind in (None, *KINDS[1:]):
                found = summarize([r for r in mine if kind in (None, r.kind)])
                rows.append({**self.period(), "team": team, "order": "все" if kind is None else KIND_TEXT[kind],
                             "sent": found["orders"], "done": found["done"], "done_lost": found["done_lost"],
                             "obedience": found["obedience"],
                             "obedience_seen": obedience_of([r for r in mine if kind in (None, r.kind) and r.seen is True]),
                             "obedience_unseen": obedience_of([r for r in mine if kind in (None, r.kind) and r.seen is False]),
                             **{v: found[v] for v in VERDICTS}})
        return rows
