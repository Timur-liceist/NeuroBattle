"""Полная запись боя: каждые 1/6 секунды — где каждый боец, что решил, какой совет получил.

train.py сохраняет так каждый десятый бой в models/<модель>_battles/battle_001190.jsonl.gz.
Развернуть запись в таблицы для Excel:

    python battle_log.py 1190                 бой из models/squad_battles
    python battle_log.py путь/к/файлу.jsonl.gz

Рядом появятся battle_001190_units.csv (каждый боец в каждый момент) и
battle_001190_orders.csv (советы командиров и реакция на них).

Устройство файла: первая строка — описание боя, дальше по строке на момент времени.
Пули в запись не входят: видно, кто в кого решил стрелять, и сколько урона нанёс.
"""
import csv
import gzip
import json
import sys
from pathlib import Path

UNIT_FIELDS = ["id", "x", "y", "hp", "angle", "weapon", "tank", "damage", "kills", "healed"]
CHOICE_FIELDS = ["id", "move", "action", "target"]
ORDER_FIELDS = ["to", "kind", "x", "y", "target", "delivered"]
RESULT_FIELDS = ["to", "kind", "delivered", "share", "done", "influence", "lift", "verdict", "seen"]


class Trace:
    """Копит запись одного боя."""

    def __init__(self, state, squad):
        nets = {unit.id: squad.minds.names[slot] for slot, (unit, _) in squad.mine.items()}
        self.ids = {slot: unit.id for slot, (unit, _) in squad.mine.items()}
        self.header = {
            "arena": state["arena"], "obstacles": state["obstacles"],
            "units": [{"id": u.id, "team": u.team, "role": u.role, "maxHp": u.maxHp, "net": nets.get(u.id)}
                      for u in squad.units.values()],
            "fields": {"units": UNIT_FIELDS, "choices": CHOICE_FIELDS, "orders": ORDER_FIELDS,
                       "results": RESULT_FIELDS}}
        self.obstacles = {o["id"]: o["hp"] for o in state["obstacles"]}
        self.frames = []
        self.add(state, squad)

    def add(self, state, squad):
        """Новый момент времени. Решения, принятые в прошлый момент, дописываются к нему."""
        if self.frames:
            last = self.frames[-1]
            last["choices"] = [[self.ids[s], *c] for s, c in squad.choices.items()]
            if squad.sent:
                last["orders"] = [[self.ids[o.slot], o.kind, round(o.sent_x), round(o.sent_y), o.target_id, o.delivered]
                                  for o in squad.sent]
        frame = {"t": round(state["time"], 2), "units": [
            [u.id, round(u.x), round(u.y), round(u.hp, 1), round(u.angle, 2), round(
                u.turretAngle if u.role == "tank" else u.weaponAngle, 2), u.vehicleId,
             round(u.stats["damage"]), u.stats["kills"], round(u.stats["healed"], 1)]
            for u in squad.units.values()]}
        now = {o["id"]: o["hp"] for o in state["obstacles"]}
        changed = [[i, now.get(i, 0)] for i, hp in self.obstacles.items() if now.get(i, 0) != hp]
        if changed:  # [номер стены, прочность]; 0 — разрушена
            frame["obstacles"] = changed
            self.obstacles = now
        self.frames.append(frame)

    def add_results(self, reports):
        if reports:
            self.frames[-1].setdefault("results", []).extend(
                [self.ids[r.slot], r.kind, r.delivered, round(r.share, 2), r.done,
                 round(r.influence / r.steps, 4), round(r.lift / r.steps, 4), r.verdict, r.seen] for r in reports)

    def save(self, folder, number, **info):
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"battle_{number:06d}.jsonl.gz"
        part = path.with_suffix(".part")
        with gzip.open(part, "wt", encoding="utf-8") as file:
            for line in ({"battle": number, **info, **self.header}, *self.frames):
                file.write(json.dumps(line, ensure_ascii=False, separators=(",", ":")) + "\n")
        part.replace(path)
        return path


def read(path):
    """Возвращает (описание боя, список моментов)."""
    with gzip.open(path, "rt", encoding="utf-8") as file:
        header, *frames = map(json.loads, file)
    return header, frames


def export(path):
    from commander import KIND_TEXT

    header, frames = read(path)
    info = {u["id"]: u for u in header["units"]}
    moves = ["стоит", *(f"идёт {a}°" for a in range(0, 360, 45)), "поворот влево", "поворот вправо"]

    def who(i):
        unit = info.get(i)
        return "" if unit is None else unit["net"] or f"{unit['team'] or 'neutral'}_{unit['role']}_{i}"

    def action_text(unit, action):
        if action == 0:
            return ""
        if action <= 5:
            return "лечит" if unit["role"] == "medic" else "стреляет"
        return "садится в танк" if action == 6 else "выходит из танка"

    units, orders = [], []
    for frame in frames:
        choices = {c[0]: c[1:] for c in frame.get("choices", [])}
        for row in frame["units"]:
            unit = info[row[0]]
            move, action, target = choices.get(row[0], (None, 0, None))
            units.append({"time": frame["t"], "unit": who(row[0]), "team": unit["team"] or "", "role": unit["role"],
                          **dict(zip(UNIT_FIELDS, row)), "tank": who(row[6]),
                          "move": "" if move is None else moves[move], "action": action_text(unit, action),
                          "target": who(target)})
        for to, kind, x, y, target, delivered in frame.get("orders", []):
            orders.append({"time": frame["t"], "event": "совет", "unit": who(to), "order": KIND_TEXT[kind],
                           "x": x, "y": y, "target": who(target), "delivered": delivered})
        for result in frame.get("results", []):
            to, kind, delivered, share, done, influence, lift, verdict, *seen = result
            orders.append({"time": frame["t"], "event": "итог", "unit": who(to), "order": KIND_TEXT[kind],
                           "delivered": delivered, "share": share, "done": done, "influence": influence,
                           "lift": lift, "verdict": verdict if delivered else "не дошёл", "seen": seen[0] if seen else None})

    base = path.name.removesuffix(".jsonl.gz")
    for name, rows, fields in (
            ("units", units, list(units[0])),
            ("orders", orders, ["time", "event", "unit", "order", "x", "y", "target", "delivered",
                                "share", "done", "influence", "lift", "verdict", "seen"])):
        target = path.with_name(f"{base}_{name}.csv")
        with open(target, "w", newline="", encoding="utf-8-sig") as file:
            table = csv.DictWriter(file, fields)
            table.writeheader()
            table.writerows(rows)
        print(f"{target}: строк {len(rows)}")
    print(f"Бой {header['battle']}, карта {header['map']}, победитель {header['winner']}, "
          f"{header['seconds']:.0f} с, итерация {header['update']}")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path = Path(sys.argv[1])
    if sys.argv[1].isdigit():
        path = Path(__file__).parent / "models" / "squad_battles" / f"battle_{int(sys.argv[1]):06d}.jsonl.gz"
    if not path.exists():
        saved = sorted(p.name[7:13].lstrip("0") for p in path.parent.glob("battle_*.jsonl.gz"))
        sys.exit(f"Нет файла {path}\nСохранены бои: {', '.join(saved[-20:]) or 'пока нет'}")
    export(path)


if __name__ == "__main__":
    main()
