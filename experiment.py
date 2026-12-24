"""Журналы для статьи: проверки моделей и настройки запусков.

    models/evals.csv        каждая серия боёв из --eval отдельной строкой
    models/<модель>_runs.jsonl   настройки и правила каждого запуска обучения
"""
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import commander
from commander import VERDICTS, summarize

HERE = Path(__file__).parent
CODE = ["tank_final.html", "neurobattle.py", "neural_units.py", "commander.py", "train.py"]


def code_version():
    """Отпечаток кода: одинаковый — значит, правила и сети одинаковые."""
    digest = hashlib.sha1()
    for name in CODE:
        digest.update((HERE / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:10]


def share_error(share, count):
    """Погрешность доли (95%). Поправка Агрести — Коулла: при 0% и 100% она не равна нулю."""
    share = (share * count + 2) / (count + 4)
    return 1.96 * math.sqrt(share * (1 - share) / (count + 4))


def obedience_of(reports, threshold=None):
    """Послушание; threshold — другая доля шагов, при которой совет считается выполненным."""
    def share(items):
        done = [o.done if threshold is None else o.reached or o.share >= threshold for o in items]
        return sum(done) / len(done) if done else None

    heard = share([o for o in reports if o.delivered])
    lost = share([o for o in reports if not o.delivered])
    return None if heard is None or lost is None else heard - lost


def obedience_error(reports):
    """Погрешность послушания (95%). Советы считаются независимыми, на деле она чуть больше."""
    parts = []
    for delivered in (True, False):
        items = [o.done for o in reports if o.delivered == delivered]
        if not items:
            return None
        share = sum(items) / len(items)
        parts.append(share * (1 - share) / len(items))
    return 1.96 * math.sqrt(sum(parts))


def eval_row(reports, rates, count, **info):
    """Строка журнала проверок."""
    total = summarize(reports)
    row = {"date": time.strftime("%Y-%m-%d %H:%M"), "code": code_version(), **info, "battles": count,
           **{k: rates[k] for k in ("blue", "red", "draw")}, "blue_error": share_error(rates["blue"], count),
           "orders": total["orders"], "done": total["done"], "done_lost": total["done_lost"],
           "obedience": obedience_of(reports), "obedience_error": obedience_error(reports),
           # Не зависит ли вывод от порога «выполнено»
           "obedience_40": obedience_of(reports, 0.4), "obedience_60": obedience_of(reports, 0.6),
           # H4: видел ли боец цель совета сам в момент отправки
           "obedience_seen": obedience_of([o for o in reports if o.seen is True]),
           "obedience_unseen": obedience_of([o for o in reports if o.seen is False]),
           **{v: total[v] for v in VERDICTS}}
    return {k: "" if v is None else round(v, 4) if isinstance(v, float) else v for k, v in row.items()}


def append_csv(path, rows):
    """Дописывает строки. Если набор столбцов изменился, прежний файл остаётся под другим именем."""
    if not rows:
        return
    fields = list(rows[0])
    if path.exists():
        with open(path, encoding="utf-8-sig", newline="") as file:
            old = next(csv.reader(file), None)
        if old != fields:
            number = 1
            while (kept := path.with_name(f"{path.stem}_old{number}.csv")).exists():
                number += 1
            path.rename(kept)
            print(f"Набор столбцов изменился: прежние данные остались в {kept.name}", flush=True)
    fresh = not path.exists()
    with open(path, "a", newline="", encoding="utf-8-sig" if fresh else "utf-8") as file:
        table = csv.DictWriter(file, fields)
        if fresh:
            table.writeheader()
        table.writerows(rows)


def evals_path(model):
    """Общий журнал проверок: и для самой модели, и для её копий по итерациям."""
    folder = model.parent
    return (folder.parent if folder.name.endswith("_checkpoints") else folder) / "evals.csv"


def log_run(model, event, **info):
    """Строка о начале или конце запуска обучения."""
    line = {"event": event, "date": time.strftime("%Y-%m-%d %H:%M:%S"), "code": code_version(), **info,
            "obedience_rules": {k: getattr(commander, k) for k in
                                ("ORDER_STEPS", "LOST_SHARE", "DONE_SHARE", "INFLUENCE", "POINT_RADIUS",
                                 "HOLD_RADIUS", "MEMORY")}}
    with open(model.with_name(model.stem + "_runs.jsonl"), "a", encoding="utf-8") as file:
        file.write(json.dumps(line, ensure_ascii=False) + "\n")
