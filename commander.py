"""Командир: рекомендации бойцам, канал сообщений и оценка их выполнения.

Командир — отдельная нейросеть. Раз в ORDER_STEPS решений он отправляет каждому
бойцу рекомендацию (Order). Боец получает её как часть того, что видит, и сам
решает, что делать: ни награды за выполнение, ни штрафа за отказ нет.

Как определяется выполнение
---------------------------
1. ФАКТ. На каждом шаге проверяем, соответствует ли поведение рекомендации
   (идёт к точке, стреляет в указанного врага...). Если доля таких шагов не меньше
   DONE_SHARE или цель достигнута, рекомендация выполнена.
2. ВЛИЯНИЕ. Той же сети показываем ту же ситуацию без сообщения и сравниваем
   вероятности действий. Нет разницы — боец не обратил на сообщение внимания.

   выполнил + сообщение повлияло     -> OBEYED   «послушался»
   выполнил + не повлияло            -> COINCIDED «совпало»: сделал бы и так
   не выполнил + сообщение повлияло  -> REFUSED  «отказался»: учёл, но решил иначе
   не выполнил + не повлияло         -> IGNORED  «проигнорировал»

3. КОНТРОЛЬНАЯ ГРУППА. Часть сообщений (LOST_SHARE) случайно не доставляется, но
   выполнение считается и для них. Послушание = доля выполненных среди доставленных
   минус доля среди недоставленных. Ноль — командира не слушают, даже если
   рекомендации часто «выполняются».
"""
import math
import random
from dataclasses import dataclass

ORDER_STEPS = 12     # новая рекомендация каждые 12 решений (2 секунды боя)
LOST_SHARE = 0.15    # доля недоставленных сообщений при обучении и проверке
DONE_SHARE = 0.5     # какая доля шагов должна соответствовать рекомендации
INFLUENCE = 0.02     # с какого изменения вероятностей (KL) считаем, что сообщение повлияло

NONE, MOVE, ATTACK, HOLD, HEAL, TANK = KINDS = range(6)
KIND_TEXT = ["действуй сам", "иди в точку", "атакуй врага", "держи позицию", "вылечи союзника", "займи танк"]
OBEYED, COINCIDED, REFUSED, IGNORED = "послушался", "совпало", "отказался", "проигнорировал"
VERDICTS = [OBEYED, COINCIDED, REFUSED, IGNORED]

COLUMNS, ROWS = 4, 3
ZONES = COLUMNS * ROWS   # поле делится на зоны, командир указывает номер зоны
ORDER_SIZE = 10          # чисел в сообщении для сети бойца
POINT_RADIUS = 70        # «пришёл в точку»
HOLD_RADIUS = 25         # «держит позицию»
MEMORY = 10              # секунд командир помнит замеченного врага


@dataclass
class Order:
    """Сообщение командира бойцу."""
    kind: int
    slot: int                # кому (номер сети)
    time: float              # когда отправлено
    x: float = 0.0
    y: float = 0.0
    target_id: int | None = None
    delivered: bool = True
    sent_x: float = 0.0      # точка в момент отправки
    sent_y: float = 0.0
    seen: bool | None = None  # видел ли боец цель сам; None — у совета нет цели
    # Для оценки выполнения
    steps: int = 0
    matched: int = 0
    reached: bool = False
    influence: float = 0.0   # сумма KL по шагам
    lift: float = 0.0        # сумма log p(действия | с сообщением) - log p(без него)

    def follow(self, units):
        """Точка цели движется вместе с целью."""
        target = units.get(self.target_id)
        if target:
            self.x, self.y = target.x, target.y

    def encode(self, unit, time, vision):
        """Числа, которые получает сеть бойца."""
        kind = [float(self.kind == k) for k in KINDS[1:]]
        dx, dy = self.x - unit.x, self.y - unit.y
        turn = math.atan2(dy, dx) - unit.angle
        return kind + [1.0, math.hypot(dx, dy) / vision, math.cos(turn), math.sin(turn),
                       (time - self.time) / 2]

    def judge_step(self, before, after, units, used_target):
        """Соответствует ли шаг рекомендации. before/after — боец до и после шага."""
        old = math.hypot(self.x - before.x, self.y - before.y)
        now = math.hypot(self.x - after.x, self.y - after.y)
        closer = old - now > 5  # пешком за шаг можно пройти около 22 px, на танке 12
        if self.kind == MOVE:
            self.reached = now <= POINT_RADIUS
            match = closer or self.reached
        elif self.kind == HOLD:
            match = now <= HOLD_RADIUS
        elif self.kind == TANK:
            self.reached = after.vehicleId == self.target_id
            match = closer or self.reached
        else:  # ATTACK, HEAL
            match = used_target == self.target_id or closer
        self.steps += 1
        self.matched += match

    @property
    def share(self):
        return self.matched / self.steps if self.steps else 0.0

    @property
    def done(self):
        return self.reached or self.share >= DONE_SHARE

    @property
    def verdict(self):
        influenced = self.steps and self.influence / self.steps >= INFLUENCE
        if self.done:
            return OBEYED if influenced and self.lift > 0 else COINCIDED
        return REFUSED if influenced else IGNORED

    def text(self):
        if self.kind in (ATTACK, HEAL, TANK):
            return f"{KIND_TEXT[self.kind]} #{self.target_id}"
        if self.kind == MOVE:
            return f"{KIND_TEXT[self.kind]} ({self.x:.0f}, {self.y:.0f})"
        return KIND_TEXT[self.kind]


class Radio:
    """Канал сообщений одной команды: текущие рекомендации и отчёты о прошлых."""

    def __init__(self, lost_share=0.0):
        self.lost_share = lost_share
        self.orders = {}     # номер бойца -> Order
        self.reports = []    # завершённые Order, их забирает take_reports()
        self.last_done = {}  # номер бойца -> выполнил ли прошлую рекомендацию (видит командир)

    def send(self, order):
        self.close(order.slot)
        order.delivered = random.random() >= self.lost_share
        if order.kind != NONE:
            self.orders[order.slot] = order

    def received(self, slot):
        """Что слышит боец."""
        order = self.orders.get(slot)
        return order if order and order.delivered else None

    def close(self, slot):
        """Завершает рекомендацию и записывает, выполнена ли она."""
        order = self.orders.pop(slot, None)
        if order and order.steps >= 3:  # иначе боец погиб раньше, чем успел ответить
            self.reports.append(order)
            self.last_done[slot] = order.share

    def close_all(self):
        for slot in list(self.orders):
            self.close(slot)

    def take_reports(self):
        reports, self.reports = self.reports, []
        return reports


def summarize(reports):
    """Сводка по завершённым рекомендациям."""
    heard = [o for o in reports if o.delivered]
    lost = [o for o in reports if not o.delivered]

    def share(items):
        return sum(o.done for o in items) / len(items) if items else 0.0

    result = {"orders": len(reports), "done": share(heard), "done_lost": share(lost),
              "obedience": share(heard) - share(lost) if heard and lost else 0.0}
    for verdict in VERDICTS:
        result[verdict] = sum(o.verdict == verdict for o in heard) / max(1, len(heard))
    return result


def summary_text(s):
    return (f"рекомендаций {s['orders']}, выполнено {s['done']:.0%} "
            f"(без доставки {s['done_lost']:.0%}, послушание {s['obedience']:+.0%}); "
            + ", ".join(f"{v} {s[v]:.0%}" for v in VERDICTS))


class Commander:
    """Что командир знает о бое и как его выбор становится рекомендациями.

    Он видит только своих бойцов и врагов, которых они замечали за последние 10 секунд.
    """

    def __init__(self, team, slots, enemy_count, lost_share=0.0):
        self.team, self.slots, self.enemy_count = team, slots, enemy_count
        self.radio = Radio(lost_share)
        self.enemies = {}  # id -> (юнит, когда видели)
        self.tanks = {}    # свободные танки, которые видели бойцы

    @staticmethod
    def obs_size(slot_count, enemy_count):
        return 9 * slot_count + 6 * enemy_count + 5

    def look(self, mine, units, time):
        for unit, api in mine.values():
            for enemy in api.getVisibleEnemies():
                self.enemies[enemy.id] = (enemy, time)
            for seen in api.getVisibleUnits():
                if seen.role == "tank":
                    self.tanks[seen.id] = seen
        self.enemies = {i: (u, t) for i, (u, t) in self.enemies.items()
                        if i in units and time - t <= MEMORY}
        # Танк мог занять враг: командир узнаёт об этом, только когда танк снова увидят
        self.tanks = {i: t for i, t in self.tanks.items()
                      if i in units and t.team in (None, self.team) and None in (t.driverId, t.gunnerId)}
        for slot in list(self.radio.orders):
            order = self.radio.orders[slot]
            if slot not in mine:
                self.radio.close(slot)
            elif order.kind in (ATTACK, HEAL) and order.target_id not in units:
                order.reached = order.kind == ATTACK and order.matched > 0  # враг уничтожен
                self.radio.close(slot)
            elif order.kind == ATTACK:
                if order.target_id in self.enemies:
                    seen = self.enemies[order.target_id][0]
                    order.x, order.y = seen.x, seen.y
            else:
                order.follow(units)

    def observe(self, mine, arena, time, time_limit):
        """Возвращает (наблюдение, допустимые виды рекомендаций для каждого бойца)."""
        w, h = arena["width"], arena["height"]
        red = self.team == "red"  # обе команды видят поле так, будто их база слева
        side = -1 if red else 1

        def place(u):
            return [1 - u.x / w, 1 - u.y / h] if red else [u.x / w, u.y / h]

        wounded = [u for u, _ in mine.values() if u.hp < u.maxHp and u.vehicleId is None]
        obs, masks = [], []
        for slot in self.slots:
            if slot not in mine:
                obs += [0.0] * 9
                masks.append([True] + [False] * 5)
                continue
            unit = mine[slot][0]
            on_foot, driver = unit.vehicleId is None, unit.vehicleSeat == "driver"
            obs += [1.0, *place(unit), unit.hp / unit.maxHp,
                    side * math.cos(unit.angle), side * math.sin(unit.angle),
                    float(driver), float(unit.vehicleSeat == "gunner"), self.radio.last_done.get(slot, 0.0)]
            masks.append([True, on_foot or driver,
                          bool(self.enemies) and not driver and (unit.role != "medic" or not on_foot),
                          on_foot or driver,
                          unit.role == "medic" and on_foot and any(u is not unit for u in wounded),
                          on_foot and bool(self.tanks)])
        known = sorted(self.enemies.values(), key=lambda e: e[0].id)[:self.enemy_count]
        for enemy, seen in known:
            obs += [1.0, *place(enemy), enemy.hp / enemy.maxHp,
                    float(enemy.role == "tank"), (time - seen) / MEMORY]
        obs += [0.0] * 6 * (self.enemy_count - len(known))
        tank = next(iter(self.tanks.values()), None)
        obs += [1.0, *place(tank)] if tank else [0.0] * 3
        obs += [time / time_limit, len(mine) / len(self.slots)]
        return obs, masks

    def give_orders(self, mine, kinds, zones, arena, time):
        """Отправляет рекомендации. Возвращает список отправленных."""
        sent = []
        for slot, kind, zone in zip(self.slots, kinds, zones):
            if slot not in mine:
                continue
            unit = mine[slot][0]
            if self.team == "red":  # номера зон тоже считаются от своей базы
                zone = ZONES - 1 - zone
            zone_x = (zone % COLUMNS + 0.5) * arena["width"] / COLUMNS
            zone_y = (zone // COLUMNS + 0.5) * arena["height"] / ROWS
            order = Order(kind, slot, time, zone_x, zone_y)
            if kind == HOLD:
                order.x, order.y = unit.x, unit.y
            elif kind in (ATTACK, HEAL, TANK):
                # Цель — ближайшая к выбранной зоне
                if kind == ATTACK:
                    options = [e for e, _ in self.enemies.values()]
                elif kind == HEAL:
                    options = [u for u, _ in mine.values()
                               if u.hp < u.maxHp and u.vehicleId is None and u is not unit]
                else:
                    options = list(self.tanks.values())
                target = min(options, key=lambda u: math.hypot(u.x - zone_x, u.y - zone_y))
                order.target_id, order.x, order.y = target.id, target.x, target.y
                order.seen = target.id in unit.visibleUnits
            order.sent_x, order.sent_y = order.x, order.y  # дальше точка движется вместе с целью
            self.radio.send(order)
            sent.append(order)
        return sent
