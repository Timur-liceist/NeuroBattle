"""Управление игрой NeuroBattle из Python. Нужна только стандартная библиотека.

    from neurobattle import Game

    def update(unit, api):
        enemy = api.getNearestVisibleEnemy()
        if enemy:
            api.shoot(api.angleTo(enemy))

    Game().run(blue=update)

Имена методов те же, что в JavaScript-версии (вкладка «Справка API» в игре).
Углы в радианах, координаты в игровых пикселях, (0, 0) — левый верхний угол.
"""
import base64
import hashlib
import itertools
import json
import math
import os
import queue
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import webbrowser
from pathlib import Path

DEFAULT_PAGE = Path(__file__).with_name("tank_final.html")


REPLACED = 4001  # код закрытия: игру открыли в другой вкладке


class GameError(Exception):
    """Игра отклонила вызов game.map / game.admin."""


class Unit:
    """Снимок юнита: id, team, role, x, y, radius, hp, maxHp, angle, weaponAngle,
    cooldown, vehicleId, vehicleSeat, stats (damage, kills, healed)... memory — ваш словарь, живёт до конца боя."""

    def __init__(self, data, memory):
        self.__dict__.update(data)
        self.memory = memory

    def __repr__(self):
        return f"<{self.team} {self.role} #{self.id} hp={self.hp:.0f} ({self.x:.0f}, {self.y:.0f})>"


class UnitApi:
    """Сенсоры и команды одного юнита."""

    def __init__(self, unit, units, state):
        self._unit = unit
        self._units = units
        self._obstacles = state["obstacles"]
        self._commands = []
        self.arena = state["arena"]
        self.visionHalfAngle = unit.visionHalfAngle
        for name, value in state["rules"].items():
            setattr(self, name, value)

    # --- Команды. Действуют, пока update() не вернёт новые ---
    def move(self, angle, speed=1):
        self._commands.append(["move", float(angle), float(speed)])

    def moveTo(self, x, y, speed=1):
        self._commands.append(["moveTo", float(x), float(y), float(speed)])

    def turnTo(self, angle):
        self._commands.append(["turnTo", float(angle)])

    def aimAt(self, angle):
        self._commands.append(["aimAt", float(angle)])

    def shoot(self, angle=None):
        self._commands.append(["shoot", None if angle is None else float(angle)])

    def heal(self, target):
        self._commands.append(["heal", target.id])

    def stopHeal(self):
        self._commands.append(["stopHeal"])

    def enterVehicle(self, vehicle, seat=None):
        self._commands.append(["enterVehicle", vehicle.id, seat])

    def exitVehicle(self):
        self._commands.append(["exitVehicle"])

    # --- Зрение ---
    # Пустой танк (team = None) врагом не считается
    def getVisibleUnits(self):
        return [self._units[i] for i in self._unit.visibleUnits if i in self._units]

    def getVisibleEnemies(self):
        return [u for u in self.getVisibleUnits() if u.team not in (None, self._unit.team)]

    def getVisibleAllies(self):
        return [u for u in self.getVisibleUnits() if u.team == self._unit.team]

    def getNearestVisibleEnemy(self):
        return self._nearest(u for u in self.getVisibleEnemies() if u.vehicleId is None)

    def canSee(self, target):
        return target.id == self._unit.id or target.id in self._unit.visibleUnits

    # --- Все объекты на поле, без учёта зрения ---
    def getAllUnits(self):
        return list(self._units.values())

    def getEnemies(self):
        return [u for u in self._units.values() if u.team not in (None, self._unit.team)]

    def getAllies(self):
        return [u for u in self._units.values()
                if u.team == self._unit.team and u.id != self._unit.id]

    def getNearestEnemy(self):
        return self._nearest(self.getEnemies())

    # --- Танки ---
    def getVehicles(self):
        return [u for u in self._units.values() if u.role == "tank"]

    def getNearestVehicle(self, maxDist=math.inf):
        """Ближайший танк, в который юнит может сесть."""
        if self._unit.vehicleId is not None:
            return None
        tank = self._nearest(
            t for t in self.getVehicles()
            if t.team in (None, self._unit.team) and None in (t.driverId, t.gunnerId))
        return tank if tank and self.distanceTo(tank) <= maxDist else None

    def getVehicleStatus(self):
        """Танк, в котором сидит юнит (hp, cooldown, hullAngle, turretAngle,
        driverId, gunnerId...), или None. Место юнита — unit.vehicleSeat."""
        return self._units.get(self._unit.vehicleId)

    # --- Препятствия (словари; hp = None у неразрушимых) ---
    def getObstacles(self):
        return self._obstacles

    def getVisibleObstacles(self):
        return [o for o in self._obstacles if o["id"] in self._unit.visibleObstacles]

    def isBlockedAhead(self, angle=None, dist=30):
        unit, r = self._unit, self._unit.radius
        angle = unit.angle if angle is None else angle
        x = unit.x + math.cos(angle) * dist
        y = unit.y + math.sin(angle) * dist
        if not (r <= x <= self.arena["width"] - r and r <= y <= self.arena["height"] - r):
            return True
        return any(
            math.hypot(x - min(max(x, o["x"]), o["x"] + o["w"]),
                       y - min(max(y, o["y"]), o["y"] + o["h"])) < r
            for o in self._obstacles)

    # --- Геометрия ---
    def distanceTo(self, target):
        return math.hypot(target.x - self._unit.x, target.y - self._unit.y)

    def angleTo(self, target):
        return math.atan2(target.y - self._unit.y, target.x - self._unit.x)

    def _nearest(self, candidates):
        return min(candidates, key=self.distanceTo, default=None)


class _RemoteApi:
    """game.map.setSize(...) -> MapAPI.setSize(...) в игре. Ждёт и возвращает результат."""

    def __init__(self, game, target):
        self._game = game
        self._target = target

    def __getattr__(self, method):
        if method.startswith("_"):
            raise AttributeError(method)
        return lambda *args: self._game._call(self._target, method, args)


class Game:
    """Локальный сервер, к которому подключается страница игры.

    game.map   — MapAPI  (setSize, loadPreset, addObstacle, ...)
    game.admin — AdminAPI (spawn, resetBattle, pause, setTimeScale, ...)
    game.state — последнее состояние боя (dict)
    """

    def __init__(self, port=8765, page=DEFAULT_PAGE, open_browser=True, quiet=False):
        self.page = Path(page)
        self.map = _RemoteApi(self, "map")
        self.admin = _RemoteApi(self, "admin")
        self.state = None
        self._conn = None
        self._cond = threading.Condition()
        self._send_lock = threading.Lock()
        self._ids = itertools.count(1)
        self._results = {}
        self._memory = {}
        self._memory_battle = None

        self._server = socket.create_server(("127.0.0.1", port))
        self.port = port = self._server.getsockname()[1]  # port=0 — любой свободный
        threading.Thread(target=self._accept_loop, daemon=True).start()
        self.url = f"http://127.0.0.1:{port}/?python"
        if not quiet:
            print(f"Игра: {self.url}")
        if open_browser:
            webbrowser.open(self.url)

    def run(self, blue=None, red=None, on_start=None, hz=20, teams=(), on_state=None):
        """Управляет командами, пока программу не остановят (Ctrl+C).

        blue, red — функции update(unit, api); None — командой управляет игра.
        on_start(game) — настройка боя; вызывается при каждом подключении страницы.
        hz — сколько раз в секунду игра присылает состояние.
        teams, on_state — вместо blue/red: on_state(units, state) получает всё состояние
        сразу и возвращает команды {id: api._commands} для юнитов команд teams.
        """
        brains = {team: fn for team, fn in (("blue", blue), ("red", red)) if fn}
        try:
            while True:
                conn = self._wait(lambda: self._conn)
                print("Игра подключена")
                try:
                    self.set_teams(list(teams) or list(brains), hz)
                    if on_start:
                        on_start(self)
                    self._play(conn, brains, on_state)
                except ConnectionError:
                    print("Игра отключилась, жду подключения...")
        except KeyboardInterrupt:
            print("Остановлено")
        finally:
            self.close()

    def close(self):
        self._server.close()
        if self._conn:
            self._conn.close()

    def units(self, state):
        """Юниты из состояния: {id: Unit}."""
        if state["battleId"] != self._memory_battle:
            self._memory_battle = state["battleId"]
            self._memory = {}
        return {d["id"]: Unit(d, self._memory.setdefault(d["id"], {})) for d in state["units"]}

    # --- Пошаговый режим: игра ждёт команд и считает бой без отрисовки ---
    def start_stepping(self, teams):
        """Ждёт подключения страницы и передаёт ход времени в Python."""
        self._wait(lambda: self._conn)
        self._send({"type": "control", "teams": list(teams), "hz": 20, "stepping": True})

    def send_step(self, commands, ticks, dt):
        """Команды {id: api._commands} и время, которое надо просчитать. Не ждёт ответа."""
        self._step = next(self._ids)
        battle = self.state["battleId"] if self.state else 0
        self._send({"type": "step", "id": self._step, "battleId": battle,
                    "units": commands, "ticks": ticks, "dt": dt})

    def wait_step(self):
        """Состояние после последнего send_step()."""
        self._wait(lambda: self._conn is None or
                   (self.state and self.state.get("step") == self._step))
        state = self.state
        if state is None:
            raise ConnectionError("Игра отключилась")
        return state

    # --- Внутреннее ---
    def set_teams(self, teams, hz):
        """Какими командами управляет Python; остальными — скрипты игры."""
        self._send({"type": "control", "teams": list(teams), "hz": hz})

    def show_radio(self, orders, lines, title=""):
        """Показывает рекомендации командира в игре.

        orders — [{unitId, x, y, text, color}], lines — новые строки журнала,
        title — надпись над полем.
        """
        self._send({"type": "radio", "orders": orders, "lines": lines, "title": title})

    def _play(self, conn, brains, on_state):
        last = None
        while True:
            state = self._wait(lambda: self._conn is not conn or
                               (self.state is not last and self.state))
            if self._conn is not conn:
                raise ConnectionError
            last = state
            units = self.units(state)
            commands = on_state(units, state) if on_state else {}
            for unit in units.values():
                # visibleUnits нет, если игра ещё не получила control
                if unit.team in brains and hasattr(unit, "visibleUnits"):
                    api = UnitApi(unit, units, state)
                    brains[unit.team](unit, api)
                    commands[unit.id] = api._commands
            self._send({"type": "commands", "battleId": state["battleId"], "units": commands})

    def _wait(self, predicate):
        with self._cond:
            # Таймаут нужен, чтобы Ctrl+C срабатывал в Windows
            while not (value := predicate()):
                self._cond.wait(0.2)
            return value

    def _call(self, target, method, args):
        call_id = next(self._ids)
        box = self._results[call_id] = queue.Queue()
        try:
            self._send({"type": "call", "id": call_id, "target": target,
                        "method": method, "args": args})
            conn = self._conn
            while True:
                try:
                    result = box.get(timeout=0.2)
                    break
                except queue.Empty:
                    if self._conn is None or self._conn is not conn:
                        raise ConnectionError("Игра отключилась") from None
        finally:
            del self._results[call_id]
        if "error" in result:
            raise GameError(result["error"])
        return result["value"]

    def _send(self, message):
        conn = self._conn
        if conn is None:
            raise ConnectionError("Игра не подключена")
        data = json.dumps(message, allow_nan=False).encode()
        with self._send_lock:
            _send_frame(conn, 0x1, data)

    def _accept_loop(self):
        while True:
            try:
                conn, _ = self._server.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        with conn, conn.makefile("rb") as stream:
            try:
                self._serve(conn, stream)
            except (OSError, EOFError):
                pass
            finally:
                with self._cond:
                    if self._conn is conn:
                        self._conn = None
                        self.state = None
                        self._cond.notify_all()

    def _serve(self, conn, stream):
        path = (stream.readline(8192).decode("latin-1").split() + ["", ""])[1]
        headers = {}
        while line := stream.readline(8192).decode("latin-1").strip():
            name, _, value = line.partition(":")
            headers[name.lower()] = value.strip()

        if headers.get("upgrade", "").lower() != "websocket":
            if path.split("?")[0] == "/":
                _http(conn, "200 OK", self.page.read_bytes())
            else:
                _http(conn, "404 Not Found")
            return

        # Чужие сайты, открытые в браузере, подключаться не должны
        allowed = {None, "null", "file://",
                   f"http://127.0.0.1:{self.port}", f"http://localhost:{self.port}"}
        if headers.get("origin") not in allowed:
            _http(conn, "403 Forbidden")
            return

        key = headers["sec-websocket-key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
        accept = base64.b64encode(hashlib.sha1(key.encode()).digest()).decode()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with self._cond:
            previous = self._conn
            conn.sendall(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                          f"Connection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n").encode())
            self._conn = conn
            self.state = None
            self._cond.notify_all()
        if previous:  # игру открыли в новой вкладке — прежняя уступает ей место
            try:
                with self._send_lock:
                    _send_frame(previous, 0x8, struct.pack(">H", REPLACED))
                previous.shutdown(socket.SHUT_WR)
            except OSError:
                pass

        for text in self._messages(conn, stream):
            message = json.loads(text)
            if message["type"] == "state":
                with self._cond:
                    if self._conn is conn:  # прежняя вкладка могла прислать последнее состояние
                        self.state = message
                        self._cond.notify_all()
            elif message["type"] == "result":
                box = self._results.get(message["id"])
                if box:
                    box.put(message)

    def _messages(self, conn, stream):
        parts = []
        while True:
            head = _read(stream, 2)
            final, opcode, size = head[0] & 0x80, head[0] & 0x0F, head[1] & 0x7F
            if size == 126:
                size = struct.unpack(">H", _read(stream, 2))[0]
            elif size == 127:
                size = struct.unpack(">Q", _read(stream, 8))[0]
            mask = _read(stream, 4)  # браузер всегда маскирует данные
            data = _read(stream, size)
            pad = (mask * (size // 4 + 1))[:size]
            data = (int.from_bytes(data, "big") ^ int.from_bytes(pad, "big")).to_bytes(size, "big")
            if opcode == 0x8:
                return
            if opcode == 0x9:
                with self._send_lock:
                    _send_frame(conn, 0xA, data)
            elif opcode in (0x0, 0x1):
                parts.append(data)
                if final:
                    yield b"".join(parts)
                    parts = []


def open_headless(url):
    """Открывает игру в невидимом Chrome или Edge. Возвращает функцию закрытия."""
    folders = [os.environ.get(v, "") for v in ("ProgramFiles", "ProgramFiles(x86)", "LocalAppData")]
    names = ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe")
    found = [os.path.join(f, n) for n in names for f in folders if f]
    found += [shutil.which(n) or "" for n in ("google-chrome", "chromium", "chrome", "msedge")]
    browser = next((p for p in found if os.path.isfile(p)), None)
    if browser is None:
        raise RuntimeError("Не найден Chrome или Edge")
    profile = tempfile.mkdtemp(prefix="neurobattle-")
    process = subprocess.Popen(
        [browser, "--headless=new", "--no-first-run", "--disable-gpu", "--mute-audio",
         f"--user-data-dir={profile}", url],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def close():
        process.terminate()
        process.wait()
        shutil.rmtree(profile, ignore_errors=True)

    return close


def _read(stream, size):
    data = stream.read(size)
    if len(data) < size:
        raise EOFError
    return data


def _send_frame(conn, opcode, data):
    size = len(data)
    if size < 126:
        head = struct.pack(">BB", 0x80 | opcode, size)
    elif size < 65536:
        head = struct.pack(">BBH", 0x80 | opcode, 126, size)
    else:
        head = struct.pack(">BBQ", 0x80 | opcode, 127, size)
    try:
        conn.sendall(head + data)
    except OSError as err:
        raise ConnectionError("Игра отключилась") from err


def _http(conn, status, body=b""):
    conn.sendall((f"HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\n"
                  f"Content-Length: {len(body)}\r\nCache-Control: no-store\r\n"
                  "Connection: close\r\n\r\n").encode() + body)
