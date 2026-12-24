"""Страница со статистикой обучения. Обновляется сама, пока работает train.py.

    python dashboard.py                      models/squad.pt
    python dashboard.py models/both.pt       другая модель

Библиотеки не нужны. Обучению не мешает: только читает файлы *_log.csv и *_status.json.
"""
import csv
import json
import socket
import subprocess
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = 8766
GAME_PORT = 8765  # на нём play.py показывает игру
MAX_POINTS = 600  # длинная история прореживается, чтобы страница не тормозила
HERE = Path(__file__).parent


def read_log(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    result = []
    for row in rows:
        try:
            result.append({k: float(v) for k, v in row.items()})
        except (TypeError, ValueError):
            pass  # последняя строка могла записаться не до конца
    step = len(result) // MAX_POINTS + 1
    return result[::-1][::step][::-1]  # последняя строка остаётся всегда


def read_status(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def game_is_open():
    with socket.socket() as probe:
        probe.settimeout(0.3)
        return probe.connect_ex(("127.0.0.1", GAME_PORT)) == 0


def watch(model):
    """Запускает play.py; если он уже работает, ничего не делает. Возвращает ошибку или None."""
    if game_is_open():
        return None
    python = HERE / ".venv" / "Scripts" / "python.exe"  # PyTorch установлен там
    process = subprocess.Popen([str(python if python.exists() else sys.executable), str(HERE / "play.py"),
                                str(model.resolve()), "--no-browser"], cwd=HERE)
    for _ in range(100):
        if game_is_open():
            return None
        if process.poll() is not None:
            return "play.py не запустился, подробности в терминале со статистикой"
        time.sleep(0.2)
    return "play.py запускается слишком долго"


def make_handler(model):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                self.reply("text/html", (HERE / "dashboard.html").read_bytes())
            elif self.path == "/data":
                data = {"model": model.name, "now": time.time(),
                        "log": read_log(model.with_name(model.stem + "_log.csv")),
                        "status": read_status(model.with_name(model.stem + "_status.json"))}
                self.reply("application/json", json.dumps(data, ensure_ascii=False).encode())
            else:
                self.send_error(404)

        def do_POST(self):
            # Чужие сайты не должны запускать программы на этом компьютере
            if self.path != "/watch" or self.headers.get("Origin") != f"http://127.0.0.1:{PORT}":
                self.send_error(403)
                return
            self.reply("application/json", json.dumps(
                {"error": watch(model), "url": f"http://127.0.0.1:{GAME_PORT}/?python"}, ensure_ascii=False).encode())

        def reply(self, kind, body):
            self.send_response(200)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return Handler


def main():
    model = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "models" / "squad.pt"
    server = ThreadingHTTPServer(("127.0.0.1", PORT), make_handler(model))
    url = f"http://127.0.0.1:{PORT}/"
    print(f"Статистика {model.name}: {url}  (Ctrl+C — закрыть)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
