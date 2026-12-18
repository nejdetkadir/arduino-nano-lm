"""Local web UI for the board (standard library plus torch).
  .venv/bin/python tools/ui.py          -> http://127.0.0.1:8765
  .venv/bin/python tools/ui.py test     -> checks that the board's names match the integer reference"""
import os, sys, json, glob, time, termios, subprocess, pathlib, http.server
import torch
import export as E
from common import windows, load

ROOT = pathlib.Path(__file__).resolve().parent.parent
FW = ROOT / "firmware" / "nano-lm"
MODELS = {"places": "places_c8_a_tied", "names": "names_c8_a_tied"}


class Board:
    """Serial port. Opening it resets the Nano, so it stays open and is closed only before flashing."""
    fd = None

    def open(self, port):
        if self.fd is not None: return
        self.fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        a = termios.tcgetattr(self.fd); a[4] = a[5] = termios.B115200
        a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL | termios.HUPCL; a[0] = a[1] = a[3] = 0
        termios.tcsetattr(self.fd, termios.TCSANOW, a)
        self.read_until(b"ready", 4)

    def close(self):
        if self.fd is not None: os.close(self.fd); self.fd = None

    def read_until(self, end, timeout):
        buf, t0 = b"", time.time()
        while time.time() - t0 < timeout:
            try: d = os.read(self.fd, 512)
            except BlockingIOError: d = b""; time.sleep(0.01)
            buf += d
            if end in buf and buf.endswith(b"\n"): break
        return buf.decode(errors="replace")

    def cmd(self, port, line, end=b"ok ", timeout=120):
        self.open(port)
        try: os.read(self.fd, 4096)  # drop stale output
        except BlockingIOError: pass
        os.write(self.fd, (line + "\n").encode())
        return self.read_until(end, timeout)


board = Board()
_ref = {}


def ports(): return sorted(sum((glob.glob(f"/dev/{p}*") for p in ("cu.usbserial", "cu.usbmodem", "ttyUSB", "ttyACM")), []))


def first_port():
    assert ports(), "no board found on /dev/cu.usb* or /dev/tty{USB,ACM}*"
    return ports()[0]


def reference(tag, n, t100, seed, prefix):
    if tag not in _ref:
        p = E.load_q(tag)
        _ref[tag] = (p, *E.calibrate(p, torch.tensor(windows(load(tag.split("_")[0], "val"), 8)[0])))
    return E.generate(*_ref[tag], n, t100, seed, prefix)


def generate(port, n, t100, seed, prefix, check):
    out = board.cmd(port, f"g {n} {t100} {seed} {prefix}".rstrip())
    rows = [l.split("\t") for l in out.splitlines() if "\t" in l]
    res = {"names": [{"name": a, "ms": int(b)} for a, b in rows], "raw": out}
    if "ok " in out: res["total_ms"] = int(out.split("ok ")[1].split()[0])
    model = board.cmd(port, "i", b"\n", 3).strip().removeprefix("model ")
    res["model"] = model
    if check and model in MODELS.values():
        ref = reference(model, n, t100, seed, prefix)
        res["ref"] = ref
        res["match"] = ref == [r["name"] for r in res["names"]]
    return res


def flash(port, model):
    tag = MODELS[model]
    board.close()
    log = subprocess.run([sys.executable, str(ROOT / "tools" / "export.py"), tag], cwd=ROOT / "tools",
                         capture_output=True, text=True)
    if log.returncode: return {"ok": False, "log": log.stdout + log.stderr}
    up = subprocess.run(["arduino-cli", "compile", "-b", os.environ.get("FQBN", "arduino:avr:nano:cpu=atmega328"), "-u", "-p", port, str(FW)],
                        capture_output=True, text=True)
    return {"ok": up.returncode == 0, "log": log.stdout.strip() + "\n" + up.stdout + up.stderr}


PAGE = (ROOT / "tools" / "ui.html").read_text


class H(http.server.BaseHTTPRequestHandler):
    def send(self, body, ctype="application/json"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(200); self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == "/api/ports": return self.send(json.dumps(ports()))
        self.send(PAGE(), "text/html")

    def do_POST(self):
        # Any web page can POST to localhost; a JSON content type forces a CORS preflight, which this server never answers.
        local = self.headers.get("Host") in ("127.0.0.1:8765", "localhost:8765")
        if not local or self.headers.get("Content-Type") != "application/json": return self.send_error(403)
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or "{}")
        try:
            if q.get("port") not in ports(): raise ValueError("unknown port")
            if self.path == "/api/flash": r = flash(q["port"], q["model"])
            elif self.path == "/api/gen":
                prefix = "".join(c for c in q.get("prefix", "").strip().replace("İ", "i").replace("I", "ı").lower()
                                 if c in E.LET)
                r = generate(q["port"], max(1, min(int(q["n"]), 50)), max(1, min(int(q["temp"]), 300)),
                             int(q["seed"]) & 0xFFFFFFFF, prefix, q.get("check"))
            else: r = {"error": "unknown path"}
        except Exception as e:
            board.close(); r = {"error": f"{type(e).__name__}: {e}"}
        self.send(json.dumps(r, ensure_ascii=False))

    def log_message(self, *a): pass


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        p = first_port()
        for args in [(5, 100, 1, ""), (5, 70, 42, "kara"), (3, 150, 7, "ş")]:
            r = generate(p, *args, True)
            print(r["model"], args, "MATCH" if r["match"] else "MISMATCH", [x["name"] for x in r["names"]], r["total_ms"], "ms")
            assert r["match"], r["ref"]
    else:
        print("http://127.0.0.1:8765")
        http.server.HTTPServer(("127.0.0.1", 8765), H).serve_forever()
