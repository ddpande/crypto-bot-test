"""Daily run, started by Windows Task Scheduler at 00:16 UTC (see install_daily_task.ps1). Can also be run by hand:

  python daily.py                   once
  python daily.py --paper           once, paper accounts only
  python daily.py --paper --loop    now and then every day at 00:16 UTC, instead of the Windows task

1. Updates every paper account that exists (major, plus, many).
2. Trades the TESTNET account, only if you already started it once by hand and its keys are in the environment.
It never touches the live account: real orders need you to type SEND in futures_trader.py.
A failed step is tried 3 times, 5 minutes apart. Everything is written to trader/daily.log.
"""
import argparse, os, pathlib, subprocess, sys, time
from datetime import datetime
import futures_crypto as C

HERE = pathlib.Path(__file__).resolve().parent
LOG = C.OUT / "daily.log"
TRIES, WAIT = 3, 300


def jobs(paper_only=False):
    out = [(f"paper {w}", ["futures_crypto.py", "paper", "--coins", w]) for w, name in C.PAPER.items() if (C.OUT / f"{name}.json").exists()]
    keys = all(os.environ.get(f"BINANCE_TESTNET_{x}") for x in ("KEY", "SECRET"))
    if not paper_only and keys and (C.OUT / "futures_trader_testnet.json").exists():
        out.append(("testnet", ["futures_trader.py", "--testnet", "--send"]))
    return out


def write(text):
    with LOG.open("a", encoding="utf-8") as f:
        f.write(text + "\n")
    if sys.stdout:                                       # pythonw has no console
        print(text)


def run(name, args):
    for i in range(TRIES):
        try:
            r = subprocess.run([sys.executable, *args], cwd=HERE, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600,
                               env={**os.environ, "PYTHONUTF8": "1"}, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            code, text = r.returncode, (r.stdout + r.stderr).strip()
        except subprocess.TimeoutExpired:
            code, text = 1, "took longer than 10 minutes"
        write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {name}: {'OK' if code == 0 else 'FAILED'}\n{text}")
        if code == 0:
            return True
        if "is unknown" in text:                         # an unclear order must be checked by a person, not repeated
            return False
        if i < TRIES - 1:
            time.sleep(WAIT)
    return False


def once(paper_only):
    todo = jobs(paper_only)
    if not todo:
        write("No account yet. Start one with: python futures_crypto.py paper --coins major")
        return 1
    return 0 if all([run(*j) for j in todo]) else 1


def wait_for_next():
    due = (int(time.time()) - 960) // 86_400 * 86_400 + 86_400 + 960      # next 00:16 UTC
    while (left := due - time.time()) > 0:
        time.sleep(min(left, 600))                       # short naps, so a computer that slept is not a day late


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Daily update. Never touches the live account.")
    ap.add_argument("--paper", action="store_true", help="paper accounts only, never testnet")
    ap.add_argument("--loop", action="store_true", help="repeat every day at 00:16 UTC")
    a = ap.parse_args(argv)
    try:
        while True:
            code = once(a.paper)
            if not a.loop:
                return code
            wait_for_next()
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
