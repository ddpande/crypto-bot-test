"""Balance dashboard for the futures accounts: http://127.0.0.1:8765

  python dashboard.py            start and open the browser (keep the window open, Ctrl+C stops it)
  python dashboard.py --paper --loop      paper accounts only (it always keeps running, --loop changes nothing)
  python dashboard.py --host 0.0.0.0      also reachable from other devices on your network, at this computer's IP address

There is no login. With --host, everyone who can reach this computer can see the balances, so the live account is left out.
Never forward the port to the internet.

Shows the paper accounts of futures_crypto.py (and keeps them up to date), plus testnet and live when their keys are set in the same terminal (the
environment variables listed in futures_trader.py). READ ONLY: it cannot place, change or cancel orders, and keys never reach
the page. While it runs, testnet and live balances are saved every 5 minutes to trader/balance_<account>.csv; the exchange has
no balance history to download, so time when the dashboard is closed is missing from those charts.
"""
import argparse, csv, ipaddress, json, pathlib, socket, sys, threading, time, webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
import futures_crypto as C
import futures_trader as T

PAGE = pathlib.Path(__file__).resolve().parent / "dashboard.html"
PAPER = {"paper": "major", "paper_major_ls": "major_ls", "paper_plus": "plus", "paper_plus_ls": "plus_ls", "paper_many": "many"}
REFRESH = {**dict.fromkeys(PAPER, 120), "testnet": 60, "live": 60}      # seconds
SNAPSHOT, HOUR = 300_000, 3_600_000                       # milliseconds
CACHE = {}
DATA = {}                                                 # account -> latest payload, replaced as a whole


class ReadOnly(T.Exchange):
    """The dashboard may only ask questions."""
    def call(self, method, path, signed=True, **p):
        if method != "GET":
            raise T.Stop("The dashboard is read only.")
        return super().call(method, path, signed, **p)


def signals(which, now, held):
    """Signals change once a day, so they are downloaded once a day (and when a new coin is held)."""
    coins = C.universe(which)
    key = (now // C.DAY, frozenset(held), tuple(coins))
    if CACHE.get(which, (None,))[0] != key:
        CACHE[which] = key, T.signals(now, coins, held, C.can_short(which))[1]
    return CACHE[which][1]


def coins(which, now, held):
    """Held coins first, then the others with a signal by market cap. `held`: symbol -> dict(qty, pnl, liquidation), qty below 0 is a short."""
    sig = signals(which, now, held)
    prices = {r["symbol"]: float(r["price"]) for r in C.get("ticker/price")}
    out = []
    for s in list(held) + [s for s in sig if sig[s][0] and s not in held]:
        side, close, avg = sig[s]
        price, h = prices.get(s, close), held.get(s, {})
        qty = float(h.get("qty", 0))
        out.append({"symbol": s, "held": s in held, "signal": C.side_name(side), "average": avg, "price": price,
                    "qty": qty, "value": qty * price, "pnl": h.get("pnl"), "liquidation": h.get("liquidation")})
    return {"coins": out, "watched": len(sig), "long": sum(v[0] == 1 for v in sig.values()), "short": sum(v[0] == -1 for v in sig.values()), "slots": C.SLOTS[which]}


def thin(points, now):
    """Last value of each hour for the past week, of each day before that, and always the newest one."""
    keep = {}
    for t, v in points:
        keep[(t // HOUR, 0) if t > now - 7 * C.DAY else (t // C.DAY, 1)] = [t, v]
    return sorted(keep.values())


def payload(account, which, now, equity, capital, base, peak, points, held, orders, note=""):
    """capital: what the account started with; base: today's value of that money (None if unknown)."""
    day_ago = [v for t, v in points if t <= now - C.DAY]
    return {"account": account, "updated": now, "error": "", "equity": equity, "capital": capital,
            "profit": None if base is None else base - capital, "profit_pct": None if base is None or not capital else 100 * (base / capital - 1),
            "change_24h": equity - day_ago[-1] if day_ago else None,
            "drop_pct": None if base is None or not peak else 100 * (base / max(peak, base) - 1),
            "points": thin(points, now), **coins(which, now, held), "orders": orders[-20:][::-1], "note": note}


def paper(which, now):
    st = C.paper_state(which)
    if not st:
        raise T.Stop(f"Akun paper ini belum ada. Jalankan: python futures_crypto.py paper --coins {which}")
    start = C.to_ms(st["start"])
    rows = C.paper_rows(which, st, now)
    points, orders = [[min(start + C.BAR, now), st["capital"]]], []
    for i, r in enumerate(rows):
        t = start + i * C.DAY + C.BAR
        points.append([min(t + C.DAY, now), r["_equity"]])
        orders += [{"time": t, "text": o} for o in r["orders"].split("; ") if o]
    equity = points[-1][1]
    held = {s: {"qty": n} for s, n in rows[-1]["holding"].items()} if rows else {}
    return payload(next(a for a, w in PAPER.items() if w == which), which, now, equity, st["capital"], equity, max(v for _, v in points), points, held, orders,
                   "" if rows else "Akun paper belum mulai: order pertama pada 00:15 UTC.")


def snapshots(mode, now, equity):
    f = C.OUT / f"balance_{mode}.csv"
    points = []
    if f.exists():
        with f.open(newline="", encoding="utf-8") as h:
            points = [[int(r["time_ms"]), float(r["balance"])] for r in csv.DictReader(h)]
    if not points or now - points[-1][0] >= SNAPSHOT:
        new = not f.exists()
        with f.open("a", newline="", encoding="utf-8") as h:
            w = csv.writer(h)
            if new:
                w.writerow(["time_ms", "time_utc", "balance"])
            w.writerow([now, datetime.fromtimestamp(now / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M"), round(equity, 4)])
    return points + [[now, equity]]


def exchange(mode, now, ex=None):
    ex = ex or ReadOnly(mode)
    ex.sync_clock()
    equity, held = ex.equity(), {}
    for p in ex.call("GET", "/fapi/v3/positionRisk"):
        if float(p["positionAmt"]):
            liq = float(p.get("liquidationPrice") or 0)
            held[p["symbol"]] = {"qty": float(p["positionAmt"]), "pnl": float(p["unRealizedProfit"]), "liquidation": liq or None}
    state, log = T.files(mode)
    capital = base = peak = None
    which = "major"
    note, orders = "Bot belum pernah trading di akun ini, jadi untung/rugi belum bisa dihitung.", []
    if state.exists():
        st = json.loads(state.read_text(encoding="utf-8"))
        capital, which = st["capital"], st.get("coins", "major")
        base = capital + equity - st["start_equity"] - ex.transfers(st["started"])
        peak = st["peak"]
        note = f"Bot berhenti: {st['halted']}" if st["halted"] else ""
    if log.exists():
        with log.open(newline="", encoding="utf-8") as h:
            orders = [{"time": int(datetime.strptime(r["time"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp() * 1000),
                       "text": f"{r['side']} {r['qty']} {r['symbol']} @ {r['avg_price']} ({r['status']})"} for r in csv.DictReader(h)]
    return payload(mode, which, now, equity, capital, base, peak, snapshots(mode, now, equity), held, orders, note)


def papers():
    """Paper accounts that were started."""
    return [a for a, which in PAPER.items() if C.paper_state(which)] or ["paper"]


def configured():
    out = papers()
    for mode in ("testnet", "live"):
        try:
            ReadOnly(mode)
            out.append(mode)
        except T.Stop:
            pass
    return out


def refresh(account):
    try:
        now = int(time.time() * 1000)
        DATA[account] = paper(PAPER[account], now) if account in PAPER else exchange(account, now)
    except (Exception, SystemExit) as e:  # noqa: BLE001  futures_crypto exits when prices are missing
        text = str(e) if isinstance(e, (T.Stop, SystemExit)) else f"{type(e).__name__} saat membaca akun"
        DATA[account] = {**DATA.get(account, {"account": account, "updated": None}), "error": text}      # keep the last good numbers


def worker(account):
    while True:
        refresh(account)
        time.sleep(REFRESH[account])


def handler(accounts, port, network=False):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if not allowed(self.headers.get("Host") or "", port, network):
                return self.reply(403, "text/plain", b"forbidden")
            if url.path == "/":
                return self.reply(200, "text/html; charset=utf-8", PAGE.read_bytes())
            if url.path == "/api/status":
                name = parse_qs(url.query).get("account", ["paper"])[0]
                if name in accounts:
                    body = {"accounts": accounts, "data": DATA.get(name), "refresh": REFRESH[name]}
                    return self.reply(200, "application/json", json.dumps(body).encode())
            self.reply(404, "text/plain", b"not found")

        def reply(self, code, kind, body):
            self.send_response(code)
            for k, v in {"Content-Type": kind, "Content-Length": len(body), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                         "X-Frame-Options": "DENY"}.items():
                self.send_header(k, str(v))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    return Handler


def allowed(host, port, network):
    """Blocks other websites from reading this through a domain name of their own: only localhost and, on a network, plain IP addresses."""
    name, _, p = host.rpartition(":")
    if p != str(port):
        return False
    if name in ("127.0.0.1", "localhost"):
        return True
    try:
        return network and bool(ipaddress.IPv4Address(name))
    except ValueError:
        return False


class Server(ThreadingHTTPServer):
    daemon_threads, allow_reuse_address = True, False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):       # else Windows lets 0.0.0.0 and 127.0.0.1 share a port
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main():
    ap = argparse.ArgumentParser(description="Read-only balance dashboard.")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 makes it reachable from your network (no login)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--paper", action="store_true", help="show only the paper accounts")
    ap.add_argument("--loop", action="store_true", help="accepted for convenience: the dashboard always keeps running")
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    a = ap.parse_args()
    network = a.host not in ("127.0.0.1", "localhost")
    accounts = [x for x in (papers() if a.paper else configured()) if not (network and x == "live")]
    try:
        server = Server((a.host, a.port), handler(accounts, a.port, network))
    except OSError as e:
        sys.exit(f"Cannot open {a.host}:{a.port} ({e.strerror}). The dashboard may already be running, or choose another with --port.")
    for name in accounts:
        threading.Thread(target=worker, args=(name,), daemon=True).start()
    url = f"http://{a.host if network and a.host != '0.0.0.0' else '127.0.0.1'}:{a.port}"
    print(f"Dashboard: {url} | accounts: {', '.join(accounts)} | Ctrl+C stops it", flush=True)
    if network:
        print("Open to your network, WITHOUT a login. From another device use http://<IP of this computer>:" + str(a.port) + ". The live account is not shown.", flush=True)
    if not a.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
