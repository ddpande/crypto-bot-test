"""Executes the trend long-only 2x rule on Binance USDT futures. Same rule and coins as futures_crypto.py.

  python futures_trader.py                     show today's plan for --capital. Needs no key, sends nothing
  python futures_trader.py --paper             update the paper accounts once: simulated money, no testnet, no key
  python futures_trader.py --paper --loop      stay open and keep them up to date every 15 minutes
  python futures_trader.py --testnet           plan against your testnet account, sends nothing
  python futures_trader.py --testnet --send    send the orders to the testnet (play money)
  python futures_trader.py --testnet --send --loop    stay open and do that every day at 00:15 UTC
  python futures_trader.py --live              plan against your real account, sends nothing
  python futures_trader.py --live --send       REAL MONEY: shows the orders, sends only after you type SEND
  add  close    close this script's positions and halt        add  resume   trade again after a halt

Keys come from environment variables only and are never printed or saved:
  testnet  BINANCE_TESTNET_KEY, BINANCE_TESTNET_SECRET         live  BINANCE_LIVE_KEY, BINANCE_LIVE_SECRET
For a live key: enable futures only, never withdrawals, and restrict it to your IP address.

What it does: long while a coin's last daily close (00:00 UTC) is above its 50-day average, otherwise flat; never short. Coin
sets: `many` is trader/coins.json (market cap above $50 million), at most 10 held; `major` is BTC and ETH; `plus` adds XRP, SOL, HYPE and PEPE. Each held coin gets
an equal slot of the allocation at 2x, isolated margin, market orders, once per UTC day.
You choose the set with --coins on the first run and the account keeps it. In the backtest `many` lost nearly the whole
account while `major` made money. The allocation is --capital on the first run and
then grows or shrinks with the account (deposits and withdrawals are left out).
It stops without trading when: data is missing, the account is in hedge mode, a position on a listed coin was opened or
changed by someone else, there are open orders on listed coins, or an order result is unclear. A coin with a wide spread or an
order that Binance rejects is skipped and reported.
Kill switch: if the allocation falls --max-drop % from its peak (default 50), it closes everything and halts.
There is no stop-loss, as in the backtest: between daily runs a coin can lose its whole margin (about a 50% price fall).

The backtests of this rule lost most of the account at times and the edge did not pass the luck test. Education only, not financial advice.
"""
import argparse, csv, hashlib, hmac, json, os, sys, time, urllib.error, urllib.parse, urllib.request
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
import futures_crypto as C

BASE = {"testnet": "https://demo-fapi.binance.com", "live": "https://fapi.binance.com"}
MARGIN_USE, MAX_SPREAD, LATE_HOURS = 0.97, 0.005, 2
FIELDS = ["time", "day", "symbol", "side", "qty", "avg_price", "order_id", "status", "allocation"]


class Stop(Exception):
    """Do not trade; tell the user why."""


class Unclear(Stop):
    """The exchange may or may not have received the request."""


class Rejected(Stop):
    def __init__(self, code, msg):
        super().__init__(f"Binance refused the request: {msg} (code {code})")
        self.code = code


# ---------------------------------------------------------------- exchange
class Exchange:
    def __init__(self, mode):
        self.coins = []
        self.mode, self.base, self.offset = mode, BASE[mode], 0
        self.key, self.secret = (os.environ.get(f"BINANCE_{mode.upper()}_{x}", "").strip() for x in ("KEY", "SECRET"))
        if not self.key or not self.secret:
            raise Stop(f"Set the environment variables BINANCE_{mode.upper()}_KEY and BINANCE_{mode.upper()}_SECRET first.")

    def http(self, method, url, headers):
        req = urllib.request.Request(url, method=method, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read())

    def call(self, method, path, signed=True, **p):
        for attempt in range(3):
            q = dict(p)
            if signed:
                q.update(timestamp=int(time.time() * 1000) + self.offset, recvWindow=5000)
            query = urllib.parse.urlencode(q)
            if signed:
                query += "&signature=" + hmac.new(self.secret.encode(), query.encode(), hashlib.sha256).hexdigest()
            try:
                return self.http(method, f"{self.base}{path}?{query}", {"X-MBX-APIKEY": self.key, "User-Agent": "Mozilla/5.0"})
            except urllib.error.HTTPError as e:
                try:
                    d = json.loads(e.read())
                    code, msg = d.get("code"), d.get("msg")
                except Exception:  # noqa: BLE001
                    code, msg = None, "no details"
                if e.code < 500 and code not in (-1006, -1007):         # those two mean: execution status unknown
                    raise Rejected(code if code is not None else e.code, msg) from None
            except (OSError, ValueError):
                pass
            if method != "GET":                                          # never repeat an order blindly
                raise Unclear(f"No clear answer from Binance to {method} {path}.") from None
            time.sleep(1 + attempt)
        raise Stop(f"Binance does not answer ({path}). Nothing was sent.")

    def sync_clock(self):
        self.offset = int(self.call("GET", "/fapi/v1/time", signed=False)["serverTime"]) - int(time.time() * 1000)

    def now(self):
        return int(time.time() * 1000) + self.offset

    def rules(self):
        out = {}
        for s in self.call("GET", "/fapi/v1/exchangeInfo", signed=False)["symbols"]:
            f = {x["filterType"]: x for x in s["filters"]}
            if s["status"] == "TRADING" and {"LOT_SIZE", "MARKET_LOT_SIZE", "MIN_NOTIONAL"} <= f.keys():
                out[s["symbol"]] = {"step": max(Decimal(f[k]["stepSize"]) for k in ("LOT_SIZE", "MARKET_LOT_SIZE")),
                                    "min": float(f["MIN_NOTIONAL"]["notional"])}
        return out

    def quote(self, sym):
        b = self.call("GET", "/fapi/v1/ticker/bookTicker", signed=False, symbol=sym)
        bid, ask = float(b["bidPrice"]), float(b["askPrice"])
        if not 0 < bid <= ask or ask / bid - 1 > MAX_SPREAD:
            raise Stop(f"{sym} has an abnormal spread (bid {bid}, ask {ask}).")
        return bid, ask

    def equity(self):
        return float(self.call("GET", "/fapi/v3/account")["totalMarginBalance"])

    def positions(self):
        """symbol -> quantity, for every open position in the account."""
        out = {p["symbol"]: Decimal(p["positionAmt"]) for p in self.call("GET", "/fapi/v3/positionRisk")}
        return {s: q for s, q in out.items() if q}

    def transfers(self, since):
        total = 0.0
        while True:
            rows = self.call("GET", "/fapi/v1/income", incomeType="TRANSFER", startTime=since, limit=1000)
            total += sum(float(r["income"]) for r in rows)
            if len(rows) < 1000:
                return total
            since = int(rows[-1]["time"]) + 1

    def check_account(self):
        if self.call("GET", "/fapi/v1/positionSide/dual")["dualSidePosition"]:
            raise Stop("The account is in hedge mode. Switch it to one-way mode in Binance first.")
        mine = {o["symbol"] for o in self.call("GET", "/fapi/v1/openOrders")} & set(self.coins)
        if mine:
            raise Stop(f"There are open orders this script did not make ({', '.join(sorted(mine))}). Cancel them first.")

    def prepare(self, sym):
        try:
            self.call("POST", "/fapi/v1/marginType", symbol=sym, marginType="ISOLATED")
        except Rejected as e:
            if e.code != -4046:                                          # -4046: already isolated
                raise
        self.call("POST", "/fapi/v1/leverage", symbol=sym, leverage=C.LEVERAGE)

    def market(self, sym, side, qty):
        """Send one market order and wait for its final status."""
        cid = f"trend50-{time.time_ns() // 1000}"
        p = dict(symbol=sym, side=side, type="MARKET", quantity=format(qty, "f"), newClientOrderId=cid, newOrderRespType="RESULT")
        if side == "SELL":
            p["reduceOnly"] = "true"                                     # a sell can never open a short
        try:
            o = self.call("POST", "/fapi/v1/order", **p)
        except Unclear:
            o = {"status": "UNKNOWN"}
        for _ in range(5):
            if o["status"] in ("FILLED", "CANCELED", "REJECTED", "EXPIRED"):
                break
            time.sleep(1)
            try:
                o = self.call("GET", "/fapi/v1/order", symbol=sym, origClientOrderId=cid)
            except Rejected:
                pass
        if o["status"] == "UNKNOWN":
            raise Unclear(f"The result of {side} {qty} {sym} is unknown. Check the position in Binance before running this again.")
        return o


# ---------------------------------------------------------------- plan
def signals(now, coins, held=()):
    day = now // C.DAY * C.DAY
    names = list(dict.fromkeys(list(coins) + list(held)))
    sig = C.signals(C.closes(names, day, now), day, held)
    return day, {s: v if s in coins else (False, v[1], v[2]) for s, v in sig.items()}      # off the coin list: sell


def choose(sig, held, slot, rules, slots):
    """Coins that own a slot today. Needs no live price: the size check uses the last close."""
    ok = lambda s: s in rules and C.quantity(slot, sig[s][1], float(rules[s]["step"])) * sig[s][1] >= rules[s]["min"]
    return C.pick(sig, held, slots, ok)


def plan(chosen, held, slot, ask, rules):
    """Orders [(symbol, side, quantity)] that turn `held` into the target, sells first."""
    orders = []
    for s in dict.fromkeys(list(held) + chosen):
        have = held.get(s, Decimal(0))
        if s not in chosen:
            orders.append((s, "SELL", have))
        elif s in ask and s in rules:
            step, least = rules[s]["step"], rules[s]["min"]
            want = (Decimal(str(slot / ask[s])) / step).quantize(Decimal(1), ROUND_DOWN) * step
            diff = want - have
            if want > 0 and float(want) * ask[s] >= least and float(abs(diff)) * ask[s] >= least:
                orders.append((s, "BUY" if diff > 0 else "SELL", abs(diff)))
    return sorted(orders, key=lambda o: o[1] == "BUY")


def quotes(ex, names):
    """Ask prices. Coins with an abnormal spread are left out and reported."""
    ask, bad = {}, []
    for s in names:
        try:
            ask[s] = ex.quote(s)[1]
        except Unclear:
            raise
        except Stop as e:
            bad.append(str(e))
    return ask, bad


# ---------------------------------------------------------------- state
def files(mode):
    return C.OUT / f"futures_trader_{mode}.json", C.OUT / f"futures_trader_{mode}.csv"


def save(path, st):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def log(path, row):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


class Lock:
    """Two copies running at once could double an order."""
    def __init__(self, mode):
        self.path = C.OUT / f"futures_trader_{mode}.lock"

    def __enter__(self):
        C.OUT.mkdir(exist_ok=True)
        try:
            os.close(os.open(self.path, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            raise Stop(f"Another copy is running. If you are sure it is not, delete {self.path}") from None

    def __exit__(self, *a):
        self.path.unlink(missing_ok=True)


# ---------------------------------------------------------------- run
def confirm(mode, orders):
    if mode == "testnet":
        return True
    if not sys.stdin.isatty():
        raise Stop("Live orders need you at the keyboard to confirm them. Nothing was sent.")
    return input(f"\nREAL MONEY. Type SEND to send {len(orders)} order(s), anything else to stop: ").strip() == "SEND"


def execute(ex, orders, st, day, state_file, log_file, allocation):
    """Returns the problems of single coins. An unclear result stops everything."""
    problems = []
    for s, side, qty in orders:
        try:
            if side == "BUY" and s not in st["held"]:
                ex.prepare(s)
            o = ex.market(s, side, qty)
        except Rejected as e:
            problems.append(f"{side} {s}: {e}")
            continue
        done = Decimal(o.get("executedQty", "0"))
        now_held = Decimal(st["held"].get(s, "0")) + (done if side == "BUY" else -done)
        if now_held:
            st["held"][s] = str(now_held)
        else:
            st["held"].pop(s, None)
        save(state_file, st)
        log(log_file, dict(time=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), day=C.date(day), symbol=s, side=side, qty=str(done),
                           avg_price=o.get("avgPrice"), order_id=o.get("orderId"), status=o["status"], allocation=round(allocation, 2)))
        print(f"  {o['status']}: {side} {done} {s} at {o.get('avgPrice')}")
        if done != qty:
            problems.append(f"{side} {s}: only {done} of {qty} was filled")
    return problems


def run(mode, a, ex=None):
    ex = ex or Exchange(mode)
    ex.sync_clock()
    state_file, log_file = files(mode)
    st = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else None
    which = st.get("coins", "major") if st else a.coins
    if which is None:
        raise Stop("Choose the coins for this account: --coins major (BTC and ETH), --coins plus (those, XRP, SOL, HYPE and PEPE) or --coins many. In the backtest `many` lost nearly everything.")
    if a.coins and a.coins != which:
        raise Stop(f"This account trades the set `{which}`. To change it: close, then delete {state_file}")
    ex.coins, slots = C.universe(which), C.SLOTS[which]
    now = ex.now()
    ex.check_account()
    equity, everything = ex.equity(), ex.positions()
    mine = {s: Decimal(q) for s, q in st["held"].items() if Decimal(q)} if st else {}
    held = {s: q for s, q in everything.items() if s in ex.coins or s in mine}

    if st is None:
        if held:
            raise Stop(f"The account already has positions on listed coins ({', '.join(held)}). Close them first: this script only manages its own.")
        if a.command != "trade":
            raise Stop("Nothing to do: this script has not traded on this account yet.")
        if equity < a.capital:
            raise Stop(f"The account holds ${equity:,.2f}, less than --capital {a.capital:g}.")
        st = {"coins": which, "started": now, "capital": a.capital, "start_equity": equity, "peak": a.capital, "held": {}, "done": "", "halted": ""}
    elif a.capital_given and a.capital != st["capital"]:
        print(f"Note: --capital is ignored, this account started with ${st['capital']:g}. To start over: close, then delete {state_file}")
    allocation = st["capital"] + equity - st["start_equity"] - ex.transfers(st["started"])
    st["peak"] = max(st["peak"], allocation)
    usable = max(min(allocation, equity * MARGIN_USE), 0)                # leave a little for fees
    print(f"{mode.upper()} | account ${equity:,.2f} | allocation ${allocation:,.2f} (started ${st['capital']:,.2f}, peak ${st['peak']:,.2f})")

    # A smaller position than recorded means a liquidation or a manual close. Anything else was opened by someone else.
    for s in {**held, **mine}:
        q, own = held.get(s, Decimal(0)), mine.get(s, Decimal(0))
        if q < 0 or q > own:
            raise Stop(f"{s} position is {q}, but this script opened {own}. Fix it by hand in Binance first.")
        if q < own:
            print(f"WARNING: {s} position is {q}, expected {own}. It was liquidated or closed by hand.")
    st["held"] = {s: str(q) for s, q in held.items()}

    if a.command == "resume":
        st.update(halted="", peak=allocation, done="")
        save(state_file, st)
        return print("Trading is allowed again. The peak for the kill switch starts from today's allocation.")

    day, problems = now // C.DAY * C.DAY, []
    drop = 100 * (1 - allocation / st["peak"])
    halt = "closed by you" if a.command == "close" else f"fell {drop:.0f}% from its peak" if drop >= a.max_drop else st["halted"]
    if halt:
        print(f"HALTED: {halt}. Target is flat. Use 'resume' to trade again.")
        orders, ask = [(s, "SELL", q) for s, q in held.items()], {}
    elif st["done"] == C.date(day):
        return print(f"Already done for {C.date(day)}. Next run after 00:15 UTC.")
    else:
        if now < day + C.BAR:
            raise Stop("The rule trades at 00:15 UTC. Run this again after that.")
        if now > day + LATE_HOURS * 3_600_000:
            print(f"Note: running {(now - day) / 3_600_000:.0f} hours after the signal. The backtest filled at 00:15 UTC; late fills did worse.")
        day, sig = signals(now, ex.coins, held)
        rules, slot = ex.rules(), C.LEVERAGE * usable / slots
        chosen = choose(sig, held, slot, rules, slots)
        print(f"  {sum(v[0] for v in sig.values())} of {len(sig)} coins are LONG. Slots: {len(chosen)} of {slots} used, ${slot:,.2f} each: {', '.join(chosen) or 'none'}")
        ask, problems = quotes(ex, chosen)
        orders = plan(chosen, held, slot, ask, rules)

    for s, side, q in orders:
        print(f"  ORDER {side} {q} {s}" + (f", about ${float(q) * ask[s]:,.2f}" if s in ask else ""))
    if not orders:
        print("  No order needed.")
    for p in problems:
        print(f"  SKIPPED: {p}")
    if not a.send:
        return print("Plan only, nothing was sent. Add --send to trade.")
    if orders and not confirm(mode, orders):
        return print("Stopped. Nothing was sent.")
    st["halted"] = halt
    save(state_file, st)
    failed = execute(ex, orders, st, day, state_file, log_file, allocation)
    actual = {s: q for s, q in ex.positions().items() if s in ex.coins or s in mine}
    if actual != {s: Decimal(q) for s, q in st["held"].items()}:
        raise Stop("The positions in Binance do not match the orders just sent. Check the account by hand.")
    for p in failed:
        print(f"  PROBLEM: {p}")
    if any(p.startswith("SELL") for p in failed):
        raise Stop("A position that should be closed is still open. Run this again or close it by hand.")
    if not halt:
        st["done"] = C.date(day)                                         # a buy that was refused is tried again tomorrow
        save(state_file, st)
    print("Done.")


def preview(which, capital):
    now = int(C.get("time")["serverTime"])
    day, sig = signals(now, C.universe(which))
    rules = {s: {"step": Decimal(str(r["step"])), "min": r["min"]} for s, r in C.exchange_rules().items()}
    slot = C.LEVERAGE * capital * MARGIN_USE / C.SLOTS[which]
    chosen = choose(sig, {}, slot, rules, C.SLOTS[which])
    print(f"PLAN for a new ${capital:,.2f} account, signal of {C.date(day)} 00:00 UTC. No key used, nothing is sent.")
    print(f"  {sum(v[0] for v in sig.values())} of {len(sig)} coins are LONG. Slots: {len(chosen)} of {C.SLOTS[which]} used, ${slot:,.2f} each")
    ask = {s: float(C.get(f"ticker/price?symbol={urllib.parse.quote(s)}")["price"]) for s in chosen}
    orders = plan(chosen, {}, slot, ask, rules)
    print("\n".join(f"  ORDER {side} {q} {s}, about ${float(q) * ask[s]:,.2f}" for s, side, q in orders) or "  No order needed.")


def paper(which, capital, loop):
    """Simulated trading with the paper accounts of futures_crypto.py. Never talks to an account at Binance."""
    names = [which] if which else [w for w in C.PAPER if C.paper_state(w)] or ["major"]
    print(f"PAPER TRADING, simulated money, no key, nothing is sent. Accounts: {', '.join(names)}" + (". Ctrl+C stops it." if loop else ""), flush=True)
    shown = {}
    while True:
        for w in names:
            try:
                now = int(C.get("time")["serverTime"])
                if not C.paper_state(w):
                    C.paper(w, capital, None, now)
                st = C.paper_state(w)
                rows = C.paper_rows(w, st, now)
                stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
                if not rows:
                    print(f"[{stamp}] {w:6s} ${st['capital']:,.2f} | waiting for the first fill at {st['start']} 00:15 UTC", flush=True)
                    continue
                for r in rows[-3:]:                                      # orders of the last days, each shown once
                    if r["orders"] and (w, r["day"], r["orders"]) not in shown:
                        shown[w, r["day"], r["orders"]] = True
                        print(f"[{stamp}] {w:6s} {r['day']} {r['orders']}", flush=True)
                eq = rows[-1]["_equity"]
                print(f"[{stamp}] {w:6s} ${eq:,.2f} ({eq - st['capital']:+,.2f}) | holding: {', '.join(rows[-1]['holding']) or 'nothing'}", flush=True)
            except (SystemExit, OSError, ValueError) as e:
                if not loop:
                    raise
                print(f"[{datetime.now():%Y-%m-%d %H:%M}] {w:6s} not updated: {e}. Trying again in 15 minutes.", flush=True)
        if not loop:
            return
        now = int(time.time() * 1000)
        time.sleep(((now // C.BAR + 1) * C.BAR + 20_000 - now) / 1000)      # just after each 15-minute bar opens, so also at 00:15 UTC


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Trend long-only 2x on crypto futures. Sends nothing without --send.")
    ap.add_argument("command", nargs="?", choices=["trade", "close", "resume"], default="trade")
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--paper", action="store_true", help="simulated money, no testnet, no key")
    where.add_argument("--testnet", action="store_true", help="Binance futures testnet, play money")
    where.add_argument("--live", action="store_true", help="REAL MONEY")
    ap.add_argument("--send", action="store_true", help="send the orders (live also asks you to type SEND)")
    ap.add_argument("--loop", action="store_true", help="keep running, paper and testnet only")
    ap.add_argument("--coins", choices=list(C.SLOTS), help="coin set, needed on the first run of an account")
    ap.add_argument("--capital", type=float, help="dollars this script may use, set on the first run (default 500)")
    ap.add_argument("--max-drop", type=float, default=50, help="kill switch: %% fall from the peak (default 50)")
    a = ap.parse_args(argv)
    a.capital_given, a.capital = a.capital is not None, 500.0 if a.capital is None else a.capital
    if not a.capital > 0 or not 0 < a.max_drop <= 100:
        ap.error("--capital must be above 0 and --max-drop between 0 and 100")
    if a.paper:
        if a.command != "trade":
            ap.error("close and resume are for --testnet and --live")
        try:
            return paper(a.coins, a.capital if a.capital_given else None, a.loop)
        except KeyboardInterrupt:
            return print("Stopped. The accounts are saved.")
    mode = "live" if a.live else "testnet" if a.testnet else None
    if mode is None and (a.send or a.loop or a.command != "trade"):
        ap.error("choose --paper, --testnet or --live")
    if a.loop and (mode != "testnet" or not a.send or a.command != "trade"):
        ap.error("--loop works only with --paper or with --testnet --send")
    if mode is None:
        return preview(a.coins or "many", a.capital)
    while True:
        try:
            with Lock(mode):
                run(mode, a)
        except Stop as e:
            print(f"STOPPED: {e}")
            if not a.loop or isinstance(e, Unclear):
                sys.exit(1)
        except SystemExit as e:                                          # futures_crypto refuses to guess when data is missing
            if not a.loop:
                raise
            print(f"STOPPED: {e}")
        if not a.loop:
            return
        now = int(time.time() * 1000)
        wake = min((now - C.BAR) // C.DAY * C.DAY + C.DAY + C.BAR + 5000, now + 3_600_000)      # hourly retry; a finished day is skipped
        time.sleep((wake - now) / 1000)


if __name__ == "__main__":
    main()
