"""Crypto futures helper: trend following on Binance USDT perpetuals, 2x, many coins.

NEVER PLACES AN ORDER. It reads free public prices, needs no API key, and only prints and writes files.

Rule: a coin is LONG while its last finished daily close (00:00 UTC) is above its 50-day average, otherwise flat.
Five coin sets, each with its own paper account:
  many    trader/coins.json, market cap above $50 million (refresh about once a month: python coins.py), at most 10 held
  major   BTC and ETH, at most 2 held
  plus    BTC, ETH, XRP, SOL, HYPE and 1000PEPE, all 6 can be held (backtests/plus_coins_backtest.py)
  major_ls, plus_ls   the same coins, but SHORT instead of flat below the average. The other three sets never short
The account is split into equal slots (10, 2 or 6), position = leverage x slot. A coin keeps its slot until its signal ends. A free
slot goes to the largest coin by market cap with a LONG signal that the slot can afford. Empty slots stay in cash. Once a day
at 00:15 UTC.

WARNING: in the backtest (backtests/many_coins_backtest.py) `many` lost nearly the whole account while `major` made money. Shorting made
the results less reliable: `plus_ls` earned almost nothing, `major_ls` lost with most other averages (backtests/long_short_backtest.py).

  python futures_crypto.py                         today's coins and sizes for $500, set `many`
  python futures_crypto.py --coins major           same for BTC and ETH
  python futures_crypto.py --paper --loop          keep the paper accounts up to date every 15 minutes (--coins for one account)
  python futures_crypto.py paper --coins many      start that paper account, later: update it (missed days are filled in)

The paper account uses real prices, real funding, exchange minimum orders, liquidation, and 0.07% cost per side for BTC and
ETH, 0.15% for other coins. Files in trader/: futures_crypto_paper (major), futures_crypto_paper_<set> for the others, .json and .csv.
To start over, delete the .json file.

Backtests: backtests/many_coins_backtest.py and futures_levels_backtest.py. The rule can lose most of the account and its edge
did not pass the luck test. Education only, not financial advice.
"""
import argparse, csv, json, math, os, pathlib, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

API = "https://fapi.binance.com/fapi/v1/"
OUT = pathlib.Path(__file__).resolve().parent / "trader"
PAPER = {"major": "futures_crypto_paper", "many": "futures_crypto_paper_many", "plus": "futures_crypto_paper_plus",
         "major_ls": "futures_crypto_paper_major_ls", "plus_ls": "futures_crypto_paper_plus_ls"}
SLOTS = {"major": 2, "many": 10, "plus": 6, "major_ls": 2, "plus_ls": 6}
PLUS = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "SOLUSDT", "HYPEUSDT", "1000PEPEUSDT"]
COINS = {"BTCUSDT": 50.0, "ETHUSDT": 20.0}              # smallest order in dollars, used when no exchange rules are given
MA, LEVERAGE, COST, COST_OTHER, MAINT, MAINT_OTHER, STEP = 50, 2, 0.0007, 0.0015, 0.005, 0.015, 0.001
DAY, BAR = 86_400_000, 900_000                          # milliseconds


# ---------------------------------------------------------------- data
def get(path):
    for i in range(4):
        try:
            req = urllib.request.Request(API + path, headers={"User-Agent": "Mozilla/5.0"})
            return json.loads(urllib.request.urlopen(req, timeout=20).read())
        except Exception as e:  # noqa: BLE001
            if i == 3:
                sys.exit(f"Binance data unavailable ({e}). No signal: do not guess a position.")
            time.sleep(2 * (i + 1))


def paged(path, start, limit, key):
    rows = []
    while True:
        d = get(f"{path}&startTime={start}&limit={limit}")
        rows += d
        if len(d) < limit:
            return rows
        start = int(d[-1][key]) + 1


def can_short(which):
    return which.endswith("_ls")


def side_name(side):
    return {1: "LONG", -1: "SHORT"}.get(int(side), "FLAT")


def count(sig):
    """How many coins are LONG, and SHORT if there are any, for example `3 LONG, 2 SHORT`."""
    n = [sum(v[0] == k for v in sig.values()) for k in (1, -1)]
    return f"{n[0]} LONG" + (f", {n[1]} SHORT" if n[1] else "")


def universe(which="many"):
    """Coins from the largest to the smallest market cap."""
    if which in ("major", "major_ls"):
        return list(COINS)
    if which in ("plus", "plus_ls"):
        return list(PLUS)
    f = OUT / "coins.json"
    if not f.exists():
        sys.exit("The coin list is missing. Run: python coins.py")
    d = json.loads(f.read_text(encoding="utf-8"))
    age = (datetime.now(timezone.utc) - datetime.strptime(d["date"], "%Y-%m-%d").replace(tzinfo=timezone.utc)).days
    if age > 35:
        print(f"Note: the coin list is {age} days old. Refresh it with: python coins.py")
    return list(d["coins"])


def exchange_rules():
    out = {}
    for s in get("exchangeInfo")["symbols"]:
        f = {x["filterType"]: x for x in s["filters"]}
        if s["status"] == "TRADING" and "LOT_SIZE" in f and "MIN_NOTIONAL" in f:
            out[s["symbol"]] = {"step": max(float(f[k]["stepSize"]) for k in ("LOT_SIZE", "MARKET_LOT_SIZE")), "min": float(f["MIN_NOTIONAL"]["notional"])}
    return out


def closes(coins, first, now):
    """symbol -> {day: finished close}, from MA days before `first`."""
    def one(s):
        limit = min(1500, (now - first) // DAY + MA + 2)
        rows = paged(f"klines?symbol={urllib.parse.quote(s)}&interval=1d", first - MA * DAY, int(limit), 0)
        return s, {r[0]: float(r[4]) for r in rows if r[6] < now}
    with ThreadPoolExecutor(8) as ex:
        return dict(ex.map(one, coins))


def fetch_day(s, day):
    """15-minute bars and funding from 00:15 of `day` to 00:15 of the next."""
    q = urllib.parse.quote(s)
    bars = get(f"klines?symbol={q}&interval=15m&startTime={day + BAR}&endTime={day + DAY + BAR}&limit=97")
    fund = get(f"fundingRate?symbol={q}&startTime={day + BAR + 1}&endTime={day + DAY + BAR // 2}&limit=100")
    return {r[0]: tuple(map(float, r[1:5])) for r in bars}, [(round(int(r["fundingTime"]) / BAR) * BAR, float(r["fundingRate"])) for r in fund]


# ---------------------------------------------------------------- rule
def signal(close, day, short=False):
    """(side, last close, average): side is 1 long, 0 flat, and with `short` -1 short. Uses only days finished before `day` starts."""
    want = [day - k * DAY for k in range(1, MA + 1)]
    if any(t not in close for t in want):
        sys.exit(f"Daily prices are incomplete for {date(day)}. No signal: do not guess a position.")
    avg = sum(close[t] for t in want) / MA
    last = close[want[0]]
    return (1 if last > avg else -1 if short and last < avg else 0), last, avg


def signals(close, day, held=(), short=False):
    """symbol -> (side, close, average). A coin without complete prices is left out, unless it is held: then stop."""
    out = {}
    for s, c in close.items():
        try:
            out[s] = signal(c, day, short)
        except SystemExit:
            if s in held:
                raise
    return out


def pick(sig, held, slots, affordable):
    """Coins that own a slot: held coins that still have a signal, then the largest others that have one. `sig` is ordered by market cap."""
    keep = [s for s in sig if s in held and sig[s][0]]
    free = [s for s in sig if s not in held and sig[s][0] and affordable(s)]
    return keep + free[:max(slots - len(keep), 0)]


def quantity(dollars, price, step=STEP):
    return round(math.floor(dollars / price / step + 1e-9) * step, 10)


def run_day(day, eq, q, close, load, leverage, slots, rules, short=False):
    """One day from 00:15 to 00:15. `q`: symbol -> quantity (negative when short), changed in place. Returns the row, or None before the first bar."""
    sig = signals(close, day, [s for s in q if q[s]], short)
    slot = leverage * eq / slots
    chosen = pick(sig, {s for s in q if q[s]}, slots, lambda s: s in rules and quantity(slot, sig[s][1], rules[s]["step"]) * sig[s][1] >= rules[s]["min"])
    touched = [s for s in {**dict.fromkeys(chosen), **{s: None for s in q if q[s]}}]
    data = {s: load(s, day) for s in touched}
    if any(day + BAR not in bars for bars, _ in data.values()):
        return None
    cost, change, fill = 0.0, [], {s: bars[day + BAR][0] for s, (bars, _) in data.items()}
    for s in touched:
        r, have = rules.get(s, {"step": STEP, "min": 5.0}), q.get(s, 0.0)
        want = sig[s][0] * quantity(slot, fill[s], r["step"]) if s in chosen else 0.0
        if abs(want) * fill[s] < r["min"] and have * want <= 0:
            want = 0.0
        if want == 0 or abs(want - have) * fill[s] >= r["min"]:
            if want != have:
                change.append(f"{'BUY' if want > have else 'SELL'} {abs(want - have):.10g} {s} @ {fill[s]:g}")
            cost += abs(want - have) * fill[s] * (COST if s in COINS else COST_OTHER)
            q[s] = want
    eq -= cost
    margin, pnl, funding, done = eq / slots, 0.0, 0.0, True
    for s in touched:
        bars, fund = data[s]
        window = [bars[t] for t in range(day + BAR, day + DAY + BAR, BAR) if t in bars]
        after = bars.get(day + DAY + BAR)
        done &= after is not None
        mark = after[0] if after else window[-1][3]
        pay = q[s] * fill[s] * sum(r for t, r in fund if day + BAR < t <= day + DAY)
        result, worst = q[s] * (mark - fill[s]) - pay, min(b[2] for b in window) if q[s] > 0 else max(b[1] for b in window)
        if q[s] and q[s] * (worst - fill[s]) <= -(margin - (MAINT if s in COINS else MAINT_OTHER) * abs(q[s]) * fill[s]):
            result, pay = -margin, 0.0
            change.append(f"LIQUIDATED {s}")
            q[s] = 0.0
        pnl += max(result, -margin)
        funding += pay
    for s in [s for s in q if not q[s]]:
        del q[s]
    return {"day": date(day), "finished": done, "equity": round(eq + pnl, 2), "orders": "; ".join(change), "cost": round(cost, 4),
            "funding": round(funding, 4), "holding": dict(q), "_equity": eq + pnl}


def simulate(data, start, capital, leverage, slots=None, rules=None, short=False):
    """Replay every day since `start` from prices already in memory. The last day may still be running."""
    rules = rules or {s: {"step": STEP, "min": m} for s, m in COINS.items()}
    close, load = {s: d["close"] for s, d in data.items()}, lambda s, day: (data[s]["bars"], data[s]["fund"])
    eq, q, rows, day = capital, {}, [], start
    while all(day + BAR in d["bars"] for d in data.values()):
        rows.append(run_day(day, eq, q, close, load, leverage, slots or len(data), rules, short))
        rows[-1]["finished"] &= all(day + DAY + BAR in d["bars"] for d in data.values())
        eq, day = rows[-1]["_equity"], day + DAY
    return rows


# ---------------------------------------------------------------- commands
def date(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d")


def show_position(which, capital, leverage, now):
    day = now // DAY * DAY
    coins, rules, slots = universe(which), exchange_rules(), SLOTS[which]
    sig, slot = signals(closes(coins, day, now), day, short=can_short(which)), leverage * capital / slots
    chosen = pick(sig, (), slots, lambda s: s in rules and quantity(slot, sig[s][1], rules[s]["step"]) * sig[s][1] >= rules[s]["min"])
    print(f"TREND {'LONG/SHORT' if can_short(which) else 'LONG-ONLY'} {leverage}x | ${capital:,.2f} account | signal from the {date(day - DAY)} close (00:00 UTC) | no order is sent")
    print(f"{len(sig)} coins: {count(sig)}, at most {slots} are held, ${slot:,.2f} each\n")
    for s in chosen:
        price = float(get(f"ticker/price?symbol={urllib.parse.quote(s)}")["price"])
        q = quantity(slot, price, rules[s]["step"])
        print(f"{side_name(sig[s][0]):5s} {s:14s} close {sig[s][1]:,.6g} vs average {sig[s][2]:,.6g} ({100 * (sig[s][1] / sig[s][2] - 1):+.1f}%) | now {price:,.6g} | size {q:.10g} = ${q * price:,.2f}")
    print("No coin qualifies: stay in cash." if not chosen else f"{slots - len(chosen)} slot(s) stay in cash." if len(chosen) < slots else "")
    print(f"Next check: after {date(day + DAY)} 00:00 UTC.")


def save_json(path, value):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=1), encoding="utf-8")
    for i in range(20):                                      # Windows refuses while another program is reading the file
        try:
            return os.replace(tmp, path)
        except PermissionError:
            if i == 19:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.1)


def paper_state(which):
    """Saved paper account or None. Accounts from the first version have no slots or saved days."""
    f = OUT / f"{PAPER[which]}.json"
    return {"slots": 2, "days": [], **json.loads(f.read_text(encoding="utf-8"))} if f.exists() else None


def paper_rows(which, st, now):
    """Finished days come from the saved account, newer ones are calculated and added to it."""
    rows = list(st["days"])
    day = to_ms(st["start"]) + len(rows) * DAY
    if now < day + BAR:
        return rows
    coins, rules = universe(which), exchange_rules()
    held = dict(rows[-1]["holding"]) if rows else {}
    close = closes(list(dict.fromkeys(coins + list(held))), day, now)
    for s in set(close) - set(coins):                                    # left the coin list: no signal, so it is closed
        close[s] = {t: 0.0 for t in close[s]}
    eq = rows[-1]["_equity"] if rows else st["capital"]
    while now >= day + BAR:
        row = run_day(day, eq, held, close, fetch_day, st["leverage"], st["slots"], rules, can_short(which))
        if row is None:
            break
        row["finished"] &= now >= day + DAY + BAR
        rows.append(row)
        if not row["finished"]:
            break
        eq, day = row["_equity"], day + DAY
    st["days"] = [r for r in rows if r["finished"]]
    save_json(OUT / f"{PAPER[which]}.json", st)
    return rows


def to_ms(text):
    return int(datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def paper(which, capital, leverage, now):
    state, log = OUT / f"{PAPER[which]}.json", OUT / f"{PAPER[which]}.csv"
    st = paper_state(which)
    if st:
        if capital is not None or leverage is not None:
            print("Note: the paper account keeps the settings it started with; --capital and --leverage are ignored.")
    else:
        day = now // DAY * DAY
        first = day if now < day + BAR else day + DAY           # never trade a price that has already passed
        st = {"start": date(first), "capital": capital or 500.0, "leverage": leverage or LEVERAGE, "slots": SLOTS[which], "ma": MA, "days": []}
        OUT.mkdir(exist_ok=True)
        save_json(state, st)
        print(f"Paper account created: {state}")
    if st["ma"] != MA:
        sys.exit("The rule in this script was changed after the paper account started. Restore it, or delete the .json to start over.")
    print(f"PAPER ACCOUNT `{which}` {st['leverage']}x | started {st['start']} with ${st['capital']:,.2f}")
    start = to_ms(st["start"])
    if now < start + BAR:
        return print(f"First fill at {st['start']} 00:15 UTC. Run this again after that.")
    rows = paper_rows(which, st, now)
    if not rows:
        return print("The first 15-minute bar is not available yet. Try again in a few minutes.")
    with log.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, [k for k in rows[0] if k != "_equity"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    eq = peak = st["capital"]
    drop = 0.0
    for r in rows:
        eq = r["_equity"]
        peak = max(peak, eq)
        drop = min(drop, eq / peak - 1)
    print(f"Equity ${eq:,.2f} ({eq - st['capital']:+,.2f}, {100 * (eq / st['capital'] - 1):+.1f}%) | worst drop {100 * drop:.1f}% | {len(rows)} day(s)")
    print("Holding: " + (", ".join(f"{s} {n:.10g}" for s, n in rows[-1]["holding"].items()) or "nothing"))
    for r in [r for r in rows if r["orders"]][-5:]:
        print(f"  {r['day']}  {r['orders']}")
    print(f"Daily log: {log}")


def watch(which, capital, leverage, loop):
    """Simulated trading with the paper accounts, once or every 15 minutes. Never talks to an account at Binance."""
    names = [which] if which else [w for w in PAPER if paper_state(w)] or ["major"]
    print(f"PAPER TRADING, simulated money, no key, nothing is sent. Accounts: {', '.join(names)}" + (". Ctrl+C stops it." if loop else ""), flush=True)
    shown = {}
    while True:
        for w in names:
            try:
                now = int(get("time")["serverTime"])
                if not paper_state(w):
                    paper(w, capital, leverage, now)
                st = paper_state(w)
                rows = paper_rows(w, st, now)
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
        time.sleep(((now // BAR + 1) * BAR + 20_000 - now) / 1000)      # just after each 15-minute bar opens, so also at 00:15 UTC


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Trend signals and paper trading for crypto futures. Never places orders.")
    ap.add_argument("command", nargs="?", choices=["signal", "paper"], default="signal")
    ap.add_argument("--coins", choices=list(SLOTS), help="default many; with --paper: every account that exists")
    ap.add_argument("--paper", action="store_true", help="update the paper accounts, simulated money")
    ap.add_argument("--loop", action="store_true", help="with --paper: keep running")
    ap.add_argument("--capital", type=float)
    ap.add_argument("--leverage", type=int, choices=[1, 2])
    a = ap.parse_args(argv)
    if a.capital is not None and a.capital <= 0:
        ap.error("--capital must be above zero")
    if a.loop and not (a.paper or a.command == "paper"):
        ap.error("--loop needs --paper")
    if a.paper or a.loop:
        try:
            return watch(a.coins, a.capital, a.leverage, a.loop)
        except KeyboardInterrupt:
            return print("Stopped. The accounts are saved.")
    a.coins = a.coins or "many"
    now = int(get("time")["serverTime"])
    if a.command == "paper":
        paper(a.coins, a.capital, a.leverage, now)
    else:
        show_position(a.coins, a.capital or 500.0, a.leverage or LEVERAGE, now)


if __name__ == "__main__":
    main()
