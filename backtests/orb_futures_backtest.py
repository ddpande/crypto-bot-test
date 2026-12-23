"""Opening-range breakout (ORB) on Binance USDT perpetual futures, 15-minute bars.

Rules, fixed before looking at any result (no tuning):
  range    first 60 minutes of the session (4 bars)
  entry    first 15m CLOSE above the range high (long) or below the low (short); fill at next bar's open
  stop     other side of the range        target   2R (twice the stop distance)
  exit     stop, target, or session end. At most one trade per session. If one bar touches
           both stop and target, the stop is assumed to come first.
  sessions UTC: 00:00 to 24:00 every day.  US: 9:30 to 16:00 New York, Monday to Friday.
  size     1x (position = account), no leverage
  costs    fee 0.05% + slippage 0.02% per side, plus actual funding payments
Control: same entry times and stop distances, but direction chosen by coin flip.

Run: python orb_futures_backtest.py      Education only, not financial advice.
"""
import json, math, pathlib, time, urllib.request
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
CACHE = HERE / "data"
CACHE.mkdir(exist_ok=True)
START, END, HOLDOUT = "2020-01-01", "2026-12-22", "2024-01-01"
FEE, SLIP, RR, RANGE_BARS = 0.0005, 0.0002, 2.0, 4
BAR = pd.Timedelta(minutes=15)
API = "https://fapi.binance.com/fapi/v1/"


def get(url):
    for i in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            return json.loads(urllib.request.urlopen(req, timeout=30).read())
        except Exception:  # noqa: BLE001
            if i == 4:
                raise
            time.sleep(5 * (i + 1))


def paged(kind, sym, path, limit, tkey):
    f = CACHE / f"{sym}_{kind}_{END}.csv"
    if f.exists():
        return pd.read_csv(f)
    t = int(pd.Timestamp(START, tz="UTC").timestamp() * 1000)
    end = int(pd.Timestamp(END, tz="UTC").timestamp() * 1000)
    rows = []
    while t < end:
        d = get(f"{API}{path}&symbol={sym}&startTime={t}&endTime={end - 1}&limit={limit}")
        if not d:
            break
        rows += d
        t = int(d[-1][tkey]) + 1
        time.sleep(0.3)
    df = pd.DataFrame(rows)
    df.to_csv(f, index=False)
    return pd.read_csv(f)


def load(sym):
    k = paged("15m", sym, "klines?interval=15m", 1500, 0).iloc[:, :5]
    k.columns = ["t", "o", "h", "l", "c"]
    k.index = pd.to_datetime(k.pop("t"), unit="ms", utc=True)
    fr = paged("funding", sym, "fundingRate?", 1000, "fundingTime")
    fr = pd.Series(fr["fundingRate"].astype(float).values,
                   index=pd.to_datetime(fr["fundingTime"], unit="ms", utc=True).dt.round("min"))
    return k[~k.index.duplicated()].astype(float), fr


def simulate(b, i, side, dist, fund, t):
    """Enter at the open of bar i. Returns gross return, funding cost, exit reason, R."""
    o, h, l, c = b
    e = o[i]
    stop, target = e - side * dist, e + side * RR * dist
    px, why, j = c[-1], "time", len(o) - 1
    for j in range(i, len(o)):
        if side * (o[j] - stop) <= 0:               # gapped through the stop
            px, why = o[j], "stop"; break
        if (l[j] <= stop) if side > 0 else (h[j] >= stop):
            px, why = stop, "stop"; break
        if (h[j] >= target) if side > 0 else (l[j] <= target):
            px, why = target, "target"; break
    f = fund[(fund.index > t[i]) & (fund.index <= t[j] + BAR)].sum() * side if len(fund) else 0.0
    return side * (px / e - 1), f, why, side * (px - e) / dist


def run(k, fr, session):
    if session == "UTC":
        s, key, nbars = k, k.index.date, 96
    else:
        ny = k.tz_convert("America/New_York")
        m = ny.index.hour * 60 + ny.index.minute
        s = ny[(m >= 570) & (m < 960) & (ny.index.dayofweek < 5)]
        key, nbars = s.index.date, 26
    fday = {d: g for d, g in fr.tz_convert(s.index.tz).groupby(fr.tz_convert(s.index.tz).index.date)}
    empty, trades, sessions, skipped = pd.Series(dtype=float), [], [], 0
    for d, g in s.groupby(key):
        if len(g) != nbars:
            skipped += 1
            continue
        sessions.append(pd.Timestamp(d))
        o, h, l, c = (g[x].values for x in "ohlc")
        hi, lo = h[:RANGE_BARS].max(), l[:RANGE_BARS].min()
        for n in range(RANGE_BARS, nbars - 1):
            side = 1 if c[n] > hi else -1 if c[n] < lo else 0
            if side:
                break
        if not side:
            continue
        i = n + 1
        dist = side * (o[i] - (lo if side > 0 else hi))
        if dist <= 0:
            continue
        fund = fday.get(d, empty)
        gr, fu, why, r = simulate((o, h, l, c), i, side, dist, fund, g.index)
        g2, f2, _, _ = simulate((o, h, l, c), i, -side, dist, fund, g.index)
        cost = 2 * (FEE + SLIP)
        trades.append(dict(date=pd.Timestamp(d), entry_time=g.index[i], side=side, range_hi=hi, range_lo=lo,
                           entry=o[i], stop_pct=dist / o[i], why=why, R=r, gross=gr,
                           funding=fu, net=gr - cost - fu, flip_net=g2 - cost - f2))
    return pd.DataFrame(trades), pd.DatetimeIndex(sessions), skipped


def summary(tr, days):
    n = len(tr)
    daily = tr.set_index("date")["net"].reindex(pd.date_range(days[0], days[-1])).fillna(0)
    eq = (1 + daily).cumprod()
    yrs = len(daily) / 365
    t = lambda x: x.mean() / x.std() * math.sqrt(len(x))
    return {"trades": n, "win%": 100 * (tr.net > 0).mean(), "gross/trade%": 100 * tr.gross.mean(), "gross t": t(tr.gross),
            "net/trade%": 100 * tr.net.mean(), "net t": t(tr.net), "net/yr%": 100 * (eq.iloc[-1] ** (1 / yrs) - 1),
            "Sharpe": daily.mean() / daily.std() * math.sqrt(365),
            "maxDD%": 100 * (eq / eq.cummax().clip(lower=1) - 1).min(), "$10k->": 10000 * eq.iloc[-1]}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    out, curves = {}, {}
    for sym in ["BTCUSDT", "ETHUSDT"]:
        k, fr = load(sym)
        print(f"{sym}: {len(k):,} bars {k.index[0]:%Y-%m-%d} to {k.index[-1]:%Y-%m-%d %H:%M}, {len(fr):,} funding payments")
        for ses in ["UTC", "US"]:
            tr, days, skipped = run(k, fr, ses)
            tr.to_csv(CACHE / f"trades_{sym}_{ses}.csv", index=False)
            name = f"{sym[:3]} {ses}"
            curves[name] = tr.set_index("date")["net"]
            for lab, a, z in [("full", START, END), ("2020-23", START, "2023-12-31"), ("2024+", HOLDOUT, END)]:
                x = tr[(tr.date >= a) & (tr.date <= z)]
                dd = days[(days >= a) & (days <= z)]
                out[f"{name} {lab}"] = summary(x, dd)
            pick = rng.random((1000, len(tr))) < 0.5
            ctrl = np.where(pick, tr.net.values, tr.flip_net.values).mean(axis=1)
            w = tr.why.value_counts(normalize=True)
            print(f"  {name}: {skipped} incomplete sessions skipped | exits: " + ", ".join(f"{a} {b:.0%}" for a, b in w.items()) +
                  f" | median stop {100 * tr.stop_pct.median():.2f}% | avg funding {100 * tr.funding.mean():+.4f}%"
                  f" | coin-flip net/trade {100 * ctrl.mean():+.3f}%, beaten {(tr.net.mean() > ctrl).mean():.0%} of 1000 times")
    pd.set_option("display.width", 220)
    print(pd.DataFrame(out).T.round(3).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 6))
    for name, r in curves.items():
        ax.plot(r.index, 10000 * (1 + r).cumprod(), label=name + " session", lw=1.5)
    ax.axhline(10000, color="k", lw=0.7)
    ax.axvline(pd.Timestamp(HOLDOUT), color="k", ls="--", lw=0.8)
    ax.set_yscale("log"); ax.set_ylabel("$10,000 grows to (log scale)"); ax.grid(alpha=0.3, which="both"); ax.legend()
    ax.set_title("Opening-range breakout on perpetual futures, 1x, after costs (dashed line: 2024 hold-out starts)")
    fig.tight_layout(); fig.savefig(HERE / "orb_futures_equity.png", dpi=130)
