"""Intraday trend pullback on Binance USDT perpetual futures, 15-minute bars.

Rules, fixed before looking at any result (no tuning):
  trend     last COMPLETED 1h close above its 50-hour average = long only, below = short only
  pullback  a 15m close on the wrong side of the 20-bar EMA, then a 15m close back on the trend side
  entry     next bar's open. Not after 20:00 UTC, at most 3 trades a UTC day, one position at a time
  stop      extreme of the pullback (including the signal bar); skipped if closer than 0.3%
  target    2R      exit    stop, target, or end of the UTC day (stop first if a bar touches both)
  size 1x; costs, funding, data and hold-out are the same as orb_futures_backtest.py
Control: same entries and stop distances, direction by coin flip.

Run: python pullback_futures_backtest.py      Education only, not financial advice.
"""
import numpy as np, pandas as pd
from orb_futures_backtest import load, summary, CACHE, HERE, START, END, HOLDOUT, FEE, SLIP, RR

TREND_H, EMA_N, MIN_STOP, MAX_TRADES, LAST_ENTRY_BAR = 50, 20, 0.003, 3, 80   # bar 80 = 20:00 UTC
COST = 2 * (FEE + SLIP)


def simulate(o, h, l, c, i, last, side, dist):
    e = o[i]
    stop, target = e - side * dist, e + side * RR * dist
    for j in range(i, last + 1):
        if side * (o[j] - stop) <= 0:
            return side * (o[j] / e - 1), "stop", j
        if (l[j] <= stop) if side > 0 else (h[j] >= stop):
            return side * (stop / e - 1), "stop", j
        if (h[j] >= target) if side > 0 else (l[j] <= target):
            return side * (target / e - 1), "target", j
    return side * (c[last] / e - 1), "time", last


def run(k, fr):
    o, h, l, c = (k[x].values for x in "ohlc")
    h1 = k["c"].resample("1h").last()
    tr1 = np.sign(h1 - h1.rolling(TREND_H).mean())
    tr1.index = tr1.index + pd.Timedelta(minutes=45)          # known at the close of the hour's last 15m bar
    trend = tr1.reindex(k.index).ffill().fillna(0).values
    ema = k["c"].ewm(span=EMA_N, adjust=False).mean().values
    # a payment at time T hits whoever holds through the bar ending at T
    fpay = fr.groupby(fr.index.round("15min") - pd.Timedelta(minutes=15)).sum().reindex(k.index).fillna(0).values
    fcum = np.concatenate([[0], np.cumsum(fpay)])
    bar = (k.index.hour * 4 + k.index.minute // 15).values
    n, i, count, rows = len(k), 200, 0, []
    pb, side0 = None, 0                                        # pullback extreme, trend side it belongs to
    busy = -1
    while i < n - 1:
        if bar[i] == 0:
            count = 0
        s = trend[i]
        if s != side0:
            pb, side0 = None, s
        if s != 0:
            wrong = s * (c[i] - ema[i]) < 0
            ext = l[i] if s > 0 else h[i]
            if wrong:
                pb = ext if pb is None else (min(pb, ext) if s > 0 else max(pb, ext))
            elif pb is not None:
                stop = min(pb, ext) if s > 0 else max(pb, ext)
                pb = None
                e = o[i + 1]
                dist = s * (e - stop)
                if i > busy and bar[i + 1] != 0 and bar[i + 1] <= LAST_ENTRY_BAR and count < MAX_TRADES and dist / e >= MIN_STOP:
                    a, last = i + 1, min(i + 1 + 95 - bar[i + 1], n - 1)
                    g, why, j = simulate(o, h, l, c, a, last, s, dist)
                    g2, _, j2 = simulate(o, h, l, c, a, last, -s, dist)
                    fu, f2 = s * (fcum[j + 1] - fcum[a]), -s * (fcum[j2 + 1] - fcum[a])
                    rows.append((k.index[a].tz_localize(None).normalize(), k.index[a], int(s), e, stop, dist / e, why,
                                 k.index[j], g, fu, g - COST - fu, g2 - COST - f2))
                    busy, count = j - 1, count + 1             # exit happens inside bar j; bar j's close may signal again
        i += 1
    return pd.DataFrame(rows, columns="date entry_time side entry stop stop_pct why exit_bar gross funding net flip_net".split())


def daily(tr):
    return tr.groupby("date")["net"].sum()


def stats(tr, a, z):
    x = tr[(tr.date >= a) & (tr.date <= z)]
    s = summary(x.drop_duplicates("date").assign(net=daily(x).values), pd.DatetimeIndex([a, z]))   # equity from daily sums
    t = lambda v: v.mean() / v.std() * len(v) ** 0.5
    s.update({"trades": len(x), "win%": 100 * (x.net > 0).mean(), "gross/trade%": 100 * x.gross.mean(), "gross t": t(x.gross),
              "net/trade%": 100 * x.net.mean(), "net t": t(x.net)})
    return s


if __name__ == "__main__":
    rng, out, curves = np.random.default_rng(0), {}, {}
    for sym in ["BTCUSDT", "ETHUSDT"]:
        tr = run(*load(sym))
        tr.to_csv(CACHE / f"pullback_{sym}.csv", index=False)
        curves[sym[:3]] = daily(tr)
        for lab, a, z in [("full", START, "2026-12-21"), ("2020-23", START, "2023-12-31"), ("2024+", HOLDOUT, "2026-12-21")]:
            out[f"{sym[:3]} {lab}"] = stats(tr, a, z)
        ctrl = np.where(rng.random((1000, len(tr))) < 0.5, tr.net.values, tr.flip_net.values).mean(axis=1)
        w = tr.why.value_counts(normalize=True)
        be = 100 * (tr.gross - tr.funding).mean()
        print(f"{sym}: exits " + ", ".join(f"{a} {b:.0%}" for a, b in w.items()) + f" | median stop {100 * tr.stop_pct.median():.2f}%"
              f" | break-even round-trip cost {be:+.3f}% (assumed {100 * COST:.2f}%) | coin-flip net/trade {100 * ctrl.mean():+.3f}%, "
              f"beaten {(tr.net.mean() > ctrl).mean():.0%} of 1000 | gross long {100 * tr.gross[tr.side > 0].mean():+.3f}% short {100 * tr.gross[tr.side < 0].mean():+.3f}%")
    pd.set_option("display.width", 220)
    print(pd.DataFrame(out).T.round(3).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 6))
    for name, r in curves.items():
        ax.plot(r.index, 10000 * (1 + r).cumprod(), label=name, lw=1.5)
    ax.axhline(10000, color="k", lw=0.7); ax.axvline(pd.Timestamp(HOLDOUT), color="k", ls="--", lw=0.8)
    ax.set_yscale("log"); ax.set_ylabel("$10,000 grows to (log scale)"); ax.grid(alpha=0.3, which="both"); ax.legend()
    ax.set_title("Intraday trend pullback on perpetual futures, 1x, after costs (dashed line: 2024 hold-out starts)")
    fig.tight_layout(); fig.savefig(HERE / "pullback_futures_equity.png", dpi=130)
