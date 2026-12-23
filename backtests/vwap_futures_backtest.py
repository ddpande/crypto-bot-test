"""VWAP mean reversion on Binance USDT perpetual futures, 15-minute bars.

Rules, fixed before looking at any result (no tuning):
  VWAP     volume-weighted average of (high+low+close)/3, restarted at 00:00 UTC each day
  band     VWAP +/- 2 volume-weighted standard deviations of the same day
  signal   a 15m close outside the band when the previous close was inside its own band.
           Above the band = short, below = long. Nothing in the first 2 hours of the day
  entry    next bar's open. Not after 20:00 UTC, at most 3 trades a UTC day, one position at a time
  target   the VWAP level at the signal
  stop     half the distance to the target (so 2R); skipped if closer than 0.3%
  exit     stop, target, or end of the UTC day (stop first if a bar touches both)
  size 1x; costs, funding, data and hold-out are the same as orb_futures_backtest.py
Control: same entries and stop/target distances, direction by coin flip.

Run: python vwap_futures_backtest.py      Education only, not financial advice.
"""
import numpy as np, pandas as pd
from orb_futures_backtest import load, CACHE, HERE, START, END, HOLDOUT, RR
from pullback_futures_backtest import simulate, daily, stats, COST, MIN_STOP, MAX_TRADES, LAST_ENTRY_BAR

BAND, WARMUP = 2.0, 8                                          # standard deviations, bars


def load_volume(sym, index):
    raw = pd.read_csv(CACHE / f"{sym}_15m_{END}.csv", usecols=[0, 5])
    v = pd.Series(raw.iloc[:, 1].astype(float).values, index=pd.to_datetime(raw.iloc[:, 0], unit="ms", utc=True))
    return v[~v.index.duplicated()].reindex(index)


def run(k, fr, vol):
    o, h, l, c = (k[x].values for x in "ohlc")
    day = k.index.normalize()
    tp = (k.h + k.l + k.c) / 3
    ref = tp.groupby(day).transform("first")                   # subtract the day's first price: keeps the variance accurate
    x = tp - ref
    cv, cx, cxx = (s.groupby(day).cumsum() for s in (vol, vol * x, vol * x * x))
    m = cx / cv
    sd = np.sqrt((cxx / cv - m * m).clip(lower=0)).values
    vwap = (ref + m).values
    z = np.where(sd > 0, (c - vwap) / np.where(sd > 0, sd, 1), 0)
    fpay = fr.groupby(fr.index.round("15min") - pd.Timedelta(minutes=15)).sum().reindex(k.index).fillna(0).values
    fcum = np.concatenate([[0], np.cumsum(fpay)])
    bar = (k.index.hour * 4 + k.index.minute // 15).values
    n, rows, busy, count, today = len(k), [], -1, 0, None
    for i in np.flatnonzero((np.abs(z) > BAND) & (bar >= WARMUP) & (bar < LAST_ENTRY_BAR)):
        if day[i] != today:
            today, count = day[i], 0
        a = i + 1
        if abs(z[i - 1]) > BAND or i <= busy or count >= MAX_TRADES or a >= n:
            continue
        s, e = -int(np.sign(z[i])), o[a]
        dist = s * (vwap[i] - e) / RR
        if dist / e < MIN_STOP:
            continue
        last = min(a + 95 - bar[a], n - 1)
        g, why, j = simulate(o, h, l, c, a, last, s, dist)
        g2, _, j2 = simulate(o, h, l, c, a, last, -s, dist)
        fu, f2 = s * (fcum[j + 1] - fcum[a]), -s * (fcum[j2 + 1] - fcum[a])
        rows.append((k.index[a].tz_localize(None).normalize(), k.index[a], s, e, e - s * dist, dist / e, why,
                     k.index[j], g, fu, g - COST - fu, g2 - COST - f2))
        busy, count = j - 1, count + 1                         # exit happens inside bar j; bar j's close may signal again
    return pd.DataFrame(rows, columns="date entry_time side entry stop stop_pct why exit_bar gross funding net flip_net".split())


if __name__ == "__main__":
    rng, out, curves = np.random.default_rng(0), {}, {}
    for sym in ["BTCUSDT", "ETHUSDT"]:
        k, fr = load(sym)
        tr = run(k, fr, load_volume(sym, k.index))
        tr.to_csv(CACHE / f"vwap_{sym}.csv", index=False)
        curves[sym[:3]] = daily(tr)
        for lab, a, b in [("full", START, "2026-12-21"), ("2020-23", START, "2023-12-31"), ("2024+", HOLDOUT, "2026-12-21")]:
            out[f"{sym[:3]} {lab}"] = stats(tr, a, b)
        flips = rng.random((1000, len(tr))) < 0.5
        ctrl = np.where(flips, tr.net.values, tr.flip_net.values).mean(axis=1)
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
    ax.set_title("VWAP mean reversion on perpetual futures, 1x, after costs (dashed line: 2024 hold-out starts)")
    fig.tight_layout(); fig.savefig(HERE / "vwap_futures_equity.png", dpi=130)
