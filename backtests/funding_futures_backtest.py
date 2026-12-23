"""Funding-rate extremes on Binance USDT perpetual futures, 15-minute bars. Funding only: no open-interest data.

Rules, fixed before looking at any result (no tuning):
  crowded longs   funding payment above the 95th percentile of the previous 90 days AND above the 0.01% default
  crowded shorts  funding payment below the 5th percentile of the previous 90 days AND below zero
  turn            within 24 hours of that payment, a 15m close below the lowest low of the previous 8 hours
                  (crowded longs: go short) or above their highest high (crowded shorts: go long)
  entry           next bar's open. Each extreme payment is used once, one position at a time
  stop            other side of that 8-hour range (including the signal bar); skipped if closer than 0.3%
  target          2R      exit   stop, target, or after 3 days (stop first if a bar touches both)
  size 1x; costs, funding, data and hold-out are the same as orb_futures_backtest.py
Control: same entries and stop distances, direction by coin flip.
Each trade's whole result is booked on its entry date, so drawdowns are approximate.

Run: python funding_futures_backtest.py      Education only, not financial advice.
"""
import numpy as np, pandas as pd
from orb_futures_backtest import load, CACHE, HERE, START, HOLDOUT
from pullback_futures_backtest import simulate, daily, stats, COST, MIN_STOP

LOOKBACK, HI, LO, DEFAULT = "90D", 0.95, 0.05, 0.0001
TURN_BARS, ARMED_BARS, MAX_HOLD = 32, 96, 288                  # 8 hours, 24 hours, 3 days


def extremes(fr):
    r = fr.rolling(LOOKBACK, closed="left")                    # earlier payments only
    ready = fr.index >= fr.index[0] + pd.Timedelta(LOOKBACK)
    side = np.where(ready & (fr > r.quantile(HI)) & (fr > DEFAULT), -1, np.where(ready & (fr < r.quantile(LO)) & (fr < 0), 1, 0))
    return pd.Series(side, index=fr.index.round("15min"))


def run(k, fr):
    o, h, l, c = (k[x].values for x in "ohlc")
    fpay = fr.groupby(fr.index.round("15min") - pd.Timedelta(minutes=15)).sum().reindex(k.index).fillna(0).values
    fcum = np.concatenate([[0], np.cumsum(fpay)])
    ext = extremes(fr).reindex(k.index).fillna(0).astype(int).values   # payment at the open of bar i, usable from bar i's close
    hh = k.h.rolling(TURN_BARS).max().shift(1).values
    ll = k.l.rolling(TURN_BARS).min().shift(1).values
    n, rows, busy, side, until = len(k), [], -1, 0, -1
    for i in range(TURN_BARS, n - 1):
        if ext[i]:
            side, until = ext[i], i + ARMED_BARS - 1
        if not side or i > until or i <= busy:
            continue
        if not (c[i] < ll[i] if side < 0 else c[i] > hh[i]):
            continue
        s, a = side, i + 1
        e = o[a]
        stop = max(hh[i], h[i]) if s < 0 else min(ll[i], l[i])
        dist = s * (e - stop)
        if dist / e < MIN_STOP:
            continue
        last = min(a + MAX_HOLD - 1, n - 1)
        g, why, j = simulate(o, h, l, c, a, last, s, dist)
        g2, _, j2 = simulate(o, h, l, c, a, last, -s, dist)
        fu, f2 = s * (fcum[j + 1] - fcum[a]), -s * (fcum[j2 + 1] - fcum[a])
        rows.append((k.index[a].tz_localize(None).normalize(), k.index[a], s, e, stop, dist / e, why,
                     k.index[j], g, fu, g - COST - fu, g2 - COST - f2))
        busy, side = j - 1, 0
    return pd.DataFrame(rows, columns="date entry_time side entry stop stop_pct why exit_bar gross funding net flip_net".split())


if __name__ == "__main__":
    rng, out, curves = np.random.default_rng(0), {}, {}
    for sym in ["BTCUSDT", "ETHUSDT"]:
        k, fr = load(sym)
        ex = extremes(fr)
        tr = run(k, fr)
        tr.to_csv(CACHE / f"fundext_{sym}.csv", index=False)
        curves[sym[:3]] = daily(tr)
        for lab, a, b in [("full", START, "2026-12-21"), ("2020-23", START, "2023-12-31"), ("2024+", HOLDOUT, "2026-12-21")]:
            out[f"{sym[:3]} {lab}"] = stats(tr, a, b)
        for lab, s in [("long", 1), ("short", -1)]:
            out[f"{sym[:3]} {lab}s only"] = stats(tr[tr.side == s], START, "2026-12-21")
        ctrl = np.where(rng.random((1000, len(tr))) < 0.5, tr.net.values, tr.flip_net.values).mean(axis=1)
        w = tr.why.value_counts(normalize=True)
        hold = ((tr.exit_bar - tr.entry_time).dt.total_seconds() / 3600).median()
        print(f"{sym}: extreme payments {int((ex < 0).sum())} high, {int((ex > 0).sum())} low of {len(fr)} | exits "
              + ", ".join(f"{a} {b:.0%}" for a, b in w.items()) + f" | median stop {100 * tr.stop_pct.median():.2f}%, hold {hold:.0f}h"
              f" | avg funding cost {100 * tr.funding.mean():+.4f}% | break-even round-trip cost {100 * (tr.gross - tr.funding).mean():+.3f}% (assumed {100 * COST:.2f}%)"
              f" | coin-flip net/trade {100 * ctrl.mean():+.3f}%, beaten {(tr.net.mean() > ctrl).mean():.0%} of 1000")
        print("  net % by year: " + ", ".join(f"{y} {100 * ((1 + g).prod() - 1):+.0f} ({len(g)})" for y, g in tr.groupby(tr.date.dt.year).net))
    pd.set_option("display.width", 220)
    print(pd.DataFrame(out).T.round(3).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 6))
    for name, r in curves.items():
        ax.step(r.index, 10000 * (1 + r).cumprod(), where="post", label=name, lw=1.5)
    ax.axhline(10000, color="k", lw=0.7); ax.axvline(pd.Timestamp(HOLDOUT), color="k", ls="--", lw=0.8)
    ax.set_yscale("log"); ax.set_ylabel("$10,000 grows to (log scale)"); ax.grid(alpha=0.3, which="both"); ax.legend()
    ax.set_title("Funding extremes on perpetual futures, 1x, after costs (dashed line: 2024 hold-out starts)")
    fig.tight_layout(); fig.savefig(HERE / "funding_futures_equity.png", dpi=130)
