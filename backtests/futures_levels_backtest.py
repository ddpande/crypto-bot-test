"""A small account on Binance USDT perpetual futures (BTC, ETH).

SELECTED STRATEGY: trend_long at 2x. Long a coin while its 00:00 UTC price is above its 50-day average, otherwise flat.
Never short. Half the account per coin, so at most 1x the account in each coin and 2x in total.

Why this one (data to 2026-12-21):
  - trend was the only family with a significant alpha (t 2.5); its timing beat 99% of random dates (only tested for trend)
  - long-only was steadier across average lengths and less sensitive to late fills than long/short
  - the daily mean-reversion and pairs rules and every intraday rule tested here lost money
Warnings:
  - not proven: the deflated Sharpe is 43%, the pass mark is 95%; 50 days was the luckiest average of those tried
  - 2x is the user's choice, the tests favoured 1x: since Aug 2020 the worst drop was 85% at 2x against 57% at 1x
  - since Aug 2020, 3x fell as much as 95% and 5x and 10x lost the whole account. Paper trade with these rules frozen before using money

All rules compared (--all). Fixed before looking at any result (no tuning). Half the account per coin, except pairs:
  trend_long   long above the 50-day average, else flat
  trend_ls     long above, short below the 50-day average
  momentum     long if the 90-day return is positive, short if negative
  breakout     long at a 20-day closing high, short at a 20-day closing low, exit at the opposite 10-day extreme
  meanrev      long if RSI(2) < 10 above the 200-day average, short if RSI(2) > 90 below it, exit across the 5-day average
  pairs        BTC against ETH, 60-day z-score of the log price ratio: enter at 2, exit at 0
  hold         always long, for comparison
Daily signal at 00:00 UTC, filled 15 minutes later. Position size = leverage x account share, reset daily, but orders under
the exchange minimum ($50 BTC, $20 ETH) or lot step (0.001) are not sent. Isolated margin: if the price moves against the
position by 1/leverage less 0.5% maintenance during the day, that coin's whole margin is lost.
Costs 0.07% per side (0.05% fee, 0.02% slippage) plus actual funding.
Intraday rules (ORB, pullback, VWAP, funding extremes) reuse the trades saved by the older scripts in this folder.

Run: ..\\.venv\\Scripts\\python futures_levels_backtest.py --capital 500          selected strategy
     ..\\.venv\\Scripts\\python futures_levels_backtest.py --capital 500 --all    every strategy and leverage
Education only, not financial advice.
"""
import argparse, math
import numpy as np, pandas as pd
from orb_futures_backtest import load, CACHE, HERE, HOLDOUT

COST, MAINT, STEP, MIN_USD = 0.0007, 0.005, 0.001, np.array([50.0, 20.0])
STRATEGY, SELECTED_LEV, MA = "trend_long", 2, 50
COINS, LEVERAGE = ["BTCUSDT", "ETHUSDT"], [1, 2, 3, 5, 10]
PERIODS = {"1y": "2025-12-22", "2024+": HOLDOUT, "since Aug 2020": "2020-08-01"}      # 200 days of warm-up


def bars():
    """Day d: signal close (last price before 00:00 of d), then open/high/low/funding from 00:15 of d to 00:15 of d+1."""
    out = {}
    for s in COINS:
        k, fr = load(s)
        k.index, fr.index = k.index.tz_localize(None), fr.index.tz_localize(None).round("15min")
        day = (k.index - pd.Timedelta(minutes=15)).normalize()
        g = k.groupby(day)
        d = pd.DataFrame({"fill": g.o.first(), "high": g.h.max(), "low": g.l.min()})
        d["fund"] = fr.groupby((fr.index - pd.Timedelta(minutes=30)).normalize()).sum()     # payment at 00:00 of d+1 belongs to d
        d["signal"] = k.c.resample("1D").last().shift(1)
        out[s] = d.iloc[1:]
    return {f: pd.DataFrame({s: out[s][f] for s in COINS}) for f in ("signal", "fill", "high", "low", "fund")}


def stateful(enter, leave):
    """enter: +1/-1/0 each day; leave(side) -> True where a position of that side closes."""
    e, lo, sh = enter.values, leave[1].values, leave[-1].values
    pos, out = 0, np.zeros(len(e))
    for i in range(len(e)):
        if pos and (lo[i] if pos > 0 else sh[i]):
            pos = 0
        if e[i]:
            pos = e[i]
        out[i] = pos
    return out


def signals(p):
    ma, d = p.rolling(MA).mean(), p.diff()
    up, dn = (x.ewm(alpha=0.5, adjust=False).mean() for x in (d.clip(lower=0), -d.clip(upper=0)))
    rsi, m5, m200 = 100 * up / (up + dn), p.rolling(5).mean(), p.rolling(200).mean()
    hi, lo, xhi, xlo = p.rolling(20).max(), p.rolling(20).min(), p.rolling(10).max(), p.rolling(10).min()
    each = lambda en, a, b: pd.DataFrame({c: stateful(en[c], {1: a[c], -1: b[c]}) for c in p}, index=p.index)
    r = np.log(p.iloc[:, 0] / p.iloc[:, 1])
    z = (r - r.rolling(60).mean()) / r.rolling(60).std()
    pr = stateful((z < -2) * 1 - (z > 2) * 1, {1: z >= 0, -1: z <= 0})
    return {"trend_long": (p > ma) * 1.0, "trend_ls": np.sign(p - ma).fillna(0), "momentum": np.sign(p / p.shift(90) - 1).fillna(0),
            "breakout": each(((p == hi) * 1 - (p == lo) * 1), p == xlo, p == xhi),
            "meanrev": each(((rsi < 10) & (p > m200)) * 1 - ((rsi > 90) & (p < m200)) * 1, p > m5, p < m5),
            "pairs": pd.DataFrame({p.columns[0]: pr, p.columns[1]: -pr}, index=p.index), "hold": p.notna() * 1.0}


def simulate(b, sig, lev, capital, start):
    s, f, h, l, fu = (x.loc[start:].values for x in (sig, b["fill"], b["high"], b["low"], b["fund"]))
    eq, q, path, liq, fees, funding = capital, np.zeros(2), [], 0, 0.0, 0.0
    for i in range(len(f) - 1):
        want = s[i] * lev * eq / 2 / f[i]
        want = np.sign(want) * np.floor(np.abs(want) / STEP + 1e-9) * STEP
        small = np.abs(want - q) * f[i] < MIN_USD
        reduce = (want == 0) | (np.sign(want) != np.sign(q)) & (np.abs(want) * f[i] < MIN_USD)     # closing is always allowed
        new = np.where(reduce, 0, np.where(small, q, want))
        c = (np.abs(new - q) * f[i]).sum() * COST
        q = new
        eq -= c
        fees += c
        margin = np.full(2, eq / 2)
        pay = q * f[i] * fu[i]
        pnl = q * (f[i + 1] - f[i]) - pay
        worst = np.where(q > 0, l[i] - f[i], h[i] - f[i]) * q
        dead = (q != 0) & (worst <= -(margin - MAINT * np.abs(q) * f[i]))
        pnl = np.where(dead, -margin, np.maximum(pnl, -margin))
        q = np.where(dead, 0, q)
        funding += pay[~dead].sum()
        liq += dead.sum()
        eq += pnl.sum()
        path.append(eq)
    r = pd.Series(path, index=sig.loc[start:].index[:-1])
    return r, dict(liq=int(liq), fees=fees, funding=funding)


def perf(e, capital):
    r = e / e.shift(1).fillna(capital) - 1
    dd = (e / e.cummax().clip(lower=capital) - 1).min()
    return e.iloc[-1] - capital, 100 * dd, r.mean() / r.std() * math.sqrt(365) if r.std() > 0 else 0, r


def intraday(files, lev, start):
    """Half the account per coin, results of a day added together and compounded daily."""
    d = pd.concat([pd.read_csv(CACHE / f, parse_dates=["date"]).groupby("date").net.sum() for f in files], axis=1).fillna(0)
    d = d.reindex(pd.date_range(start, "2026-12-21")).fillna(0)
    return (1 + (lev * d).clip(lower=-1).sum(axis=1) / 2).cumprod()


def latest():
    """Position for the next day from the last finished UTC day in the cached data."""
    rows = {}
    for c in COINS:
        close = load(c)[0].c.resample("1D").last()
        avg = close.rolling(MA).mean().iloc[-1]
        rows[c] = {"data until": close.index[-1].date(), "price": close.iloc[-1], f"{MA}-day average": round(avg, 1),
                   "position": "LONG" if close.iloc[-1] > avg else "FLAT"}
    return pd.DataFrame(rows).T


def selected(cap):
    b = bars()
    sig = signals(b["signal"])[STRATEGY]
    print(f"{STRATEGY} at {SELECTED_LEV}x, BTC + ETH futures, ${cap:g} start, after costs and funding (1x shown for comparison)")
    rows, curves = {}, {}
    for lab, start in PERIODS.items():
        for lev in (SELECTED_LEV, 1):
            e, x = simulate(b, sig, lev, cap, start)
            p, dd, sh, r = perf(e, cap)
            rows[lab, f"{lev}x"] = {"end $": cap + p, "profit $": p, "worst drop %": dd, "lowest $": min(cap, e.min()), "Sharpe": sh,
                                    "liquidations": x["liq"], "fees $": x["fees"], "funding $": x["funding"]}
            curves[lab, lev] = e, r
    t = pd.DataFrame(rows).T
    t.round(2).to_csv(HERE / "futures_selected_results.csv")
    print(t.round(2).to_string())
    e, r = curves["since Aug 2020", SELECTED_LEV]
    print("By year %:", (100 * ((1 + r).groupby(r.index.year).prod() - 1)).round().astype(int).to_dict())
    print("\nPosition from the last finished day in the data (a rule output, not advice):\n" + latest().to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    for lev, col in ((SELECTED_LEV, "#D97757"), (1, "#7A8AA0")):
        e = curves["since Aug 2020", lev][0]
        a1.plot(e, label=f"{lev}x", color=col)
        a2.plot(100 * (e / e.cummax().clip(lower=cap) - 1), color=col, lw=1)
    a1.set_yscale("log"); a1.legend(); a1.grid(alpha=0.3); a2.grid(alpha=0.3); a2.set_ylabel("Drop from peak %")
    a1.set_title(f"{STRATEGY}: ${cap:g} in BTC + ETH futures, after costs and funding (log scale)")
    fig.tight_layout(); fig.savefig(HERE / "futures_selected_equity.png", dpi=110)


def compare_all(cap):
    b = bars()
    sig = signals(b["signal"])
    rows, curves = [], {}
    for n, s in sig.items():
        for lev in LEVERAGE:
            row = {"strategy": n, "lev": lev}
            for lab, start in PERIODS.items():
                e, x = simulate(b, s, lev, cap, start)
                p, dd, sh, r = perf(e, cap)
                row[f"profit {lab}"] = p
                if lab != "1y":
                    row.update({f"maxDD% {lab}": dd, f"Sharpe {lab}": sh, f"liq {lab}": x["liq"]})
                if lab == "2024+":
                    row.update(fees=x["fees"], funding=x["funding"])
                if lev == 1:
                    curves[n, lab] = e, r
            rows.append(row)
    files = {"ORB_UTC": "trades_{}_UTC.csv", "ORB_US": "trades_{}_US.csv", "pullback": "pullback_{}.csv", "vwap": "vwap_{}.csv", "funding_extreme": "fundext_{}.csv"}
    for n, f in files.items():
        for lev in (1, 3):
            row = {"strategy": n, "lev": lev}
            for lab, start in PERIODS.items():
                e = cap * intraday([f.format(c) for c in COINS], lev, start)
                p, dd, sh, _ = perf(e, cap)
                row[f"profit {lab}"] = p
                if lab != "1y":
                    row.update({f"maxDD% {lab}": dd, f"Sharpe {lab}": sh})
            rows.append(row)
    t = pd.DataFrame(rows).set_index(["strategy", "lev"])
    t.round(2).to_csv(HERE / "futures_levels_results.csv")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(t.round(1).to_string())

    from quant_validation import alpha, bootstrap
    print("\nEvidence at 1x since Aug 2020 (alpha against always-long futures)")
    hold = curves["hold", "since Aug 2020"][1]
    for n in sig:
        r = curves[n, "since Aug 2020"][1]
        a, be, tt = alpha(r, hold, 365) if n != "hold" else (0, 1, 0)
        lo, hi = bootstrap(r, 365)
        print(f"  {n:11s} alpha {100 * a:+6.1f}%/yr  beta {be:+.2f}  t {tt:+.2f}  Sharpe range {lo:+.2f} to {hi:+.2f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 9))
    for ax, lab in zip(axes, ("since Aug 2020", "2024+")):
        for n in sig:
            ax.plot(curves[n, lab][0], label=n, lw=1.3, color="grey" if n == "hold" else None)
        ax.axhline(cap, color="k", lw=0.7); ax.set_yscale("log"); ax.grid(alpha=0.3); ax.legend(ncol=2)
        ax.set_title(f"BTC + ETH futures at 1x, ${cap:g} start, {lab}, after costs and funding")
    fig.tight_layout(); fig.savefig(HERE / "futures_levels_equity.png", dpi=110)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--capital", type=float, default=500)
    ap.add_argument("--all", action="store_true", help="compare every strategy and leverage")
    a = ap.parse_args()
    (compare_all if a.all else selected)(a.capital)
