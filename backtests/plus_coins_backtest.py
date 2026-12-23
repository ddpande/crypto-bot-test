"""BTC + ETH plus SOL, HYPE, XRP and PEPE with the trend long-only rule at 2x. Same simulator and costs as many_coins_backtest.py.

The account is split equally between the coins that have 50 days of history at that moment, so a coin joins after its listing.
The four coins were picked in December 2026, knowing they had become big. The control replaces them with 4 random coins that
were among the 30 most traded contracts on the date the real coin joined (delisted ones included), 300 times.

Run: ..\\.venv\\Scripts\\python plus_coins_backtest.py      needs many_data.py first. Education only, not financial advice.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import many_coins_backtest as M
from orb_futures_backtest import HERE

BASE, PLUS = ["BTCUSDT", "ETHUSDT"], ["SOLUSDT", "XRPUSDT", "1000PEPEUSDT", "HYPEUSDT"]
STARTS = {"since Aug 2020": "2020-08-01", "2024+": "2024-01-01", "1y": "2025-12-22"}


def pick(m, names):
    """Only the needed columns, and the number of slots on each day."""
    x = {k: v[names] for k, v in m.items()}
    old = x["c"].notna().cumsum().shift(1).fillna(0) >= M.MA
    alive = old & x["o"].notna()
    return x, alive, alive.sum(axis=1).clip(lower=1)


def go(m, names, lev, start, **kw):
    x, alive, n = pick(m, names)
    return M.simulate(x, alive, n, lev, 500, start, **kw)


def control(job):
    m, dates, sets = job
    out = []
    for names in sets:
        x, alive, _ = pick(m, BASE + names)
        for d, c in zip(dates, names):
            alive.loc[alive.index < d, c] = False
        n = alive.sum(axis=1).clip(lower=1)
        out.append([M.simulate(x, alive, n, 2, 500, s)[0]["profit $"] for s in ("2020-08-01", "2024-01-01")])
    return out


def main():
    m, _, _ = M.load()
    sets = {"BTC+ETH": BASE, **{f"+ {p.replace('USDT', '')}": BASE + [p] for p in PLUS}, "+ all four": BASE + PLUS}
    rows, curves = [], {}
    for name, coins in sets.items():
        for lev in (2, 1):
            row = {"coins": name, "lev": lev}
            for lab, start in STARTS.items():
                x, e = go(m, coins, lev, start)
                row.update({f"{k} {lab}": x[k] for k in ("profit $", "worst drop %", "Sharpe", "liquidations")})
                curves[name, lev, lab] = e
            rows.append(row)
    t = pd.DataFrame(rows).set_index(["coins", "lev"])
    t.round(2).to_csv(HERE / "plus_coins_results.csv")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(t.sort_index(level="lev", ascending=False, sort_remaining=False).round(2).T.to_string())
    year = lambda e: 100 * e.groupby(e.index.year).last().pipe(lambda v: v / v.shift(1).fillna(500) - 1)
    print("\nreturn % by year at 2x:\n" + pd.DataFrame({n: year(curves[n, 2, "since Aug 2020"]) for n in sets}).round(0).T.to_string())
    print("\neach added coin alone, 2x, own full account from its first signal day:")
    for p in PLUS:
        start = str(m["c"][p].dropna().index[M.MA].date())
        a, b = go(m, [p], 2, max(start, "2020-08-01"))[0], go(m, BASE, 2, max(start, "2020-08-01"))[0]
        print(f"  {p:13s} from {max(start, '2020-08-01')}: {a['profit $']:+8.0f}  drop {a['worst drop %']:.0f}%  Sharpe {a['Sharpe']:.2f}   | BTC+ETH same period {b['profit $']:+8.0f}  Sharpe {b['Sharpe']:.2f}")

    print("\nrobustness, + all four at 2x: profit $ since Aug 2020 / 2024+ (BTC+ETH in brackets)")
    f = lambda names, **kw: [go(m, names, 2, s, **kw)[0]["profit $"] for s in ("2020-08-01", "2024-01-01")]
    for ma in (20, 30, 50, 75, 100, 150):
        M.MA = ma
        a, b = f(BASE + PLUS), f(BASE)
        print(f"  average {ma:3d} days: {a[0]:+7.0f} / {a[1]:+6.0f}   ({b[0]:+7.0f} / {b[1]:+6.0f})")
    M.MA = 50
    for c in (0.0007, 0.003):
        a = f(BASE + PLUS, other_cost=c)
        print(f"  cost {100 * c:.2f}% a side for the added coins: {a[0]:+7.0f} / {a[1]:+6.0f}")
    d = dict(m)
    d["o"], d["l"], d["fund"] = m["o"].shift(-1), m["l"].shift(-1), m["fund"].shift(-1)      # same signal, filled a day later
    d = {k: v.iloc[:-1] for k, v in d.items()}
    a, b = [[go(d, n, 2, s)[0]["profit $"] for s in ("2020-08-01", "2024-01-01")] for n in (BASE + PLUS, BASE)]
    print(f"  filled one day later: {a[0]:+7.0f} / {a[1]:+6.0f}   ({b[0]:+7.0f} / {b[1]:+6.0f})")

    print("\nwhere the extra profit comes from, 2x")
    for lab, names, start in (("all four without SOL", BASE + PLUS[1:], "2020-08-01"), ("all four, start 2022", BASE + PLUS, "2022-01-01"), ("BTC+ETH, start 2022", BASE, "2022-01-01")):
        x, _ = go(m, names, 2, start)
        print(f"  {lab:22s} profit {x['profit $']:+8.0f}  drop {x['worst drop %']:.0f}%  Sharpe {x['Sharpe']:.2f}")
    from quant_validation import alpha, bootstrap
    for lab in ("since Aug 2020", "2024+"):
        ra, rb = [(lambda e: e / e.shift(1).fillna(500) - 1)(curves[n, 1, lab]) for n in ("+ all four", "BTC+ETH")]
        a, beta, tt = alpha(ra, rb, 365)
        lo, hi = bootstrap(ra - rb, 365)
        print(f"  against BTC+ETH at 1x, {lab}: extra {100 * a:+.1f}%/yr, t {tt:.2f}; Sharpe of the difference {lo:+.2f} to {hi:+.2f}")

    rng, vol = np.random.default_rng(0), m["usd"].rolling(30, min_periods=30).mean()
    old = m["c"].notna().cumsum()
    pools = []
    for p in PLUS:
        d = max(m["c"][p].dropna().index[M.MA], pd.Timestamp("2020-08-01"))
        v = vol.loc[d].where(old.loc[d] >= M.MA).drop(BASE).nlargest(30)
        pools.append((d, list(v.index)))
    sets = []
    for _ in range(300):
        names = []
        for _, pool in pools:
            names.append(str(rng.choice([c for c in pool if c not in names])))
        sets.append(names)
    used = BASE + sorted({c for x in sets for c in x})
    slim, dates = {k: v[used] for k, v in m.items()}, [d for d, _ in pools]
    with ProcessPoolExecutor(6) as ex:
        res = [r for part in ex.map(control, [(slim, dates, sets[k::6]) for k in range(6)]) for r in part]
    res = np.array(res)
    for j, lab in enumerate(("since Aug 2020", "2024+")):
        s = "2020-08-01" if j == 0 else "2024-01-01"
        a, b = go(m, BASE + PLUS, 2, s)[0]["profit $"], go(m, BASE, 2, s)[0]["profit $"]
        print(f"\n4 random busy coins instead, {lab}: median {np.median(res[:, j]):+.0f}, 5% to 95% {np.percentile(res[:, j], 5):+.0f} to {np.percentile(res[:, j], 95):+.0f}, "
              f"beat BTC+ETH {(res[:, j] > b).mean():.0%} of the time; the four chosen coins beat {(res[:, j] < a).mean():.0%} of the random sets")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 9))
    for ax, lab in zip(axes, ("since Aug 2020", "2024+")):
        for n, col in (("BTC+ETH", "#7A8AA0"), ("+ all four", "#D97757")):
            ax.plot(curves[n, 2, lab], label=n, color=col)
        ax.axhline(500, color="k", lw=0.7); ax.set_yscale("log"); ax.legend(); ax.grid(alpha=0.3)
        ax.set_title(f"Trend long-only 2x, $500 start, {lab}, after costs and funding")
    fig.tight_layout(); fig.savefig(HERE / "plus_coins_equity.png", dpi=110)


if __name__ == "__main__":
    main()
