"""Does it help to also short below the 50-day average? Same simulator, costs and coins as many_coins_backtest.py.

  long    long above the average, flat below (the original rule)
  both    long above, short below: always in the market
  short   flat above, short below: shows what the short side alone adds
Funding is paid by longs and received by shorts when positive. A short is liquidated when the price rises about 48% at 2x.
"top 10" is chosen each month by volume at that time. The bot's `many` rule (a coin keeps its slot until its signal ends) has no
long/short version: every coin always has a signal then, so the first ten coins would never leave.

Run: ..\\.venv\\Scripts\\python long_short_backtest.py      needs many_data.py first. Education only, not financial advice.
"""
import pandas as pd
import many_coins_backtest as M
from plus_coins_backtest import BASE, PLUS, pick
from orb_futures_backtest import HERE

PERIODS = {"since Aug 2020": "2020-08-01", "2024+": "2024-01-01", "1y": "2025-12-22"}


def main():
    m, _, _ = M.load()
    ten = M.top(m, 10)

    def go(name, side, lev, start, data=m):
        if name in ("major", "plus"):
            x, alive, n = pick(data, BASE if name == "major" else BASE + PLUS)
            return M.simulate(x, alive, n, lev, 500, start, side=side)
        return M.simulate(m, ten, 10, lev, 500, start, side=side)

    rows, curves = [], {}
    for name in ("major", "plus", "top 10"):
        for side in ("long", "both", "short"):
            for lev in (2, 1):
                row = {"coins": name, "side": side, "lev": lev}
                for lab, start in PERIODS.items():
                    x, curves[name, side, lev, lab] = go(name, side, lev, start)
                    row.update({f"{k} {lab}": x[k] for k in ("profit $", "worst drop %", "Sharpe", "liquidations")})
                rows.append(row)
    t = pd.DataFrame(rows).set_index(["lev", "coins", "side"]).sort_index(level="lev", ascending=False, sort_remaining=False)
    t.round(2).to_csv(HERE / "long_short_results.csv")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(t.round(2).to_string())
    year = lambda e: 100 * e.groupby(e.index.year).last().pipe(lambda v: v / v.shift(1).fillna(500) - 1)
    print("\nreturn % by year at 2x:\n" + pd.DataFrame({(n, s): year(curves[n, s, 2, "since Aug 2020"]) for n in ("major", "plus") for s in ("long", "both", "short")}).round(0).T.to_string())

    print("\nrobustness at 2x, profit $ since Aug 2020 / 2024+")
    late = {k: (v.shift(-1) if k in ("o", "h", "l", "fund") else v).iloc[:-1] for k, v in m.items()}       # same signal, filled a day later
    for ma, data, lab in [(x, m, f"average {x} days") for x in (20, 30, 50, 75, 100, 150)] + [(50, late, "filled one day later")]:
        M.MA = ma
        print(f"  {lab:22s}" + "   ".join(f"{n} {s}: " + " / ".join(f"{go(n, s, 2, st, data)[0]['profit $']:+7.0f}" for st in ("2020-08-01", "2024-01-01"))
                                          for n in ("major", "plus") for s in ("long", "both")))
    M.MA = 50

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 9))
    for ax, name in zip(axes, ("major", "plus")):
        for side, lab, col in (("long", "long only", "#7A8AA0"), ("both", "long and short", "#D97757")):
            ax.plot(curves[name, side, 2, "since Aug 2020"].clip(lower=1), label=lab, color=col)
        ax.axhline(500, color="k", lw=0.7); ax.set_yscale("log"); ax.legend(); ax.grid(alpha=0.3)
        ax.set_title(f"{'BTC + ETH' if name == 'major' else 'Six coins'}, 2x, $500 start, after costs and funding")
    fig.tight_layout(); fig.savefig(HERE / "long_short_equity.png", dpi=110)


if __name__ == "__main__":
    main()
