"""Is the futures trend result real? Neighbouring averages, later fills, each coin, each year, higher costs, random dates.
Run: ..\\.venv\\Scripts\\python futures_trend_robustness.py      Education only, not financial advice."""
import numpy as np, pandas as pd
import futures_levels_backtest as F
from quant_validation import timing_p, deflated, alpha, TRIALS

START = "2020-08-01"
b = F.bars(); p = b["signal"]
MAS = (20, 30, 50, 75, 100, 150, 200)
make = {"trend_long": lambda m: (p > p.rolling(m).mean()) * 1.0, "trend_ls": lambda m: np.sign(p - p.rolling(m).mean()).fillna(0)}
ret = (b["fill"].shift(-1) / b["fill"] - 1 - b["fund"]).loc[START:].iloc[:-1] / 2


def go(s, start=START):
    e, _ = F.simulate(b, s, 1, 500, start)
    pr, dd, sh, r = F.perf(e, 500)
    return round(pr), round(dd), round(sh, 2), r


hold = go(p.notna() * 1.0)[3]
n_trials = TRIALS + 7 * 5 + 2 * len(MAS)
for n, f in make.items():
    print(f"\n{n}: (profit $, max drawdown %, Sharpe) at 1x from $500")
    for m in MAS:
        print(f"  MA {m:3d}  since Aug 2020 {go(f(m))[:3]}   2024+ {go(f(m), '2024-01-01')[:3]}")
    s = f(50)
    for d in (1, 2, 3):
        print(f"  MA 50, filled {d} day(s) later: {go(s.shift(d).fillna(0))[:3]}   2024+ {go(s.shift(d).fillna(0), '2024-01-01')[:3]}")
    for c in F.COINS:
        one = s.copy(); one[[x for x in F.COINS if x != c]] = 0
        print(f"  only {c} (half the account): {go(one)[:3]}   2024+ {go(one, '2024-01-01')[:3]}")
    r = go(s)[3]
    print("  by year %:", (100 * ((1 + r).groupby(r.index.year).prod() - 1)).round().astype(int).to_dict())
    F.COST = 0.0014; print("  double costs:", go(s)[:3], "  2024+", go(s, "2024-01-01")[:3]); F.COST = 0.0007
    a, be, t = alpha(r, hold, 365)
    print(f"  timing p {timing_p(s.loc[START:].iloc[:-1], ret):.3f} | deflated Sharpe of alpha ({n_trials} variants) {deflated(r - be * hold, n_trials):.2f}"
          f" | alpha t full {t:.2f}, 2024+ {alpha(r['2024':], hold['2024':], 365)[2]:.2f}"
          f" | without the 10 best days: {500 * ((1 + r.drop(r.nlargest(10).index)).prod() - 1):.0f}")
