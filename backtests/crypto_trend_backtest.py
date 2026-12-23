"""Crypto trend following: one honest backtest.

Rule (course defaults, NOT tuned): hold a coin only while its price is above its
50-day average; size each coin to 40% yearly volatility, never more than its slot.
Trades at the next day's close, 0.20% cost per unit traded, 365-day years.
Prints full period and the 2024+ hold-out, saves an equity chart.

Run:  python crypto_trend_backtest.py
Education only, not financial advice.
"""
import math, pathlib, sys
import numpy as np, pandas as pd

COURSE_CODE = pathlib.Path(__file__).resolve().parents[1] / "awesome-claude-trading" / "code"
sys.path.insert(0, str(COURSE_CODE))
from qtlib import load_prices, backtest  # noqa: E402

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--tickers", nargs="+",
                default=["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "DOGE-USD", "ADA-USD", "LTC-USD", "LUNC-USD"])
ap.add_argument("--ma", type=int, default=50)
ap.add_argument("--target-vol", type=float, default=0.40)
ap.add_argument("--cost-bps", type=float, default=20.0)
ap.add_argument("--days", type=int, default=365, help="365 for crypto, 252 for markets that close on weekends")
ap.add_argument("--start", default="2017-01-01")
ap.add_argument("--holdout", default="2024-01-01")
ap.add_argument("--name", default="crypto_trend", help="label for the chart file")
args = ap.parse_args()
COINS = args.tickers
MA, TARGET_VOL, COST_BPS, DAYS = args.ma, args.target_vol, args.cost_bps, args.days
START, HOLDOUT = args.start, args.holdout
OUT = pathlib.Path(__file__).resolve().parent


def stats(r):
    r = r.dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / DAYS
    sh = r.mean() / r.std() * math.sqrt(DAYS) if r.std() > 0 else 0.0
    return {"years": round(yrs, 1),
            "return/yr %": round(100 * (eq.iloc[-1] ** (1 / yrs) - 1), 1),
            "volatility %": round(100 * r.std() * math.sqrt(DAYS), 1),
            "Sharpe": round(sh, 2),
            "t-stat": round(sh * math.sqrt(yrs), 2),
            "worst drop %": round(100 * (eq / eq.cummax() - 1).min(), 1),
            "$10k becomes": f"${10_000 * eq.iloc[-1]:,.0f}"}


px = load_prices(COINS, str(pd.Timestamp(START) - pd.Timedelta(days=400))[:10])
rets = px.pct_change(fill_method=None)
on = (px > px.rolling(MA).mean()).astype(float)
vol = rets.ewm(span=30).std() * np.sqrt(DAYS)
w = (on * TARGET_VOL / vol).clip(upper=1.0) / px.shape[1]
res = backtest(px, w.fillna(0), COST_BPS).loc[START:]
bh = rets.mean(axis=1).loc[res.index]

rows = {
    "Strategy, after fees (full)": stats(res["net"]),
    "Strategy, before fees (full)": stats(res["gross"]),
    "Buy & hold all (full)": stats(bh),
    f"Strategy, after fees ({HOLDOUT[:4]}+ hold-out)": stats(res["net"].loc[HOLDOUT:]),
    f"Buy & hold all ({HOLDOUT[:4]}+ hold-out)": stats(bh.loc[HOLDOUT:]),
}
pd.set_option("display.width", 200)
print(f"Crypto trend: price > {MA}-day average, {TARGET_VOL:.0%} vol target, "
      f"{COST_BPS / 100:.2f}% cost, {res.index[0]:%Y-%m-%d} to {res.index[-1]:%Y-%m-%d}")
print(pd.DataFrame(rows).T.to_string())
print(f"Average share of money invested: {w.sum(axis=1).loc[START:].mean():.0%} "
      f"(rest in cash) | trades per year (turnover): {res['turnover'].sum() / (len(res) / DAYS):.1f}x")

# yearly returns
yr = pd.DataFrame({"strategy %": res["net"], "buy & hold %": bh}).groupby(res.index.year).apply(
    lambda d: ((1 + d).prod() - 1) * 100).round(1)
print("\nYear by year:\n" + yr.to_string())

# chart
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
for s, lab, c in [(res["net"], "Trend strategy (after fees)", "#D97757"), (bh, "Buy & hold all (equal weight)", "#7A8AA0")]:
    eq = 10_000 * (1 + s).cumprod()
    a1.plot(eq.index, eq, label=lab, color=c, lw=1.6)
    a2.plot(eq.index, 100 * (eq / eq.cummax() - 1), color=c, lw=1.2)
a1.set_yscale("log"); a1.set_ylabel("$10,000 grows to (log scale)")
a1.axvline(pd.Timestamp(HOLDOUT), color="k", ls="--", lw=0.8)
a1.text(pd.Timestamp(HOLDOUT), a1.get_ylim()[1] * 0.6, "  hold-out", fontsize=9)
a1.legend(loc="upper left"); a1.grid(alpha=0.3)
a1.set_title(f"{args.name}: price > {MA}-day average, {len(COINS)} markets, education only")
a2.set_ylabel("Drop from peak %"); a2.grid(alpha=0.3)
fig.tight_layout()
png = OUT / f"{args.name}_equity.png"
fig.savefig(png, dpi=130)
print(f"\nChart saved: {png}")
