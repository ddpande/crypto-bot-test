"""Validation of every strategy in strategy_levels_backtest.py plus the older crypto trend rule.

Pass marks, fixed before looking at any result:
  1 alpha     return left after removing market exposure has a Newey-West t-stat above 2
  2 luck      deflated Sharpe probability above 95% (corrects for the number of variants tried)
  3 timing    beats 95% of versions with the same positions shifted to random dates (p < 0.05)
  4 hold-out  alpha since 2024 is positive
Also shown: 95% block-bootstrap range of the Sharpe, walk-forward Sharpe (parameters re-chosen every year from past
data only) and PBO, the probability that the best-looking parameters are below average on unseen data.

Benchmarks: the same assets held without the rule for trend, momentum and crypto; crypto buy & hold for carry; SPY for the rest.
The hold-out was already seen in the first backtest, so mark 4 is weaker evidence than a fresh one.

Run: ..\\.venv\\Scripts\\python quant_validation.py      Education only, not financial advice.
"""
import itertools, math
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.stats import norm, skew, kurtosis
import strategy_levels_backtest as S
from levels_data import load_daily, load_carry, END
from orb_futures_backtest import CACHE, HERE, HOLDOUT

COINS = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "DOGE-USD", "ADA-USD", "LTC-USD", "LUNC-USD"]
OTHER_TRIALS = 20                    # earlier tests in this folder (ORB, pullback, VWAP, funding, crypto trend) and sensitivity runs


def product(**kw):
    return [dict(zip(kw, v)) for v in itertools.product(*kw.values())]


GRID = {"trend": product(ma=[200, 50, 100, 150, 250]), "meanrev": product(entry=[10, 5, 15, 20], exit_ma=[5, 10]),
        "momentum": product(look=[252, 126, 189], n=[3, 2, 4]), "seasonality": product(days=[3, 2, 4, 5]),
        "pairs": product(entry=[2, 1.5, 2.5], win=[60, 40, 90]), "factors": [{}], "carry": [{}], "ml": [{}],
        "statarb": product(entry=[1.25, 1.0, 1.5, 2.0]), "volpremium": product(ratio=[1.0, 0.9, 0.95, 1.05]),
        "crypto_trend": product(ma=[50, 20, 100, 150, 200])}          # first entry = the original rule
TRIALS = sum(map(len, GRID.values())) + OTHER_TRIALS


# ---------------------------------------------------------------- statistics
def sharpe(r, days):
    return r.mean() / r.std() * math.sqrt(days) if r.std() > 0 else 0.0


def alpha(r, b, days, lags=10):
    """Yearly alpha, beta and Newey-West t-stat of the alpha."""
    X = np.column_stack([np.ones(len(r)), b.values])
    inv = np.linalg.inv(X.T @ X)
    coef = inv @ X.T @ r.values
    u = X * (r.values - X @ coef)[:, None]
    M = u.T @ u
    for k in range(1, lags + 1):
        g = u[k:].T @ u[:-k]
        M += (1 - k / (lags + 1)) * (g + g.T)
    return coef[0] * days, coef[1], coef[0] / math.sqrt((inv @ M @ inv)[0, 0])


def deflated(r, trials):
    """Probability that the true Sharpe is above what the best of `trials` worthless variants would show."""
    n, sr = len(r), r.mean() / r.std()
    g = 0.5772156649
    best = math.sqrt(1 / n) * ((1 - g) * norm.ppf(1 - 1 / trials) + g * norm.ppf(1 - 1 / (trials * math.e)))
    return norm.cdf((sr - best) * math.sqrt(n - 1) / math.sqrt(1 - skew(r) * sr + kurtosis(r, fisher=False) / 4 * sr**2 - sr**2 / 4))


def bootstrap(r, days, reps=2000, block=21, seed=0):
    rng, x, n = np.random.default_rng(seed), r.values, len(r)
    start = rng.integers(0, n, (reps, n // block + 1))
    m = x[(start[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n] % n]
    return np.percentile(m.mean(axis=1) / m.std(axis=1) * math.sqrt(days), [2.5, 97.5])


def timing_p(held, ret, reps=1000, seed=0):
    """Share of randomly time-shifted position histories whose gross Sharpe is at least the real one."""
    h, x, n = held.values, ret.values, len(held)
    f = lambda k: (lambda g: g.mean() / g.std())((np.roll(h, k, axis=0) * x).sum(axis=1))
    real = f(0)
    shifts = np.random.default_rng(seed).integers(63, n - 63, reps)
    return (1 + sum(f(k) >= real - 1e-12 for k in shifts)) / (reps + 1)


def walk_forward(R, days, min_years=3):
    """Every January pick the variant with the best Sharpe so far, use it for that year."""
    first, out = R.index[0] + pd.DateOffset(years=min_years), []
    for y in range(first.year + 1, R.index[-1].year + 1):
        past = R.loc[:f"{y - 1}-12-31"]
        out.append(R.loc[str(y), (past.mean() / past.std()).idxmax()])
    return sharpe(pd.concat(out), days)


def pbo(R, blocks=10):
    parts = np.array_split(R.values, blocks)
    s, q, n = (np.array(v) for v in ([p.sum(0) for p in parts], [(p**2).sum(0) for p in parts], [len(p) for p in parts]))
    def sr(i):
        i = list(i); m = s[i].sum(0) / n[i].sum()
        return m / np.sqrt(q[i].sum(0) / n[i].sum() - m**2)
    bad = [(lambda o, j: (o < o[j]).sum() + 0.5 * ((o == o[j]).sum() - 1) < (len(o) - 1) / 2)(sr(set(range(blocks)) - set(c)), int(np.argmax(sr(c))))
           for c in itertools.combinations(range(blocks), blocks // 2)]
    return float(np.mean(bad))


# ---------------------------------------------------------------- strategies
def crypto_prices():
    f = CACHE / f"levels_crypto_{END}.csv"
    if not f.exists():
        import yfinance as yf
        yf.download(COINS, start="2015-11-01", end=END, auto_adjust=True, progress=False)["Close"].dropna(how="all").to_csv(f)
    return pd.read_csv(f, index_col=0, parse_dates=True)[COINS]


def crypto_trend(px, ma=50):
    """Same rule as crypto_trend_backtest.py."""
    vol = px.pct_change(fill_method=None).ewm(span=30).std() * math.sqrt(365)
    return ((px > px.rolling(ma).mean()) * 0.40 / vol).clip(upper=1).fillna(0) / px.shape[1]


def evaluate(name):
    px, rf, vix, v3 = load_daily()
    days = 365 if name in ("carry", "crypto_trend") else 252
    extra = {}
    if name == "carry":
        res = [S.carry(rf)]
        legs = [load_carry(s) for s in ("BTCUSDT", "ETHUSDT")]
        held = pd.concat([(d.fund.rolling(7).mean() > 0).astype(float).shift(S.LAG).fillna(0) for d in legs], axis=1)
        ret = pd.concat([d.spot.pct_change() - d.perp.pct_change() + d.fund for d in legs], axis=1).fillna(0)
        bench = pd.concat([d.spot.pct_change() for d in legs], axis=1).mean(axis=1)
    else:
        if name == "crypto_trend":
            px = crypto_prices()
            rf = rf.reindex(px.index).ffill().fillna(0) * 252 / 365
            make, cost = crypto_trend, 0.0020
        else:
            make, cost = (lambda p, **k: S.volpremium(p, vix, v3, **k)) if name == "volpremium" else getattr(S, name), S.COST
        W = [make(px, **g) for g in GRID[name]]
        run = lambda w, **k: S.engine(px[w.columns], w, rf, cost=cost, **k).loc["2017" if name == "crypto_trend" else None:]
        res = [run(w) for w in W]
        ex = px.pct_change(fill_method=None).sub(rf, axis=0)
        bench = ex[{"trend": S.ASSETS, "momentum": S.SECTORS, "crypto_trend": COINS}.get(name, ["SPY"])].mean(axis=1)
        cols = W[0].columns
        t0 = max(res[0].index[0], ex[cols].dropna().index[0])
        held, ret = W[0].shift(S.LAG).fillna(0).loc[t0:], ex[cols].loc[t0:].fillna(0)
        if name == "crypto_trend":
            old = run(W[0], lag=1).net
            f = lambda r: (round(sharpe(r, days), 2), round(S.stats(r, days)["excess%/yr"], 1), round(sharpe(r.loc[HOLDOUT:], days), 2))
            extra = {"old fill at signal close (Sharpe, excess%, Sharpe 2024+)": f(old), "one-day delay": f(res[0].net),
                     "buy & hold": f(bench.loc["2017":].fillna(0))}
    r = res[0].net
    b = bench.reindex(r.index).fillna(0)
    a, beta, t = alpha(r, b, days)
    ho = slice(HOLDOUT, None)
    a2, _, t2 = alpha(r[ho], b[ho], days)
    lo, hi = bootstrap(r, days)
    R = pd.DataFrame({i: x.net for i, x in enumerate(res)}).dropna()
    many = R.shape[1] > 1
    d = deflated(r - beta * b, TRIALS)
    p = np.nan if name == "factors" else timing_p(held, ret)            # factors has no timing to test
    marks = [t > 2, d > 0.95, p < 0.05, a2 > 0]
    row = {"Sharpe": sharpe(r, days), "CI low": lo, "CI high": hi, "bench Sharpe": sharpe(b, days), "alpha%/yr": 100 * a, "beta": beta, "alpha t": t,
           "deflated": d, "timing p": p, "alpha% 2024+": 100 * a2, "alpha t 2024+": t2,
           "walk-fwd Sharpe": walk_forward(R, days) if many else np.nan, "PBO": pbo(R) if many else np.nan,
           "marks": "".join("Y" if m else "n" for m in marks), "PASS": all(marks)}
    return name, row, r, extra


def main():
    crypto_prices()                                                      # download once, before the workers start
    order = sorted(GRID, key=lambda n: n not in ("statarb", "ml"))       # slowest first
    with ProcessPoolExecutor(5) as ex:
        out = {n: (row, r, e) for n, row, r, e in ex.map(evaluate, order)}
    t = pd.DataFrame({n: out[n][0] for n in GRID}).T
    t.to_csv(HERE / "quant_validation_results.csv")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(f"{TRIALS} variants counted. marks = alpha, luck, timing, hold-out")
    print(t.map(lambda v: round(v, 3) if isinstance(v, float) else v).to_string())
    print("crypto trend:", out["crypto_trend"][2])
    # all ETF strategies together, no picking: weight by inverse trailing volatility, known two days earlier
    R = pd.DataFrame({n: out[n][1] for n in S.LEVEL if n != "carry"}).dropna()
    iv = 1 / R.rolling(126).std().shift(2)
    c = (R * iv.div(iv.sum(axis=1), axis=0)).sum(axis=1).loc[iv.dropna().index[0]:]
    print("all 9 ETF strategies combined:", {k: round(float(v), 2) for k, v in S.stats(c, 252).items()}, "2024+ Sharpe", round(sharpe(c.loc[HOLDOUT:], 252), 2))


if __name__ == "__main__":
    main()
