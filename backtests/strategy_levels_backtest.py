"""Beginner, intermediate and advanced quant strategies, one engine, daily bars.

Rules, fixed before looking at any result (no tuning):
 BEGINNER
  trend        SPY EFA IEF GLD DBC, 20% each, held only while above its 200-day average (checked monthly)
  meanrev      SPY: buy when RSI(2) < 10 and price above its 200-day average, sell when price > 5-day average
  momentum     9 sector ETFs: hold the 3 with the best 12-month return, skipping the last month (monthly)
  seasonality  SPY held for the last trading day of the month and the first 3 of the next
 INTERMEDIATE
  pairs        6 well-known pairs, 1-year hedge ratio, spread z-score (60d): enter at 2, exit at 0
  factors      MTUM QUAL VLUE USMV SIZE, equal weight, monthly
  carry        BTC, ETH: long spot + short perpetual, half the money in each leg, while 7-day funding > 0
 ADVANCED
  ml           26 ETFs: gradient boosting ranks next-month returns, retrained yearly on past data only,
               long top 5 / short bottom 5 (monthly)
  statarb      26 ETFs: residuals after 3 principal components, trade s-score 1.25, exit 0.5, hedged with SPY
  volpremium   30% in SVXY (short VIX futures) while VIX < VIX3M, else cash

Signal at close t, filled at close t+1, first return earned t+1 -> t+2.
Costs per unit traded: 0.10% ETFs/stocks; 0.12% spot and 0.07% perpetual for carry. Shorts pay 0.5% a year.
Everything is measured in excess of T-bills (cash earns T-bills, borrowing pays them). Hold-out: 2024 onward.
Not covered: post-earnings drift (needs point-in-time earnings estimates) and real option selling (needs option prices).

Run: ..\\.venv\\Scripts\\python strategy_levels_backtest.py      Education only, not financial advice.
"""
import math
import numpy as np, pandas as pd
from levels_data import load_daily, load_carry, UNIVERSE, ASSETS, FACTORS, PAIRS
from orb_futures_backtest import HERE, HOLDOUT

COST, BORROW, LAG = 0.0010, 0.005, 2
SECTORS = UNIVERSE[:9]


def engine(px, w, rf, cost=COST, lag=LAG):
    """Daily excess returns, net and gross, plus turnover, from target weights decided at each close."""
    r = px.pct_change(fill_method=None).fillna(0)
    held = w.reindex(px.index).fillna(0).shift(lag).fillna(0)
    gross = (held * r.sub(rf, axis=0)).sum(axis=1)
    turn = held.diff().abs().sum(axis=1)
    borrow = held.clip(upper=0).abs().sum(axis=1) * BORROW / 252
    out = pd.DataFrame({"net": gross - turn * cost - borrow, "gross": gross, "turn": turn, "exposure": held.abs().sum(axis=1)})
    return out.loc[(held.abs().sum(axis=1) > 0).idxmax():]


def monthly(w):
    """Keep the weights of the first trading day of each month (known at that close)."""
    first = ~pd.Series(w.index.to_period("M"), index=w.index).duplicated()
    return w.where(first, axis=0).ffill().fillna(0)


def top_n(score, n, bottom=False):
    r = score.rank(axis=1, ascending=False, method="first")
    ok = score.notna().sum(axis=1) >= 2 * n
    w = (r <= n).astype(float) / n
    if bottom:
        w -= (score.rank(axis=1, method="first") <= n).astype(float) / n
    return w.mul(ok, axis=0)


# ---------------------------------------------------------------- beginner
def trend(px, ma=200):
    p = px[ASSETS]
    return monthly((p > p.rolling(ma).mean()).astype(float) / len(ASSETS))


def meanrev(px, entry=10, exit_ma=5):
    p = px["SPY"]
    d = p.diff()
    up, dn = (x.ewm(alpha=0.5, adjust=False).mean() for x in (d.clip(lower=0), -d.clip(upper=0)))
    rsi = 100 * up / (up + dn)
    s = pd.Series(np.nan, index=p.index)
    s[p > p.rolling(exit_ma).mean()] = 0
    s[(rsi < entry) & (p > p.rolling(200).mean())] = 1
    return s.ffill().fillna(0).to_frame("SPY")


def momentum(px, look=252, n=3):
    p = px[SECTORS]
    return monthly(top_n(p.shift(21) / p.shift(look) - 1, n))


def seasonality(px, days=3):
    """Only uses the calendar, which is known in advance, so looking LAG days ahead is legitimate."""
    m = pd.Series(px.index.to_period("M"), index=px.index)
    day = m.groupby(m).cumcount()
    last = m != m.shift(-1)
    last.iloc[-1] = False
    return ((day < days) | last).astype(float).shift(-LAG).fillna(0).to_frame("SPY")


# ---------------------------------------------------------------- intermediate
def pairs(px, entry=2, win=60):
    w = pd.DataFrame(0.0, index=px.index, columns=sorted({t for p in PAIRS for t in p}))
    for a, b in PAIRS:
        la, lb = np.log(px[a]), np.log(px[b])
        beta = (la.rolling(252).cov(lb) / lb.rolling(252).var()).clip(0.2, 5)
        spread = la - beta * lb
        # spread history rebuilt with today's hedge ratio, so a moving beta does not create fake signals
        m = la.rolling(win).mean() - beta * lb.rolling(win).mean()
        v = la.rolling(win).var() + beta**2 * lb.rolling(win).var() - 2 * beta * la.rolling(win).cov(lb)
        z = ((spread - m) / np.sqrt(v.clip(lower=1e-10))).values
        bt, pos, hold = beta.values, 0, 0.0
        wa, wb = np.zeros(len(z)), np.zeros(len(z))
        for i in range(len(z)):
            if not np.isfinite(z[i]):
                continue
            if pos and pos * z[i] >= 0:
                pos = 0
            if not pos and abs(z[i]) > entry:
                pos, hold = -int(np.sign(z[i])), bt[i]                 # hedge ratio frozen at entry
            if pos:
                wa[i], wb[i] = pos * 2 / (1 + hold), -pos * 2 * hold / (1 + hold)
        w[a] += wa / len(PAIRS)
        w[b] += wb / len(PAIRS)
    return w


def factors(px):
    p = px[FACTORS]
    ok = p.notna().all(axis=1)
    return monthly(pd.DataFrame(1 / len(FACTORS), index=p.index, columns=FACTORS).mul(ok, axis=0))


def carry(rf, mult=1.0, lag=LAG):
    legs = []
    for sym in ("BTCUSDT", "ETHUSDT"):
        d = load_carry(sym)
        on = (d.fund.rolling(7).mean() > 0).astype(float).shift(lag).fillna(0)
        g = 0.5 * on * (d.spot.pct_change() - d.perp.pct_change() + d.fund).fillna(0)
        t = on.diff().abs().fillna(0)
        legs.append(pd.DataFrame({"net": g - 0.5 * t * (0.0012 + 0.0007) * mult, "gross": g, "turn": t, "exposure": on}))
    out = sum(legs) / 2
    cash = rf.reindex(out.index).ffill().fillna(0) * 252 / 365      # the money is tied up, so it must beat T-bills
    out["net"] -= cash
    out["gross"] -= cash
    return out.loc[(out.exposure > 0).idxmax():]


# ---------------------------------------------------------------- advanced
def ml(px, horizon=21):
    from sklearn.ensemble import HistGradientBoostingRegressor
    p = px[UNIVERSE]
    r = p.pct_change(fill_method=None)
    vol = r.rolling(63).std()
    feats = {f"mom{n}": (p / p.shift(n) - 1) / (vol * math.sqrt(n)) for n in (5, 21, 63, 126, 252)}
    feats.update(vol=vol, volchg=r.rolling(21).std() / vol, ma200=(p / p.rolling(200).mean() - 1) / vol,
                 high=(p / p.rolling(252).max() - 1) / vol)
    X = np.stack([f.rank(axis=1, pct=True).values for f in feats.values()], axis=-1)   # [day, etf, feature]
    fwd = p.shift(-horizon - 1) / p.shift(-1) - 1                      # label starts at the fill, one day after the signal
    y = (fwd.rank(axis=1, pct=True) - 0.5).values
    good = np.isfinite(X).all(axis=-1)
    score = np.full(p.shape, np.nan)
    years = p.index.year.values
    for yr in range(years[0] + 5, years[-1] + 1):
        start = int(np.argmax(years == yr))
        tr = slice(0, start - horizon - 1, 5)                          # purge: every label ends before the year begins
        m = good[tr] & np.isfinite(y[tr])
        model = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.05, max_depth=3, min_samples_leaf=200,
                                              early_stopping=False, random_state=0).fit(X[tr][m], y[tr][m])
        te = (years == yr)[:, None] & good
        score[te] = model.predict(X[te])
    return monthly(top_n(pd.DataFrame(score, index=p.index, columns=UNIVERSE), 5, bottom=True))


def statarb(px, k=3, look=252, win=60, entry=1.25):
    p = px[UNIVERSE]
    R = p.pct_change(fill_method=None).values
    spy = px["SPY"].pct_change(fill_method=None).values
    n, m = R.shape
    W, H, state = np.zeros((n, m)), np.zeros(n), np.zeros(m)
    for i in range(look, n):
        h = R[i - look + 1:i + 1]
        if not np.isfinite(h).all():
            continue
        sd = h.std(axis=0)
        vec = np.linalg.eigh(np.corrcoef(h.T))[1][:, -k:]
        F = np.column_stack([np.ones(win), h[-win:] @ (vec / sd[:, None])])
        coef = np.linalg.lstsq(F, h[-win:], rcond=None)[0]
        res = h[-win:] - F[:, 1:] @ coef[1:]                           # drift stays in: with it removed the sum always ends at 0
        cum = np.cumsum(res, axis=0)
        x, y1 = cum[:-1], cum[1:]
        xm, ym = x.mean(axis=0), y1.mean(axis=0)
        b = ((x - xm) * (y1 - ym)).sum(axis=0) / ((x - xm) ** 2).sum(axis=0)
        a = ym - b * xm
        ok = (b > 0) & (b < math.exp(-1 / 30))             # mean reversion faster than ~30 days
        bb = np.where(ok, b, 0.5)
        eq = (y1 - a - bb * x).std(axis=0) / np.sqrt(1 - bb**2)
        s = (cum[-1] - a / (1 - bb)) / eq
        state = np.where((state > 0) & (s > -0.5) | (state < 0) & (s < 0.5) | ~ok, 0, state)
        state = np.where((state == 0) & ok & (s < -entry), 1, np.where((state == 0) & ok & (s > entry), -1, state))
        W[i] = state * 2 / m
        beta = ((h - h.mean(axis=0)) * (spy[i - look + 1:i + 1] - spy[i - look + 1:i + 1].mean())[:, None]).mean(axis=0) / spy[i - look + 1:i + 1].var()
        H[i] = -(W[i] * beta).sum()
    return pd.DataFrame(W, index=p.index, columns=UNIVERSE).assign(SPY=H)


def volpremium(px, vix, v3, ratio=1.0):
    on = (vix < ratio * v3) & px["SVXY"].notna()
    return (0.30 * on).to_frame("SVXY")


# ---------------------------------------------------------------- measurement
def stats(x, days):
    r = x.dropna()
    yrs, eq = len(r) / days, (1 + r).cumprod()
    sh = r.mean() / r.std() * math.sqrt(days) if r.std() > 0 else 0
    return {"excess%/yr": 100 * (eq.iloc[-1] ** (1 / yrs) - 1), "vol%": 100 * r.std() * math.sqrt(days), "Sharpe": sh,
            "t": sh * math.sqrt(yrs), "maxDD%": 100 * (eq / eq.cummax() - 1).min()}


def weights(px, vix, v3):
    return {"trend": trend(px), "meanrev": meanrev(px), "momentum": momentum(px), "seasonality": seasonality(px),
            "pairs": pairs(px), "factors": factors(px), "ml": ml(px), "statarb": statarb(px), "volpremium": volpremium(px, vix, v3)}


LEVEL = dict(trend="1 beginner", meanrev="1 beginner", momentum="1 beginner", seasonality="1 beginner",
             pairs="2 intermediate", factors="2 intermediate", carry="2 intermediate",
             ml="3 advanced", statarb="3 advanced", volpremium="3 advanced")


def main():
    px, rf, vix, v3 = load_daily()
    W = weights(px, vix, v3)
    res = {n: engine(px[w.columns], w, rf) for n, w in W.items()}
    dbl = {n: engine(px[w.columns], w, rf, cost=2 * COST) for n, w in W.items()}
    res["carry"], dbl["carry"] = carry(rf), carry(rf, mult=2)
    spy = px["SPY"].pct_change().fillna(0) - rf
    rows = []
    for n in LEVEL:
        r, days = res[n], 365 if n == "carry" else 252
        b = spy.reindex(r.index).fillna(0)
        full, pre, out = (stats(r.net.loc[a:z], days) for a, z in ((None, None), (None, "2023-12-31"), (HOLDOUT, None)))
        bf, bo = stats(spy.loc[r.index[0]:], 252), stats(spy.loc[HOLDOUT:], 252)
        beta = r.net.cov(b) / b.var()
        rows.append({"level": LEVEL[n], "strategy": n, "from": r.index[0].year, **full, "gross Sharpe": stats(r.gross, days)["Sharpe"],
                     "2x-cost Sharpe": stats(dbl[n].net, days)["Sharpe"], "beta": beta, "turn/yr": r.turn.sum() / len(r) * days,
                     "invested%": 100 * (r.exposure > 0).mean(), "SPY Sharpe same period": bf["Sharpe"],
                     "Sharpe pre-2024": pre["Sharpe"], "Sharpe 2024+": out["Sharpe"], "excess% 2024+": out["excess%/yr"],
                     "maxDD% 2024+": out["maxDD%"], "SPY Sharpe 2024+": bo["Sharpe"]})
    t = pd.DataFrame(rows).set_index(["level", "strategy"])
    t.round(3).to_csv(HERE / "strategy_levels_results.csv")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(t.round(2).T.to_string())
    print("SPY full:", {k: round(v, 2) for k, v in stats(spy, 252).items()}, "| T-bill avg %/yr since 2024:", round(100 * 252 * rf.loc[HOLDOUT:].mean(), 2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(11, 13))
    for ax, lev in zip(axes, sorted(set(LEVEL.values()))):
        for n in [k for k in LEVEL if LEVEL[k] == lev]:
            ax.plot((1 + res[n].net).cumprod(), label=n, lw=1.4)
        ax.plot((1 + spy).cumprod(), label="SPY buy & hold", color="grey", lw=1, alpha=0.7)
        ax.axvline(pd.Timestamp(HOLDOUT), color="k", ls="--", lw=0.8)
        ax.set_yscale("log"); ax.set_title(f"{lev[2:]}: growth of $1 above T-bills, after costs (dashed: hold-out starts)")
        ax.legend(loc="upper left"); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "strategy_levels_equity.png", dpi=110)


if __name__ == "__main__":
    main()
