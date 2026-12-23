"""Profit in dollars for a small account, using the strategies and costs of strategy_levels_backtest.py.

Total return = strategy excess return + T-bill interest on the account. A second run also charges a flat fee per order
(one order each time a ticker's target weight changes), as brokers with a minimum commission do. Assumes fractional shares.
Not included: tax, withdrawal and currency fees, and interest that a small account may not actually receive.

Run: ..\\.venv\\Scripts\\python capital_backtest.py --capital 500      Education only, not financial advice.
"""
import argparse
import pandas as pd
import strategy_levels_backtest as S
import quant_validation as Q
from levels_data import load_daily


def account(ret, orders, capital, fee):
    """Equity path; stops at zero if the fees eat the account."""
    eq, path = capital, []
    for r, n in zip(ret.values, orders.values):
        eq = max(eq * (1 + r) - n * fee, 0)
        path.append(eq)
    return pd.Series(path, index=ret.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capital", type=float, default=500)
    ap.add_argument("--fee", type=float, default=1.0, help="flat fee per order in the second run (ETFs and stocks only)")
    a = ap.parse_args()
    px, rf, vix, v3 = load_daily()
    runs = {}
    for n, w in S.weights(px, vix, v3).items():
        net = S.engine(px[w.columns], w, rf).net
        runs[n] = (net + rf.reindex(net.index), (w.shift(S.LAG).fillna(0).diff().abs() > 1e-9).sum(axis=1).reindex(net.index))
    c = S.carry(rf).net
    runs["carry"] = (c + rf.reindex(c.index).ffill().fillna(0) * 252 / 365, None)
    cp = Q.crypto_prices()
    crf = rf.reindex(cp.index).ffill().fillna(0) * 252 / 365
    t = S.engine(cp, Q.crypto_trend(cp), crf, cost=0.0020).net
    runs["crypto_trend"] = (t + crf, None)
    spy = px["SPY"].pct_change().fillna(0)
    runs["SPY buy & hold"] = (spy, None)
    runs["T-bills only"] = (rf, None)
    rows = {}
    for n, (r, o) in runs.items():
        row = {}
        for lab, start in (("1y", "2025-12-22"), ("2024+", "2024-01-01"), ("since 2020", "2020-01-02")):
            x = r.loc[start:]
            zero = pd.Series(0, index=x.index)
            e = account(x, zero, a.capital, 0)
            row[f"profit {lab}"] = e.iloc[-1] - a.capital
            if lab == "2024+":
                peak = e.cummax().clip(lower=a.capital)
                row["worst drop $ 2024+"] = (e - peak).min()
                row["orders/yr"] = o.loc[start:].sum() / len(x) * 252 if o is not None else float("nan")
                row[f"profit 2024+ with ${a.fee:g}/order"] = (account(x, o.loc[start:], a.capital, a.fee).iloc[-1] - a.capital) if o is not None else float("nan")
        rows[n] = row
    out = pd.DataFrame(rows).T
    pd.set_option("display.width", 200)
    print(f"Start ${a.capital:g}, data to {px.index[-1].date()}")
    print(out.round(0).to_string())
    out.round(2).to_csv(S.HERE / "capital_results.csv")


if __name__ == "__main__":
    main()
