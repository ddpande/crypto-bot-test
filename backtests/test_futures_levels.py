import numpy as np, pandas as pd, pytest
import futures_levels_backtest as F


def fake(fill, low=None, high=None, fund=0.0):
    i = pd.date_range("2024-01-01", periods=len(fill))
    two = lambda v: pd.DataFrame({c: np.array(v, float) for c in F.COINS}, index=i)
    return {"signal": two(fill), "fill": two(fill), "low": two(low or fill), "high": two(high or fill), "fund": two([fund] * len(fill))}


def side(b, a, c):
    return pd.DataFrame({F.COINS[0]: float(a), F.COINS[1]: float(c)}, index=b["fill"].index)


def test_long_short_and_funding():
    b = fake([100, 110], fund=0.001)
    e, x = F.simulate(b, side(b, 1, 0), 2, 500, "2024-01-01")          # $500 long: +50 price, -0.5 funding, -0.35 fee
    assert e.iloc[-1] == pytest.approx(500 + 50 - 0.5 - 0.35)
    e, _ = F.simulate(b, side(b, -1, 0), 2, 500, "2024-01-01")         # short loses 50, receives funding
    assert e.iloc[-1] == pytest.approx(500 - 50 + 0.5 - 0.35)


def test_liquidation_uses_intraday_low():
    b = fake([100, 101], low=[89, 101])
    e, x = F.simulate(b, side(b, 1, 0), 10, 500, "2024-01-01")
    assert x["liq"] == 1 and e.iloc[-1] == pytest.approx(500 - 1.75 - (500 - 1.75) / 2)
    assert F.simulate(b, side(b, 1, 0), 5, 500, "2024-01-01")[1]["liq"] == 0
    b = fake([100, 99], high=[111, 99])
    assert F.simulate(b, side(b, -1, 0), 10, 500, "2024-01-01")[1]["liq"] == 1


def test_minimum_order():
    b = fake([100, 110])
    assert F.simulate(b, side(b, 1, 0), 1, 90, "2024-01-01")[0].iloc[-1] == 90      # $45 is below BTC's $50


def test_no_lookahead_and_fill_after_signal():
    b = F.bars()
    k, _ = F.load("BTCUSDT")
    d = pd.Timestamp("2023-05-10")
    assert b["signal"].loc[d, "BTCUSDT"] == k.c.loc["2023-05-09 23:45+00:00"]
    assert b["fill"].loc[d, "BTCUSDT"] == k.o.loc["2023-05-10 00:15+00:00"]
    assert b["low"].loc[d, "BTCUSDT"] == k.l.loc["2023-05-10 00:15+00:00":"2023-05-11 00:00+00:00"].min()
    full, part = F.signals(b["signal"]), F.signals(b["signal"].loc[:"2023-05-10"])
    for n in full:
        pd.testing.assert_frame_equal(full[n].loc[:"2023-05-10"], part[n], check_freq=False)


def test_selected_strategy():
    assert (F.STRATEGY, F.SELECTED_LEV, F.MA) == ("trend_long", 2, 50)
    p = F.bars()["signal"]
    s = F.signals(p)[F.STRATEGY]
    assert set(np.unique(s.values)) == {0.0, 1.0}                       # never short
    pd.testing.assert_frame_equal(s, (p > p.rolling(50).mean()) * 1.0)
