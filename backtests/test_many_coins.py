import numpy as np, pandas as pd, pytest
import many_coins_backtest as M


@pytest.fixture
def m():
    rng = np.random.default_rng(0); i = pd.date_range("2022-01-01", periods=400); cols = [f"C{k}USDT" for k in range(12)]
    c = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, .04, (400, 12)), axis=0)), index=i, columns=cols)
    c.iloc[250:, 3] = np.nan                                              # delisted
    return {"c": c, "o": c.shift(1), "l": c * .97, "usd": c * rng.uniform(1, 9, 12), "fund": c.fillna(0) * 0}


def test_no_lookahead(m):
    cut = m["c"].index[299]; part = {k: v.loc[:cut] for k, v in m.items()}
    a, b = M.top(m, 5), M.top(part, 5)
    pd.testing.assert_frame_equal(a.loc[:cut], b, check_freq=False)
    pd.testing.assert_frame_equal(M.slots(m, a, 3).loc[:cut], M.slots(part, b, 3), check_freq=False)


def test_limits(m):
    t = M.top(m, 5); s = M.slots(m, t, 3)
    assert t.sum(axis=1).max() == 5 and s.sum(axis=1).max() == 3 and not (s & ~t).any().any()
    assert not s.iloc[251:, 3].any()


def test_profit_by_hand(m):
    d = pd.date_range("2022-01-01", periods=62); c = pd.DataFrame({"XUSDT": [100.0] * 60 + [110, 121]}, index=d)
    m = {"c": c, "o": c.shift(1).fillna(100), "l": c.shift(1).fillna(100), "fund": c * 0}
    x, e = M.simulate(m, c > 0, 1, 2, 500, "2022-03-01")
    assert e.iloc[-1] == pytest.approx((500 - 1000 * .0015) + 2 * 500 * .1, rel=1e-6)      # signal at 110, in at 110, out at 121


def test_small_orders_and_liquidation(m):
    x, e = M.simulate(m, m["c"] > 0, 500, 2, 500, "2022-04-01")            # $2 slots
    assert e.iloc[-1] == 500 and x["signals too small %"] == 100
    m["l"] = m["o"] * .4
    assert M.simulate(m, m["c"] > 0, 12, 2, 500, "2022-04-01")[0]["liquidations"] > 0


def test_slots_can_change_by_day(m):
    n = pd.Series(5, index=m["c"].index); t = M.top(m, 5)
    a, b = M.simulate(m, t, 5, 2, 500, "2022-04-01")[1], M.simulate(m, t, n, 2, 500, "2022-04-01")[1]
    pd.testing.assert_series_equal(a, b)
    n.loc["2022-08-01":] = 10
    c = M.simulate(m, t, n, 2, 500, "2022-04-01")[1]
    assert (c.loc[:"2022-07-31"] == a.loc[:"2022-07-31"]).all() and c.iloc[-1] != a.iloc[-1]


def test_short_side_by_hand():
    d = pd.date_range("2022-01-01", periods=62); c = pd.DataFrame({"XUSDT": [100.0] * 60 + [90, 81]}, index=d)
    o = c.shift(1).fillna(100)
    m = {"c": c, "o": o, "h": o, "l": c, "fund": c * 0 + .001}
    x, e = M.simulate(m, c > 0, 1, 2, 500, "2022-03-01", side="both")
    assert e.iloc[-1] == pytest.approx((500 - 1000 * .0015) * (1 + 0) + 2 * 500 * (.1 + .001), abs=.4)      # short at 90, out at 81, funding received
    assert M.simulate(m, c > 0, 1, 2, 500, "2022-03-01")[1].iloc[-1] == 500      # long only stays flat
    m["h"] = o * 1.6
    x, e = M.simulate(m, c > 0, 1, 2, 500, "2022-03-01", side="both")
    assert x["liquidations"] == 1 and e.iloc[-1] < 1


def test_both_agrees_with_futures_levels():
    """Two independent simulators, BTC and ETH, long and short. They differ a little: daily open against 00:15 fills."""
    import futures_levels_backtest as F
    m, _, _ = M.load(); two = {k: v[["BTCUSDT", "ETHUSDT"]] for k, v in m.items()}
    a = M.simulate(two, two["c"].notna(), 2, 1, 500, "2024-01-01", side="both")[1]
    b = F.bars(); e, _ = F.simulate(b, F.signals(b["signal"])["trend_ls"], 1, 500, "2024-01-01")
    e.index = pd.DatetimeIndex(e.index).tz_localize(None)
    r = pd.concat([a.pct_change(), e.pct_change()], axis=1).dropna()
    assert r.corr().iloc[0, 1] > .97
