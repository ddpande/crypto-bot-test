"""Checks that the engine is right and that no strategy sees the future. Run: python -m pytest test_strategy_levels.py -q"""
import numpy as np, pandas as pd, pytest
import strategy_levels_backtest as S
from levels_data import load_daily


@pytest.fixture(scope="module")
def data():
    return load_daily()


def test_engine_timing_and_cost():
    i = pd.bdate_range("2020-01-01", periods=6)
    px = pd.DataFrame({"A": [100, 110, 121, 133.1, 133.1, 133.1]}, index=i)
    w = pd.DataFrame({"A": [1.0, 0, 0, 0, 0, 0]}, index=i)
    out = S.engine(px, w, pd.Series(0.0, index=i), cost=0.01)
    # signal at close 0, fill at close 1, earns only close 1 -> close 2
    assert out.index[0] == i[2]
    np.testing.assert_allclose(out.gross.values, [0.1, 0, 0, 0], atol=1e-12)
    np.testing.assert_allclose(out.net.values, [0.09, -0.01, 0, 0], atol=1e-12)


@pytest.mark.parametrize("cut", ["2015-06-17", "2022-10-05"])
def test_no_lookahead(data, cut):
    """Weights up to a date must not change when everything after it is deleted."""
    px, _, vix, v3 = data
    full, part = S.weights(px, vix, v3), S.weights(px.loc[:cut], vix.loc[:cut], v3.loc[:cut])
    for n in full:
        if n == "seasonality":                       # calendar only
            continue
        pd.testing.assert_frame_equal(full[n].loc[:cut], part[n], check_freq=False, obj=n)
        assert part[n].abs().sum().sum() > 0 or (n == "factors"), n


def test_seasonality_days(data):
    px, rf, *_ = data
    held = S.seasonality(px)["SPY"].shift(S.LAG)
    d = held.loc["2024-05-29":"2024-06-07"]
    assert list(d[d > 0].index.strftime("%m-%d")) == ["05-31", "06-03", "06-04", "06-05"]


def test_noise_gives_no_edge(data):
    """Same dates, random independent returns with zero mean: gross Sharpe must be close to zero."""
    px, rf, vix, v3 = data
    names, sharpes = ["meanrev", "momentum", "pairs", "statarb"], {}
    for seed in range(4):
        rng = np.random.default_rng(seed)
        fake = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(-0.00005, 0.01, px.shape), axis=0)), index=px.index, columns=px.columns)
        for n in names:
            w = getattr(S, n)(fake)
            g = S.engine(fake[w.columns], w, rf * 0).gross
            sharpes.setdefault(n, []).append(g.mean() / g.std() * 252**0.5)
    for n, v in sharpes.items():
        assert abs(np.mean(v)) < 0.45, (n, v)        # about 4 standard errors: 1 / sqrt(20 years * 4 seeds) = 0.11
