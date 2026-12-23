"""The statistics must reject noise and detect a planted edge."""
import numpy as np, pandas as pd
import quant_validation as Q

IDX = pd.bdate_range("2006-01-02", periods=5000)


def series(mean, seed):
    return pd.Series(np.random.default_rng(seed).normal(mean, 0.01, 5000), index=IDX)


def test_alpha_and_beta():
    b = series(0.0004, 1)
    a, beta, t = Q.alpha(0.5 * b + series(0.0006, 2), b, 252)
    assert abs(beta - 0.5) < 0.05 and abs(a - 0.0006 * 252) < 0.08 and t > 2
    ts = [Q.alpha(series(0, s), b, 252)[2] for s in range(10, 210)]
    assert np.mean(np.abs(ts) > 1.96) < 0.11                      # about 5% false alarms


def test_deflated_punishes_many_trials():
    r = series(0.0004, 3)
    assert Q.deflated(r, 2) > Q.deflated(r, 1000)
    best = max((series(0, s) for s in range(100)), key=lambda x: x.mean() / x.std())
    assert Q.deflated(best, 100) < 0.95 and Q.deflated(series(0.001, 4), 100) > 0.95


def test_bootstrap_covers_sharpe():
    r = series(0.0004, 5)
    lo, hi = Q.bootstrap(r, 252)
    assert lo < Q.sharpe(r, 252) < hi and 0.6 < hi - lo < 1.2      # theory: about 0.88 for 20 years


def test_timing():
    ret = series(0.0004, 6).to_frame("A")
    noise = pd.DataFrame({"A": (np.random.default_rng(7).random(5000) < 0.5).astype(float)}, index=IDX)
    skill = pd.DataFrame({"A": np.where(np.random.default_rng(8).random(5000) < 0.6, ret.A > 0, ret.A <= 0).astype(float)}, index=IDX)
    assert Q.timing_p(noise, ret, 300) > 0.02 and Q.timing_p(skill, ret, 300) < 0.01


def test_pbo_and_walk_forward():
    noise = [Q.pbo(pd.DataFrame({i: series(0, 100 * k + i) for i in range(8)})) for k in range(1, 13)]
    assert 0.3 < np.mean(noise) < 0.7
    good = pd.DataFrame({i: series(0.001 if i == 0 else 0, i + 50) for i in range(8)})
    assert Q.pbo(good) < 0.1 and Q.walk_forward(good, 252) > 1


def test_crypto_no_lookahead():
    px = Q.crypto_prices()
    pd.testing.assert_frame_equal(Q.crypto_trend(px).loc[:"2022-03-01"], Q.crypto_trend(px.loc[:"2022-03-01"]))
