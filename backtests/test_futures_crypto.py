"""futures_crypto.py must reproduce the tested backtest on the same prices."""
import pathlib, sys
import pandas as pd, pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import futures_crypto as C
import futures_levels_backtest as F


@pytest.fixture(scope="module")
def data():
    out = {}
    for s in C.COINS:
        k, fr = F.load(s)
        ms = lambda i: (i.tz_localize(None) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)
        d = k.c.resample("1D").last()
        out[s] = {"close": dict(zip(ms(d.index), d)), "bars": dict(zip(ms(k.index), k[list("ohlc")].itertuples(index=False, name=None))),
                  "fund": list(zip(ms(fr.index.round("15min")), fr))}
    return out


@pytest.mark.parametrize("start,lev", [("2025-12-22", 2), ("2024-01-01", 2), ("2024-01-01", 1), ("2021-01-01", 2)])
def test_matches_backtest(data, start, lev):
    t = pd.Timestamp(start)
    ms = int(t.timestamp() * 1000)
    near = {s: {**d, "fund": [x for x in d["fund"] if x[0] >= ms]} for s, d in data.items()}
    b = F.bars()
    want, info = F.simulate(b, F.signals(b["signal"])["trend_long"], lev, 500, start)
    got = [r for r in C.simulate(near, ms, 500, lev) if r["finished"]]
    assert [r["day"] for r in got] == [str(d.date()) for d in want.index]
    assert max(abs(r["_equity"] / w - 1) for r, w in zip(got, want)) < 1e-9
    assert sum("LIQUIDATED" in r["orders"] for r in got) == info["liq"]


def test_missing_day_gives_no_signal(data):
    close = dict(data["BTCUSDT"]["close"])
    day = int(pd.Timestamp("2025-06-01").timestamp() * 1000)
    del close[day - 10 * C.DAY]
    with pytest.raises(SystemExit):
        C.signal(close, day)


def test_paper_starts_in_the_future_and_freezes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(C, "OUT", tmp_path)
    noon = int(pd.Timestamp("2026-12-23 12:00").timestamp() * 1000)
    C.paper("many", None, None, noon)
    first = (tmp_path / "futures_crypto_paper_many.json").read_text()
    assert '"2026-12-24"' in first
    C.paper("many", 9999, 1, noon)
    assert (tmp_path / "futures_crypto_paper_many.json").read_text() == first


def test_paper_continues_from_saved_days(tmp_path, monkeypatch, data):
    """Updating day by day gives the same account as one long replay, and never holds more than the slots allow."""
    monkeypatch.setattr(C, "OUT", tmp_path)
    monkeypatch.setattr(C, "exchange_rules", lambda: {s: {"step": 0.001, "min": m} for s, m in C.COINS.items()})
    monkeypatch.setattr(C, "closes", lambda coins, first, now: {s: {t: v for t, v in data[s]["close"].items() if t + C.DAY <= now} for s in coins})

    def day_data(s, day):
        return {t: b for t, b in data[s]["bars"].items() if day + C.BAR <= t <= min(day + C.DAY + C.BAR, clock[0])}, [x for x in data[s]["fund"] if x[0] >= day]
    monkeypatch.setattr(C, "fetch_day", day_data)
    start = C.to_ms("2026-08-10"); clock = [0]
    f = tmp_path / "futures_crypto_paper.json"
    f.write_text('{"start": "2026-08-10", "capital": 500.0, "leverage": 2, "ma": 50, "cost": 0.0007}')      # format of the first version
    for n in (0.5, 1.5, 1.6, 9.2, 30.1):
        clock[0] = start + int(n * C.DAY); rows = C.paper_rows("major", C.paper_state("major"), clock[0])
    st = C.paper_state("major")
    want = C.simulate(data, start, 500, 2)[:30]
    assert len(st["days"]) == 30 and st["days"][-1]["_equity"] == pytest.approx(want[-1]["_equity"], rel=1e-9)
    assert any(r["holding"] for r in rows)


def test_plus_set(monkeypatch):
    coins = C.universe("plus")
    assert len(coins) == C.SLOTS["plus"] == 6 and {"SOLUSDT", "HYPEUSDT", "XRPUSDT", "1000PEPEUSDT"} < set(coins)
    assert set(C.PAPER) == set(C.SLOTS) and len(set(C.PAPER.values())) == 5
    import dashboard
    assert set(dashboard.PAPER.values()) == set(C.SLOTS)


@pytest.mark.parametrize("start,lev", [("2024-01-01", 2), ("2021-01-01", 1)])
def test_long_short_matches_backtest(data, start, lev):
    t = pd.Timestamp(start); ms = int(t.timestamp() * 1000)
    near = {s: {**d, "fund": [x for x in d["fund"] if x[0] >= ms]} for s, d in data.items()}
    b = F.bars()
    want, info = F.simulate(b, F.signals(b["signal"])["trend_ls"], lev, 500, start)
    got = [r for r in C.simulate(near, ms, 500, lev, short=True) if r["finished"]]
    assert max(abs(r["_equity"] / w - 1) for r, w in zip(got, want)) < 1e-9 and len(got) == len(want)
    assert sum(r["orders"].count("LIQUIDATED") for r in got) == info["liq"]
    assert any(n < 0 for r in got for n in r["holding"].values())


def test_only_ls_sets_short():
    close = {-k * C.DAY: 1.0 if k == 1 else 2.0 for k in range(1, 51)}
    assert C.signal(close, 0)[0] == 0 and C.signal(close, 0, True)[0] == -1
    assert C.signal(dict.fromkeys(close, 0.0), 0, True)[0] == 0           # a coin that left the list is closed, not shorted
    assert [w for w in C.SLOTS if C.can_short(w)] == ["major_ls", "plus_ls"] and C.universe("plus_ls") == C.universe("plus")
