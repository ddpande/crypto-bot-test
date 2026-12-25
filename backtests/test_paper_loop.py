"""Every day-to-day script accepts --paper --loop and stays away from real accounts."""
import pathlib, sys
import pytest
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "pretrade")]
import coins, daily, dashboard, futures_crypto as C, futures_trader as T, pretrade


@pytest.fixture
def naps(monkeypatch):
    """time.sleep that ends the loop at the third nap."""
    out = []
    def sleep(s):
        out.append(s)
        if len(out) == 3: raise KeyboardInterrupt
    monkeypatch.setattr("time.sleep", sleep)
    return out


@pytest.mark.parametrize("module", [C, T])
def test_bots_share_one_loop(module, monkeypatch):
    seen = []
    monkeypatch.setattr(C, "watch", lambda *a: seen.append(a))
    module.main(["--paper", "--loop"]); module.main(["--paper", "--loop", "--coins", "plus", "--capital", "300"])
    assert seen == [(None, None, None, True), ("plus", 300.0, None, True)]


def test_futures_crypto_commands(tmp_path, monkeypatch, naps, capsys):
    monkeypatch.setattr(C, "OUT", tmp_path)
    monkeypatch.setattr(C, "get", lambda p: sys.exit("no data"))
    C.main(["paper", "--loop", "--coins", "major"])
    assert len(naps) == 3 and capsys.readouterr().out.count("not updated: no data") == 3
    with pytest.raises(SystemExit): C.main(["--loop"])


def test_daily(monkeypatch, tmp_path):
    monkeypatch.setattr(daily.C, "OUT", tmp_path)
    (tmp_path / "futures_crypto_paper.json").write_text("{}"); (tmp_path / "futures_trader_testnet.json").write_text("{}")
    for k in ("KEY", "SECRET"): monkeypatch.setenv(f"BINANCE_TESTNET_{k}", "x")
    assert len(daily.jobs()) == 2 and [j[0] for j in daily.jobs(True)] == ["paper major"]
    clock, runs = [1_800_000_000.0], []
    monkeypatch.setattr(daily.time, "time", lambda: clock[0])
    monkeypatch.setattr(daily.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    def once(paper_only):
        runs.append((paper_only, clock[0] % 86_400, clock[0]))
        if len(runs) == 3: raise KeyboardInterrupt
        return 1                                                         # a bad day does not end the loop
    monkeypatch.setattr(daily, "once", once)
    assert daily.main(["--paper", "--loop"]) == 0
    assert [r[1] for r in runs[1:]] == [960, 960] and runs[2][2] - runs[1][2] == 86_400 and all(r[0] for r in runs)


def test_coins_refreshes_only_an_old_list(monkeypatch, tmp_path, naps):
    f, built = tmp_path / "coins.json", []
    monkeypatch.setattr(coins, "FILE", f)
    def build():
        built.append(1); f.write_text('{"date": "%s"}' % coins.time.strftime("%Y-%m-%d", coins.time.gmtime()))
    monkeypatch.setattr(coins, "build", build)
    f.write_text('{"date": "2020-01-01"}')
    coins.main(["--paper", "--loop"])
    assert len(naps) == 3 and len(built) == 1


def test_pretrade_survives_errors(monkeypatch, naps, capsys):
    monkeypatch.setattr(pretrade, "check", lambda a: 1 / 0)
    pretrade.main(["--paper", "--loop"])
    assert naps == [3600] * 3 and capsys.readouterr().out.count("Check failed") == 3


def test_dashboard_paper_only(monkeypatch):
    seen = []
    monkeypatch.setattr(dashboard, "configured", lambda: [*dashboard.PAPER, "testnet", "live"])
    monkeypatch.setattr(dashboard, "papers", lambda: list(dashboard.PAPER))
    monkeypatch.setattr(dashboard, "handler", lambda accounts, *a: seen.append(accounts))
    monkeypatch.setattr(dashboard, "Server", lambda *a: (_ for _ in ()).throw(OSError(1, "stop here")))
    monkeypatch.setattr(sys, "argv", ["dashboard.py", "--paper", "--loop"])
    with pytest.raises(SystemExit): dashboard.main()
    assert seen == [list(dashboard.PAPER)]
