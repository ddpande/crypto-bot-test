import pathlib, sys
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import daily as X


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(X.C, "OUT", tmp_path); monkeypatch.setattr(X, "LOG", tmp_path / "daily.log"); monkeypatch.setattr(X, "WAIT", 0)
    for k in ("KEY", "SECRET"): monkeypatch.delenv(f"BINANCE_TESTNET_{k}", raising=False)
    return tmp_path


def test_jobs(home, monkeypatch):
    assert X.jobs() == []
    (home / "futures_crypto_paper_plus.json").write_text("{}"); (home / "futures_trader_testnet.json").write_text("{}")
    assert [j[0] for j in X.jobs()] == ["paper plus"]                    # testnet needs keys too
    for k in ("KEY", "SECRET"): monkeypatch.setenv(f"BINANCE_TESTNET_{k}", "x"); monkeypatch.setenv(f"BINANCE_LIVE_{k}", "x")
    (home / "futures_trader_live.json").write_text("{}")
    assert [j[0] for j in X.jobs()] == ["paper plus", "testnet"] and not any("--live" in j[1] for j in X.jobs())


def test_retries_and_log(home):
    assert X.run("good", ["-c", "print('fine')"]) and not X.run("bad", ["-c", "raise SystemExit('no data')"])
    log = X.LOG.read_text(encoding="utf-8")
    assert log.count("good: OK") == 1 and log.count("bad: FAILED") == 3 and "no data" in log
    assert not X.run("unclear", ["-c", "raise SystemExit('The result of BUY is unknown.')"])
    assert X.LOG.read_text(encoding="utf-8").count("unclear: FAILED") == 1
