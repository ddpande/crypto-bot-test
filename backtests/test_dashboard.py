"""dashboard.py: right numbers, read only, local only, no keys on the page."""
import http.client, json, pathlib, sys, threading
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import dashboard as B
from test_futures_trader import Fake, go, C, T, DAY0, D  # noqa: F401


class Reader(Fake, B.ReadOnly):
    def http(self, method, url, headers):
        if "positionRisk" in url:
            return [{"symbol": "BTCUSDT", "positionAmt": "0.010", "unRealizedProfit": "12.5", "liquidationPrice": "0"}]
        return super().http(method, url, headers)


@pytest.fixture(autouse=True)
def prices(monkeypatch):
    monkeypatch.setattr(C, "get", lambda p: [{"symbol": "BTCUSDT", "price": "50000"}])
    monkeypatch.setattr(C, "universe", lambda which="many": ["BTCUSDT", "ETHUSDT"])
    monkeypatch.setattr(B, "signals", lambda which, now, held: {"BTCUSDT": (True, 1.0, 1.0), "ETHUSDT": (True, 1500.0, 1.0)})


def test_exchange_numbers_and_deposit(go):
    ex = Fake(5000); go(ex)
    r = Reader(6100); r.moved = 1000                                     # +100 profit, +1000 deposit
    d = B.exchange("testnet", DAY0 + C.DAY, r)
    assert d["equity"] == 6100 and d["profit"] == pytest.approx(100) and d["profit_pct"] == pytest.approx(20)
    assert d["coins"][0]["pnl"] == 12.5 and d["coins"][0]["value"] == 500 and d["coins"][0]["liquidation"] is None
    assert [c["held"] for c in d["coins"]] == [True, False] and d["long"] == 2
    assert len(d["orders"]) == 2 and r.sent == []
    r.eq = 5800
    d = B.exchange("testnet", DAY0 + 2 * C.DAY, r)
    assert d["change_24h"] == pytest.approx(-300) and d["drop_pct"] == pytest.approx(-40)      # 300 left of the 500 peak
    assert len((go.dir / "balance_testnet.csv").read_text().splitlines()) == 3


def test_cannot_send():
    with pytest.raises(T.Stop):
        Reader().market("BTCUSDT", "BUY", D("0.01"))
    assert "POST" not in pathlib.Path(B.__file__).read_text(encoding="utf-8")


def test_thin():
    now = DAY0 + 40 * C.DAY
    pts = [[t, t] for t in range(DAY0, now + 1, 300_000)]
    out = B.thin(pts, now)
    assert out[-1][0] == now and out == sorted(out) and 190 < len(out) < 210


def test_error_keeps_last_numbers(monkeypatch):
    B.DATA["paper"] = {"account": "paper", "equity": 510.0, "updated": 1, "error": ""}
    monkeypatch.setattr(B, "paper", lambda which, now: sys.exit("no data"))
    B.refresh("paper")
    assert B.DATA["paper"]["equity"] == 510 and B.DATA["paper"]["error"] == "no data"


def test_server_is_local_and_leaks_nothing(monkeypatch):
    monkeypatch.setenv("BINANCE_LIVE_KEY", "SECRETKEY1"); monkeypatch.setenv("BINANCE_LIVE_SECRET", "SECRETKEY2")
    s = B.Server(("127.0.0.1", 0), None); port = s.server_address[1]
    s.RequestHandlerClass = B.handler(["paper", "live"], port)
    threading.Thread(target=s.serve_forever, daemon=True).start()

    def ask(path, host=f"127.0.0.1:{port}", method="GET"):
        c = http.client.HTTPConnection("127.0.0.1", port); c.request(method, path, headers={"Host": host}); r = c.getresponse()
        return r.status, r.read().decode()
    assert ask("/")[0] == 200 and ask("/api/status?account=live")[0] == 200
    assert "SECRETKEY" not in ask("/")[1] + ask("/api/status?account=live")[1]
    assert ask("/", host="evil.example")[0] == 403
    assert ask("/../futures_trader.py")[0] == 404 and ask("/api/status?account=nope")[0] == 404
    assert ask("/api/status", method="POST")[0] == 501
    s.shutdown()
