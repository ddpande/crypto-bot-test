"""futures_trader.py against a fake exchange. No network, no real or testnet order."""
import io, json, pathlib, sys, urllib.error, urllib.parse
from decimal import Decimal as D
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import futures_crypto as C
import futures_trader as T

COINS = {"BTCUSDT": 50.0, "ETHUSDT": 20.0, "SOLUSDT": 5.0, "XRPUSDT": 5.0}
DAY0 = 1_798_070_400_000                    # 2026-12-24 00:00 UTC


class Fake(T.Exchange):
    def __init__(self, equity=500.0):
        self.mode, self.base, self.key, self.secret, self.offset = "testnet", "https://fake", "KEY", "SECRET", 0
        self.eq, self.pos, self.price, self.sent, self.t = equity, dict.fromkeys(COINS, D(0)), {"BTCUSDT": 45000.0, "ETHUSDT": 1500.0, "SOLUSDT": 80.0, "XRPUSDT": 1.0}, [], DAY0 + C.BAR
        self.wide = None
        self.hedge, self.open, self.moved, self.fail, self.lost, self.orders = False, [], 0.0, None, False, {}

    def now(self): return self.t
    def sync_clock(self): pass

    def http(self, method, url, headers):
        u = urllib.parse.urlparse(url)
        p, q = u.path, dict(urllib.parse.parse_qsl(u.query))
        assert u.hostname == "fake"
        if method == "POST":
            self.sent.append((p, q))
        if p.endswith("/exchangeInfo"):
            return {"symbols": [{"symbol": s, "status": "TRADING", "filters": [{"filterType": "LOT_SIZE", "stepSize": "0.001"},
                    {"filterType": "MARKET_LOT_SIZE", "stepSize": "0.001"}, {"filterType": "MIN_NOTIONAL", "notional": str(m)}]} for s, m in COINS.items()]}
        if p.endswith("/bookTicker"): return {"bidPrice": str(self.price[q["symbol"]] * (0.9 if q["symbol"] == self.wide else 1)), "askPrice": str(self.price[q["symbol"]])}
        if p.endswith("/account"): return {"totalMarginBalance": str(self.eq)}
        if p.endswith("/positionRisk"): return [{"symbol": s, "positionAmt": str(v)} for s, v in self.pos.items() if v]
        if p.endswith("/dual"): return {"dualSidePosition": self.hedge}
        if p.endswith("/openOrders"): return self.open
        if p.endswith("/income"): return [{"income": str(self.moved), "time": self.t}] if self.moved else []
        if p.endswith("/marginType"): raise urllib.error.HTTPError(url, 400, "", {}, io.BytesIO(b'{"code":-4046,"msg":"No need"}'))
        if p.endswith("/leverage"): return {}
        if p.endswith("/order") and method == "POST":
            if self.fail == "reject" or self.fail == q["symbol"]: raise urllib.error.HTTPError(url, 400, "", {}, io.BytesIO(b'{"code":-2019,"msg":"Margin is insufficient."}'))
            if self.fail == "never arrives": raise TimeoutError
            n = D(q["quantity"])
            assert q["side"] == "BUY" or q["reduceOnly"] == "true"
            self.pos[q["symbol"]] += n if q["side"] == "BUY" else -n
            o = self.orders[q["newClientOrderId"]] = {"status": "FILLED", "executedQty": str(n), "avgPrice": "1", "orderId": 1}
            if self.fail == "answer lost": raise TimeoutError
            return o
        if p.endswith("/order"):
            if q["origClientOrderId"] in self.orders: return self.orders[q["origClientOrderId"]]
            raise urllib.error.HTTPError(url, 400, "", {}, io.BytesIO(b'{"code":-2013,"msg":"Order does not exist."}'))
        raise AssertionError(p)

    def order_list(self): return [(q["symbol"], q["side"], q["quantity"]) for p, q in self.sent if p.endswith("/order")]


@pytest.fixture
def go(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "OUT", tmp_path)
    monkeypatch.setattr(C, "SLOTS", {"many": 2, "major": 2})
    monkeypatch.setattr(C, "universe", lambda which="many": list(COINS) if which == "many" else ["BTCUSDT", "ETHUSDT"])
    monkeypatch.setattr(T.time, "sleep", lambda s: None)
    up = {"BTCUSDT": True, "ETHUSDT": True, "SOLUSDT": False, "XRPUSDT": False}
    last = {"BTCUSDT": 45000.0, "ETHUSDT": 1500.0, "SOLUSDT": 80.0, "XRPUSDT": 1.0}
    monkeypatch.setattr(T, "signals", lambda now, coins=(), held=(): (now // C.DAY * C.DAY, {s: (v, last[s], 1.0) for s, v in up.items() if s in coins}))

    def go(ex, *args, send=True, mode="testnet", **kw):
        kw.setdefault("coins", "many" if go.state is None else None)
        a = T.argparse.Namespace(command=args[0] if args else "trade", send=send, capital=500.0, capital_given=False, max_drop=50, **kw)
        f = tmp_path / f"futures_trader_{mode}.json"
        if not f.exists(): a.coins = kw["coins"] or "many" if not kw.get("ask") else None
        try:
            T.run(mode, a, ex)
        finally:
            go.state = json.loads(f.read_text()) if f.exists() else None
        return go.state
    go.up, go.dir, go.state = up, tmp_path, None
    return go


def test_full_cycle(go):
    ex = Fake()
    go(ex, send=False)
    assert ex.sent == []                                                 # a plan sends nothing
    st = go(ex)
    assert ex.order_list() == [("BTCUSDT", "BUY", "0.010"), ("ETHUSDT", "BUY", "0.323")]     # 500 x 97% x 2 / 2 per coin
    assert st["done"] == "2026-12-24"
    go(ex); assert len(ex.order_list()) == 2                             # same day: nothing more
    ex.t += C.DAY
    go(ex); assert len(ex.order_list()) == 2                             # next day, same price: nothing to adjust
    go.up["BTCUSDT"] = False; ex.t += C.DAY
    st = go(ex)
    assert ex.order_list()[2:] == [("BTCUSDT", "SELL", "0.010")] and st["held"] == {"ETHUSDT": "0.323"}
    assert {(q["symbol"], q["leverage"]) for p, q in ex.sent if p.endswith("/leverage")} == {("BTCUSDT", "2"), ("ETHUSDT", "2")}


def test_same_size_as_paper_account(go):
    """With room for fees (big account, $500 used) the first orders equal the backtested simulator's."""
    bars = {DAY0 + k * C.BAR: (p, p, p, p) for k in range(1, 3) for p in [0]}
    ex = Fake(5000); go(ex)
    data = {s: {"close": {DAY0 - k * C.DAY: 2.0 if k == 1 else 1.0 for k in range(1, 51)}, "bars": {t: (ex.price[s],) * 4 for t in bars}, "fund": []} for s in C.COINS}
    for s in data: data[s]["close"][DAY0 - C.DAY] = ex.price[s]
    row = C.simulate(data, DAY0, 500, 2)[0]
    assert {s: float(q) for s, _, q in ex.order_list()} == pytest.approx(row["holding"])


def test_allocation_compounds_and_ignores_deposits(go, capsys):
    ex = Fake(5000); go(ex, send=True)
    ex.eq, ex.moved, ex.t = 6100, 1000, ex.t + C.DAY                    # +100 profit, +1000 deposit
    go(ex, send=False)
    assert "allocation $600.00" in capsys.readouterr().out


def test_kill_switch_closes_and_halts(go):
    ex = Fake(5000); go(ex)
    ex.eq -= 251; ex.t += C.DAY
    st = go(ex)
    assert st["halted"] and not any(ex.pos.values())
    n = len(ex.sent); ex.t += C.DAY; go(ex); assert len(ex.sent) == n    # stays out although the signal is long
    assert go(ex, "resume")["halted"] == ""
    go(ex); assert ex.pos["ETHUSDT"] > 0


def test_close_command_halts(go):
    ex = Fake(5000); go(ex); st = go(ex, "close")
    assert st["halted"] and not any(ex.pos.values())


@pytest.mark.parametrize("setup", ["hedge", "orders", "foreign", "short", "added", "poor", "early"])
def test_refuses(go, setup):
    ex = Fake(5000)
    if setup in ("short", "added"): go(ex); ex.t += C.DAY
    if setup == "hedge": ex.hedge = True
    if setup == "orders": ex.open = [{"symbol": "BTCUSDT"}]
    if setup == "foreign": ex.pos["BTCUSDT"] = D("0.01")
    if setup == "short": ex.pos["BTCUSDT"] = D("-0.01")
    if setup == "added": ex.pos["ETHUSDT"] += D("1")
    if setup == "poor": ex.eq = 400
    if setup == "early": ex.t = DAY0 + 60_000
    n = len(ex.sent)
    with pytest.raises(T.Stop): go(ex)
    assert len(ex.sent) == n


def test_order_problems(go):
    ex = Fake(); ex.fail = "answer lost"; st = go(ex)                    # filled, reply lost: found again by its id, not repeated
    assert len(ex.order_list()) == 2 and st["done"]
    ex = Fake(); ex.fail = "never arrives"; (go.dir / "futures_trader_testnet.json").unlink()
    with pytest.raises(T.Unclear): go(ex)
    assert len(ex.order_list()) == 1 and not go.state["done"]            # one attempt only, and the day is not marked finished


def test_one_bad_coin_does_not_block_the_rest(go, capsys):
    ex = Fake(); ex.fail = "BTCUSDT"; st = go(ex)
    assert list(st["held"]) == ["ETHUSDT"] and st["done"] and "PROBLEM: BUY BTCUSDT" in capsys.readouterr().out
    ex = Fake(); ex.wide = "BTCUSDT"; (go.dir / "futures_trader_testnet.json").unlink(); st = go(ex)
    assert list(st["held"]) == ["ETHUSDT"] and "SKIPPED: BTCUSDT" in capsys.readouterr().out


def test_refused_sell_stops(go):
    ex = Fake(); go(ex); go.up["BTCUSDT"] = False; ex.t += C.DAY; ex.fail = "BTCUSDT"
    with pytest.raises(T.Stop): go(ex)
    assert go.state["done"] == "2026-12-24" and "BTCUSDT" in go.state["held"]


def test_slots(go):
    go.up.update(SOLUSDT=True, XRPUSDT=True)
    ex = Fake(); assert list(go(ex)["held"]) == ["BTCUSDT", "ETHUSDT"]     # two slots, largest first
    go.up["BTCUSDT"] = False; ex.t += C.DAY
    assert list(go(ex)["held"]) == ["ETHUSDT", "SOLUSDT"]
    go.up["BTCUSDT"] = True; ex.t += C.DAY
    assert list(go(ex)["held"]) == ["ETHUSDT", "SOLUSDT"]                  # a returning giant waits for a free slot
    small = Fake(45); (go.dir / "futures_trader_testnet.json").unlink()
    with pytest.raises(T.Stop): go(small)                                  # less than --capital
    assert T.choose({s: (True, small.price[s], 1.0) for s in COINS}, {}, 25, small.rules(), 2) == ["ETHUSDT", "SOLUSDT"]      # BTC costs $50 or more


def test_live_needs_typed_confirmation(go, monkeypatch):
    ex = Fake()
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    with pytest.raises(T.Stop): go(ex, mode="live")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda _: "yes"); go(ex, mode="live")
    assert ex.sent == []
    monkeypatch.setattr("builtins.input", lambda _: "SEND"); go(ex, mode="live")
    assert len(ex.order_list()) == 2


def test_command_line_guards(monkeypatch):
    for bad in (["--send"], ["--live", "--send", "--loop"], ["--live", "--testnet"], ["close"], ["--testnet", "--loop"]):
        with pytest.raises(SystemExit): T.main(bad)
    for v in ("KEY", "SECRET"): monkeypatch.delenv(f"BINANCE_LIVE_{v}", raising=False)
    with pytest.raises(T.Stop): T.Exchange("live")


def test_lock_and_no_secret_in_errors(go):
    with T.Lock("testnet"):
        with pytest.raises(T.Stop):
            with T.Lock("testnet"): pass
    ex = Fake(); ex.fail = "never arrives"
    with pytest.raises(T.Stop) as e: go(ex)
    assert "signature" not in str(e.value) and "SECRET" not in str(e.value)


def test_coin_set_is_chosen_once(go):
    with pytest.raises(T.Stop): go(Fake(), coins=None, ask=True)          # no silent default for an account
    go.up["SOLUSDT"] = True; go.up["BTCUSDT"] = False
    ex = Fake(); assert list(go(ex, coins="major")["held"]) == ["ETHUSDT"]      # SOL is LONG but not in this set
    ex.t += C.DAY
    with pytest.raises(T.Stop): go(ex, coins="many")


def test_paper_mode_needs_no_account(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(C, "OUT", tmp_path)
    monkeypatch.setattr(C, "get", lambda p: {"serverTime": DAY0 + 12 * 3_600_000})
    def never(*a, **k): raise AssertionError("paper mode contacted an account")
    monkeypatch.setattr(T, "Exchange", never); monkeypatch.setattr(T, "run", never)
    T.main(["--paper", "--send", "--coins", "plus"])                     # --send changes nothing here
    assert "waiting for the first fill at 2026-12-25" in capsys.readouterr().out
    row = {"day": "2026-12-25", "finished": False, "orders": "BUY 1 X @ 2", "holding": {"X": 1}, "_equity": 512.0}
    monkeypatch.setattr(C, "paper_rows", lambda w, st, now: [row])
    ticks = []
    def sleep(s):
        assert 0 < s <= 920; ticks.append(s)
        if len(ticks) == 2: raise KeyboardInterrupt
    monkeypatch.setattr(T.time, "sleep", sleep)
    T.main(["--paper", "--loop"])                                        # finds the account that exists
    out = capsys.readouterr().out
    assert out.count("BUY 1 X") == 1 and out.count("$512.00 (+12.00)") == 2 and "Stopped" in out


def test_paper_loop_survives_missing_data(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(C, "OUT", tmp_path)
    monkeypatch.setattr(C, "get", lambda p: sys.exit("Binance data unavailable"))
    monkeypatch.setattr(T.time, "sleep", lambda s: (_ for _ in ()).throw(KeyboardInterrupt))
    T.main(["--paper", "--loop"])
    assert "not updated: Binance data unavailable" in capsys.readouterr().out


@pytest.fixture
def ls(go, monkeypatch):
    """The fake account, on a set that may short: side -1 where go.up is False."""
    monkeypatch.setattr(C, "SLOTS", {"many": 2, "major": 2, "major_ls": 2})
    monkeypatch.setattr(C, "universe", lambda which="many": ["BTCUSDT", "ETHUSDT"])
    last = {"BTCUSDT": 45000.0, "ETHUSDT": 1500.0}
    monkeypatch.setattr(T, "signals", lambda now, coins=(), held=(), short=False: (now // C.DAY * C.DAY, {s: (1 if go.up[s] else -1 if short else 0, last[s], 1.0) for s in last}))
    return lambda ex, *a, **kw: go(ex, *a, **{"coins": "major_ls", **kw})


class Both(Fake):
    """Accepts shorts, but like Binance refuses a reduce-only order that would grow or flip a position."""
    def http(self, method, url, headers):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
        if method == "POST" and "side" in q:
            n = D(q["quantity"]) * (1 if q["side"] == "BUY" else -1); have = self.pos[q["symbol"]]
            if q.get("reduceOnly") == "true": assert have * n < 0 and abs(n) <= abs(have)
            else:
                assert have * n >= 0                                     # one order never crosses zero
                if q["side"] == "SELL": url = url.replace("side=SELL", "side=SELL&reduceOnly=true")      # past the long-only check in Fake
        return super().http(method, url, headers)


def test_short_cycle(go, ls):
    go.up["BTCUSDT"] = False
    ex = Both(); st = ls(ex)
    assert ex.order_list() == [("BTCUSDT", "SELL", "0.010"), ("ETHUSDT", "BUY", "0.323")] and st["held"] == {"BTCUSDT": "-0.010", "ETHUSDT": "0.323"}
    ex.t += C.DAY; ls(ex); assert len(ex.order_list()) == 2               # nothing changed
    go.up.update(BTCUSDT=True, ETHUSDT=False); ex.t += C.DAY; st = ls(ex)      # both flip: closes first, then opens
    assert ex.order_list()[2:] == [("BTCUSDT", "BUY", "0.010"), ("ETHUSDT", "SELL", "0.323"), ("BTCUSDT", "BUY", "0.010"), ("ETHUSDT", "SELL", "0.323")]
    assert st["held"] == {"BTCUSDT": "0.010", "ETHUSDT": "-0.323"}
    ex.t += C.DAY; ex.price["ETHUSDT"] = 3000.0; ls(ex)                    # a short that grew too big is bought back in part
    assert ex.order_list()[-1] == ("ETHUSDT", "BUY", "0.162")
    st = ls(ex, "close"); assert not any(ex.pos.values()) and st["held"] == {} and st["halted"]


def test_short_guards(go, ls):
    go.up["BTCUSDT"] = False
    ex = Both(); ls(ex); ex.t += C.DAY; ex.pos["BTCUSDT"] = D("-0.02")     # someone added to the short
    with pytest.raises(T.Stop): ls(ex)
    ex.pos["BTCUSDT"] = D("0.01")                                         # or turned it around
    with pytest.raises(T.Stop): ls(ex)
    ex.pos["BTCUSDT"] = D(0); ls(ex); assert ex.pos["BTCUSDT"] < 0         # liquidated: allowed to open again
    go.up["BTCUSDT"] = True; ex.t += C.DAY; ex.fail = "BTCUSDT"; n = len(ex.order_list())
    with pytest.raises(T.Stop): ls(ex)                                    # the close is refused, so the long is not opened
    assert [o[0] for o in ex.order_list()[n:]].count("BTCUSDT") == 1 and D(go.state["held"]["BTCUSDT"]) < 0


def test_long_only_account_cannot_open_a_short(tmp_path):
    ex = Both(); st = {"held": {}}
    with pytest.raises(T.Stop): T.execute(ex, [("BTCUSDT", "SELL", D("0.01"))], st, DAY0, tmp_path / "s", tmp_path / "l", 500)
    assert ex.sent == []
