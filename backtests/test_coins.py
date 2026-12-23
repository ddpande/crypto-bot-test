import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import coins as K

NOW, OLD = 10**12, 10**12 - 100 * 86_400_000


def contract(base, **kw):
    return {"symbol": base + "USDT", "baseAsset": base, "status": "TRADING", "contractType": "PERPETUAL", "quoteAsset": "USDT", "underlyingType": "COIN", "onboardDate": OLD, **kw}


def cap(id, sym, price, m, name=None):
    return {"id": id, "symbol": sym, "current_price": price, "market_cap": m, "name": name or id}


def test_select():
    contracts = [contract("BTC"), contract("1000SHIB"), contract("SMALL"), contract("NEW", onboardDate=NOW), contract("USDC"), contract("PAXG"),
                 contract("TWIN"), contract("STABLE"), contract("GONE", status="SETTLING"), contract("TSLA", underlyingType="EQUITY")]
    prices = {"BTCUSDT": 45000, "1000SHIBUSDT": 0.005, "SMALLUSDT": 1.5, "NEWUSDT": 2, "USDCUSDT": 1.0, "PAXGUSDT": 4000, "TWINUSDT": 3, "STABLEUSDT": 0.02, "GONEUSDT": 1, "TSLAUSDT": 9}
    caps = [cap("bitcoin", "btc", 45100, 9e11), cap("shiba", "shib", 0.000005, 2e9), cap("small", "small", 1.5, 5e7), cap("new", "new", 2, 1e9),
            cap("usd-coin", "usdc", 1.0, 7e10), cap("pax-gold", "paxg", 4000, 1e9), cap("twin-a", "twin", 0.1, 1e10), cap("twin-b", "twin", 3.01, 6e7),
            cap("stable-2", "stable", 0.02, 2e8), cap("gone", "gone", 1, 1e9), cap("tesla", "tsla", 9, 1e9)]
    assert K.select(contracts, prices, caps, NOW) == [("BTCUSDT", 900_000_000_000), ("1000SHIBUSDT", 2_000_000_000), ("STABLEUSDT", 200_000_000), ("TWINUSDT", 60_000_000)]
