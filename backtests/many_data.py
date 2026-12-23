"""Daily bars and funding for the coins in trader/coins.json plus delisted contracts. Cached in data/many. Resumable.

Bars take a few minutes. Funding is slow (rate limit); it can be stopped early, the backtest then uses the median funding of the day."""
import json, pathlib, sys, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from orb_futures_backtest import get, API, CACHE

DIR, END = CACHE / "many", int(pd.Timestamp("2026-12-22").timestamp() * 1000)


DIR.mkdir(parents=True, exist_ok=True)


def symbols():
    coins = list(json.loads((CACHE.parents[1] / "trader" / "coins.json").read_text(encoding="utf-8"))["coins"])
    f = DIR / "delisted.json"
    if not f.exists():
        d = [s["symbol"] for s in get(API + "exchangeInfo")["symbols"]
             if (s["status"], s["contractType"], s["quoteAsset"], s.get("underlyingType")) == ("SETTLING", "PERPETUAL", "USDT", "COIN")]
        f.write_text(json.dumps(d))
    return coins, json.loads(f.read_text())


def paged(path, limit, key, pause):
    t, rows = int(pd.Timestamp("2019-09-01").timestamp() * 1000), []
    while True:
        d = get(f"{API}{path}&startTime={t}&endTime={END - 1}&limit={limit}")
        rows += d
        time.sleep(pause)
        if len(d) < limit:
            return rows
        t = int(d[-1][key]) + 1


def klines(s):
    f = DIR / f"{s}_1d.csv"
    if not f.exists():
        r = paged(f"klines?interval=1d&symbol={urllib.parse.quote(s)}", 1500, 0, 0.5)
        pd.DataFrame([x[:5] + [x[7]] for x in r], columns=["t", "o", "h", "l", "c", "usd"]).to_csv(f, index=False)


def funding(s):
    f = DIR / f"{s}_fund.csv"
    if not f.exists():
        r = paged(f"fundingRate?symbol={urllib.parse.quote(s)}", 1000, "fundingTime", 0.62)      # limit: 500 requests per 5 minutes
        pd.DataFrame([(x["fundingTime"], x["fundingRate"]) for x in r], columns=["t", "r"]).to_csv(f, index=False)


if __name__ == "__main__":
    a, b = symbols()
    f = DIR / "other.json"                                    # still trading, but not in coins.json: bars only
    if not f.exists():
        f.write_text(json.dumps([s["symbol"] for s in get(API + "exchangeInfo")["symbols"] if s["symbol"] not in a and
                                 (s["status"], s["contractType"], s["quoteAsset"], s.get("underlyingType")) == ("TRADING", "PERPETUAL", "USDT", "COIN")]))
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(klines, a + b + json.loads(f.read_text())))
    print("daily bars done", len(a), len(b), flush=True)
    for s in a + b:
        funding(s)
    print("funding done")
