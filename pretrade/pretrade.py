"""Pre-trade check for crypto: strategy + news + public sentiment + narrative.

Run BEFORE opening any order. It reads only free public data and NEVER places an order.

  python pretrade.py                    # BTC and ETH
  python pretrade.py --coins BTC SOL    # any of the supported coins
  python pretrade.py --paper --loop     repeat every hour (--paper changes nothing: it never trades)
  python pretrade.py --json             # also print the machine-readable report

Sources (all free, no keys):
  strategy   Yahoo daily prices: price vs 50-day average (the trend rule from backtests/), volatility sizing
  sentiment  alternative.me Crypto Fear & Greed Index (0 = extreme fear, 100 = extreme greed)
  news       Google News RSS (last 2 days), Yahoo Finance news when it is up
  narrative  CoinGecko trending coins and trending categories

Writes trader/pretrade.json. Education only, not financial advice.
The news, sentiment and narrative checks are NOT backtested: they are context for a human, not proven filters.
"""
import argparse, json, math, pathlib, sys, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "trader" / "pretrade.json"
UA = {"User-Agent": "Mozilla/5.0 (pretrade-check; education)"}

COINS = {  # symbol: (Yahoo ticker, news search words)
    "BTC": ("BTC-USD", "Bitcoin"), "ETH": ("ETH-USD", "Ethereum"), "SOL": ("SOL-USD", "Solana crypto"),
    "XRP": ("XRP-USD", "XRP Ripple"), "DOGE": ("DOGE-USD", "Dogecoin"), "ADA": ("ADA-USD", "Cardano ADA"),
    "LTC": ("LTC-USD", "Litecoin"), "BNB": ("BNB-USD", "BNB Binance coin"), "AVAX": ("AVAX-USD", "Avalanche AVAX"),
    "LINK": ("LINK-USD", "Chainlink LINK"),
}
MA, TARGET_VOL = 50, 0.40

# words that mean "read this before trading": big one-off events
EVENT_WORDS = ["hack", "exploit", "stolen", "drain", "sec ", "lawsuit", "sued", "charges", "ban", "delist",
               "halt", "bankrupt", "insolven", "liquidat", "etf", "approval", "approve", "reject", "fork",
               "upgrade", "outage", "depeg", "fed ", "rate cut", "rate hike", "tariff", "war"]
POS = ["surge", "soar", "rally", "jump", "gain", "record", "high", "bull", "inflow", "approve", "rebound", "climb", "rise"]
NEG = ["plunge", "crash", "drop", "fall", "slump", "tumble", "low", "bear", "outflow", "hack", "fear", "sell-off",
       "selloff", "weak", "decline", "slide", "loss", "lawsuit", "liquidat", "ban"]


def get(url, timeout=20):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def strategy(ticker):
    import numpy as np, pandas as pd, yfinance as yf
    df = yf.download(ticker, period="400d", auto_adjust=True, progress=False)
    if df.empty:
        return {"error": "no price data"}
    close = df["Close"].squeeze().dropna()
    ret = close.pct_change()
    ma = close.rolling(MA).mean()
    vol = float(ret.ewm(span=30).std().iloc[-1] * math.sqrt(365))
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = float(100 - 100 / (1 + gain.iloc[-1] / loss.iloc[-1])) if loss.iloc[-1] > 0 else 100.0
    px, m = float(close.iloc[-1]), float(ma.iloc[-1])
    above = px > m
    # how many days since the signal last flipped
    sig = (close > ma).astype(int)
    flips = sig.ne(sig.shift()).cumsum()
    days_in_state = int((flips == flips.iloc[-1]).sum())
    return {
        "as_of": str(close.index[-1].date()), "price": round(px, 4), "ma50": round(m, 4),
        "pct_vs_ma50": round(100 * (px / m - 1), 1), "signal": "IN (uptrend)" if above else "OUT (no uptrend)",
        "days_in_this_state": days_in_state,
        "ret_7d_pct": round(100 * (px / float(close.iloc[-8]) - 1), 1),
        "ret_30d_pct": round(100 * (px / float(close.iloc[-31]) - 1), 1),
        "volatility_pct": round(100 * vol, 1), "rsi14": round(rsi, 1),
        "size_of_slot_pct": round(100 * min(1.0, TARGET_VOL / vol), 0) if above else 0,
    }


def fear_greed():
    try:
        d = json.loads(get("https://api.alternative.me/fng/?limit=30"))["data"]
        vals = [int(x["value"]) for x in d]
        return {"today": vals[0], "label": d[0]["value_classification"],
                "avg_7d": round(sum(vals[:7]) / 7, 1), "avg_30d": round(sum(vals) / len(vals), 1),
                "source": "alternative.me Crypto Fear & Greed Index"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"unavailable ({e.__class__.__name__})"}


def tone(title):
    t = title.lower()
    p = sum(w in t for w in POS)
    n = sum(w in t for w in NEG)
    return "+" if p > n else "-" if n > p else "0"


def news(symbol, words, limit=10):
    items, errors = [], []
    q = urllib.parse.quote(f"{words} when:2d")
    try:
        root = ET.fromstring(get(f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"))
        for it in root.findall(".//item"):
            title = (it.findtext("title") or "").strip()
            src = it.findtext("source") or ""
            try:
                when = parsedate_to_datetime(it.findtext("pubDate")).astimezone(timezone.utc)
            except Exception:  # noqa: BLE001
                when = None
            items.append({"title": title, "source": src, "time_utc": when.strftime("%Y-%m-%d %H:%M") if when else "",
                          "via": "Google News"})
    except Exception as e:  # noqa: BLE001
        errors.append(f"Google News unavailable ({e.__class__.__name__})")
    try:
        import yfinance as yf
        for n in (yf.Ticker(COINS[symbol][0]).news or [])[:limit]:
            c = n.get("content", n)
            title = c.get("title", "")
            if title:
                items.append({"title": title, "source": (c.get("provider") or {}).get("displayName", "Yahoo"),
                              "time_utc": str(c.get("pubDate", ""))[:16].replace("T", " "), "via": "Yahoo"})
    except Exception:  # noqa: BLE001
        errors.append("Yahoo news unavailable")
    seen, uniq = set(), []
    for i in sorted(items, key=lambda x: x["time_utc"], reverse=True):
        k = i["title"].lower()[:60]
        if k not in seen:
            seen.add(k); uniq.append(i)
    uniq = uniq[:limit]
    for i in uniq:
        i["tone"] = tone(i["title"])
        i["event"] = [w.strip() for w in EVENT_WORDS if w in i["title"].lower() + " "]
    t = [i["tone"] for i in uniq]
    return {"headlines": uniq, "tone_count": {"+": t.count("+"), "-": t.count("-"), "0": t.count("0")},
            "errors": errors}


def narrative():
    try:
        d = json.loads(get("https://api.coingecko.com/api/v3/search/trending"))
        coins = [{"symbol": c["item"]["symbol"], "name": c["item"]["name"],
                  "chg_24h_pct": round((c["item"].get("data") or {}).get("price_change_percentage_24h", {}).get("usd", 0) or 0, 1)}
                 for c in d.get("coins", [])[:10]]
        cats = [{"name": c.get("name"), "chg_24h_pct": round(((c.get("data") or {}).get("market_cap_change_percentage_24h") or {}).get("usd", 0) or 0, 1)}
                for c in d.get("categories", [])[:6]]
        return {"trending_coins": coins, "trending_categories": cats, "source": "CoinGecko trending (searches)"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"unavailable ({e.__class__.__name__})"}


def flags(s, fg, nw, sym, nar):
    out = []
    if "error" in s:
        return ["NO PRICE DATA: do not trade on a missing signal."]
    if s["signal"].startswith("OUT"):
        out.append("STRATEGY OUT: price is below its 50-day average. The rule says no new long.")
    else:
        if s["pct_vs_ma50"] > 15:
            out.append(f"EXTENDED: {s['pct_vs_ma50']}% above the 50-day average; a pullback to the average would be a large loss from here.")
        if s["days_in_this_state"] <= 3:
            out.append("FRESH SIGNAL: the uptrend signal is only a few days old; fresh signals flip back often.")
    if s["rsi14"] >= 75:
        out.append(f"RSI {s['rsi14']}: very stretched to the upside.")
    if s["rsi14"] <= 25:
        out.append(f"RSI {s['rsi14']}: very stretched to the downside.")
    if "today" in fg:
        if fg["today"] <= 20:
            out.append(f"EXTREME FEAR ({fg['today']}): crowd is scared. Historically mixed: bottoms form here, and so do crashes.")
        elif fg["today"] >= 80:
            out.append(f"EXTREME GREED ({fg['today']}): crowd is euphoric; late-buyer risk is high.")
    ev = sorted({w for h in nw["headlines"] for w in h["event"]})
    if ev:
        out.append("EVENT WORDS in headlines: " + ", ".join(ev) + ". Read those headlines before trading.")
    tc = nw["tone_count"]
    if tc["-"] >= max(3, 2 * tc["+"]):
        out.append(f"NEGATIVE NEWS FLOW: {tc['-']} negative vs {tc['+']} positive headlines (rough keyword count).")
    if "trending_coins" in nar and sym in [c["symbol"].upper() for c in nar["trending_coins"]]:
        out.append(f"{sym} is trending on CoinGecko: attention is high (can mean late buyers).")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--coins", nargs="+", default=["BTC", "ETH"], type=str.upper)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--paper", action="store_true", help="accepted for convenience: this script never trades")
    ap.add_argument("--loop", action="store_true", help="repeat every hour")
    a = ap.parse_args(argv)
    bad = [c for c in a.coins if c not in COINS]
    if bad:
        sys.exit(f"Not supported: {', '.join(bad)}. Supported: {', '.join(COINS)}")
    if not a.loop:
        return check(a)
    try:
        while True:
            try:
                check(a)
            except (SystemExit, Exception) as e:  # noqa: BLE001
                print(f"Check failed: {e}")
            print("Next check in one hour. Ctrl+C stops it.", flush=True)
            time.sleep(3600)
    except KeyboardInterrupt:
        print("Stopped.")


def check(a):
    fg, nar = fear_greed(), narrative()
    report = {"checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), "fear_greed": fg,
              "narrative": nar, "coins": {}}
    for sym in a.coins:
        s = strategy(COINS[sym][0])
        nw = news(sym, COINS[sym][1])
        report["coins"][sym] = {"strategy": s, "news": nw, "flags": flags(s, fg, nw, sym, nar)}

    print(f"PRE-TRADE CHECK  {report['checked_utc']} UTC  (education only, never places orders)")
    if "today" in fg:
        print(f"\nSENTIMENT  Fear & Greed {fg['today']} ({fg['label']}), 7-day avg {fg['avg_7d']}, 30-day avg {fg['avg_30d']}")
    else:
        print(f"\nSENTIMENT  Fear & Greed {fg.get('error')}")
    if "trending_coins" in nar:
        print("NARRATIVE  trending coins: " + ", ".join(f"{c['symbol']} ({c['chg_24h_pct']:+}%)" for c in nar["trending_coins"]))
        if nar["trending_categories"]:
            print("           trending sectors: " + ", ".join(f"{c['name']} ({c['chg_24h_pct']:+}%)" for c in nar["trending_categories"]))
    else:
        print(f"NARRATIVE  {nar.get('error')}")
    for sym, r in report["coins"].items():
        s = r["strategy"]
        print(f"\n=== {sym} " + "=" * 60)
        if "error" in s:
            print("STRATEGY  " + s["error"])
        else:
            print(f"STRATEGY  {s['signal']} for {s['days_in_this_state']} days | price {s['price']:,} vs 50-day avg {s['ma50']:,} "
                  f"({s['pct_vs_ma50']:+}%) | 7d {s['ret_7d_pct']:+}% 30d {s['ret_30d_pct']:+}% | vol {s['volatility_pct']}% "
                  f"| RSI {s['rsi14']} | size: {s['size_of_slot_pct']:.0f}% of this coin's slot  (data {s['as_of']})")
        tc = r["news"]["tone_count"]
        print(f"NEWS      last 2 days, {len(r['news']['headlines'])} headlines, tone +{tc['+']} / -{tc['-']} / ={tc['0']} (rough keyword count)")
        for h in r["news"]["headlines"]:
            ev = f"  [event: {', '.join(h['event'])}]" if h["event"] else ""
            print(f"  {h['time_utc']}  ({h['tone']})  {h['title'][:110]}{ev}")
        for e in r["news"]["errors"]:
            print(f"  note: {e}")
        print("FLAGS     " + ("\n          ".join(r["flags"]) if r["flags"] else "none"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT}")
    if a.json:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
