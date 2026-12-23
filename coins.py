"""Builds the coin list used by the bot: Binance USDT perpetuals whose coin has a market cap above $50 million.

  python coins.py                   make or refresh trader/coins.json (public data, no key)
  python coins.py --paper --loop    keep running, refresh when the list is 30 days old (--paper changes nothing: no account is used)

Restart a running bot or dashboard after a refresh, they read the list when they start.

Market caps come from CoinGecko. A coin counts only if its CoinGecko price agrees with the futures price within 3%, because
different coins share ticker names. Left out: stablecoins, gold tokens, and contracts listed less than 60 days ago (the
rule needs 50 daily closes).
"""
import argparse, calendar, collections, json, pathlib, re, sys, time, urllib.request

MIN_CAP, MIN_AGE_DAYS, REFRESH_DAYS = 50e6, 60, 30
NOT_COINS = {"tether-gold", "pax-gold"}
FILE = pathlib.Path(__file__).resolve().parent / "trader" / "coins.json"


def fetch(url):
    for i in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            return json.loads(urllib.request.urlopen(req, timeout=25).read())
        except Exception as e:  # noqa: BLE001
            if i == 4:
                sys.exit(f"Data unavailable ({e}). The old coin list was kept.")
            time.sleep(10 * (i + 1))


def select(contracts, prices, caps, now):
    """[(symbol, market cap)] from largest to smallest."""
    names = collections.defaultdict(list)
    for c in caps:
        if c["current_price"] and c["market_cap"]:
            names[c["symbol"].upper()].append(c)
    out = []
    for s in contracts:
        if (s["status"], s["contractType"], s["quoteAsset"], s.get("underlyingType")) != ("TRADING", "PERPETUAL", "USDT", "COIN"):
            continue
        if now - s["onboardDate"] < MIN_AGE_DAYS * 86_400_000:
            continue
        m = re.match(r"^(1000000|1000|1M)?(.+)$", s["baseAsset"])                # 1000SHIB is a thousand SHIB
        price = prices[s["symbol"]] / {None: 1, "1M": 1e6}.get(m[1], float((m[1] or "1").replace("M", "")))
        hit = [c for c in names[m[2]] if abs(c["current_price"] / price - 1) < 0.03]
        if len(hit) != 1 or hit[0]["market_cap"] <= MIN_CAP or hit[0]["id"] in NOT_COINS:
            continue
        if abs(price - 1) < 0.02 and re.search(r"usd|dollar|dai", hit[0]["id"] + hit[0]["name"].lower()):
            continue
        out.append((s["symbol"], round(hit[0]["market_cap"])))
    return sorted(out, key=lambda x: -x[1])


def build():
    now = int(time.time() * 1000)
    info = fetch("https://fapi.binance.com/fapi/v1/exchangeInfo")["symbols"]
    prices = {r["symbol"]: float(r["price"]) for r in fetch("https://fapi.binance.com/fapi/v1/ticker/price")}
    caps, page = [], 1
    while True:
        rows = fetch(f"https://api.coingecko.com/api/v3/coins/markets?vs_currency=usd&order=market_cap_desc&per_page=250&page={page}")
        caps += rows
        if len(rows) < 250 or (rows[-1]["market_cap"] or 0) < MIN_CAP:
            break
        page += 1
        time.sleep(4)
    chosen = select(info, prices, caps, now)
    if len(chosen) < 20:
        sys.exit(f"Only {len(chosen)} coins found, which looks wrong. The old coin list was kept.")
    FILE.write_text(json.dumps({"date": time.strftime("%Y-%m-%d", time.gmtime()), "min_cap": MIN_CAP, "coins": dict(chosen)}, indent=1), encoding="utf-8")
    print(f"{len(chosen)} coins saved to {FILE}")


def age_days():
    try:
        made = time.strptime(json.loads(FILE.read_text(encoding="utf-8"))["date"], "%Y-%m-%d")
        return (time.time() - calendar.timegm(made)) / 86_400
    except (OSError, ValueError, KeyError):
        return float("inf")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Builds the coin list. Uses public data only.")
    ap.add_argument("--paper", action="store_true", help="accepted for convenience: no account is used")
    ap.add_argument("--loop", action="store_true", help=f"keep running, refresh when the list is {REFRESH_DAYS} days old")
    a = ap.parse_args(argv)
    if not a.loop:
        return build()
    print(f"Refreshing {FILE.name} every {REFRESH_DAYS} days. Ctrl+C stops it.", flush=True)
    try:
        while True:
            if age_days() >= REFRESH_DAYS:
                try:
                    build()
                except (SystemExit, Exception) as e:  # noqa: BLE001
                    print(f"Not refreshed: {e} Trying again in 6 hours.", flush=True)
            else:
                print(f"{time.strftime('%Y-%m-%d %H:%M')} list is {age_days():.0f} days old, no refresh needed", flush=True)
            time.sleep(6 * 3600)
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
