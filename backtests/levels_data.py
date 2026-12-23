"""Data for strategy_levels_backtest.py. Downloads once, then reads the cached CSV files."""
import pathlib
import pandas as pd
from orb_futures_backtest import CACHE, get

START, END = "2006-01-01", "2026-12-22"          # END is exclusive
UNIVERSE = ("XLB XLE XLF XLI XLK XLP XLU XLV XLY IYR SMH IBB XRT KRE XME ITB IYT "
            "EWJ EWZ EWG EWU EWH EWA EWC FXI EEM").split()
ASSETS = "SPY EFA IEF GLD DBC".split()
FACTORS = "MTUM QUAL VLUE USMV SIZE".split()
PAIRS = [("KO", "PEP"), ("XOM", "CVX"), ("V", "MA"), ("HD", "LOW"), ("EWA", "EWC"), ("GLD", "SLV")]
INDEXES = ["^IRX", "^VIX", "^VIX3M"]
TICKERS = sorted(set(UNIVERSE + ASSETS + FACTORS + [t for p in PAIRS for t in p] + ["SVXY"]))


def load_daily():
    f = CACHE / f"levels_prices_{END}.csv"
    if not f.exists():
        import yfinance as yf
        d = yf.download(TICKERS + INDEXES, start=START, end=END, auto_adjust=True, progress=False)["Close"]
        d[d["SPY"].notna()].to_csv(f)
    d = pd.read_csv(f, index_col=0, parse_dates=True)
    rf = (d["^IRX"].ffill() / 100 / 252).fillna(0)          # 13-week T-bill yield, per trading day
    return d[TICKERS], rf, d["^VIX"], d["^VIX3M"]


def load_carry(sym):
    """Daily spot close, perpetual close and summed funding (UTC days)."""
    f = CACHE / f"levels_spot_{sym}_{END}.csv"
    if not f.exists():
        t, end = (int(pd.Timestamp(x, tz="UTC").timestamp() * 1000) for x in ("2020-01-01", END))
        rows = []
        while t < end:
            d = get(f"https://data-api.binance.vision/api/v3/klines?symbol={sym}&interval=1d&startTime={t}&endTime={end-1}&limit=1000")
            if not d:
                break
            rows += [(r[0], r[4]) for r in d]
            t = int(d[-1][0]) + 1
        pd.DataFrame(rows, columns=["t", "spot"]).to_csv(f, index=False)
    s = pd.read_csv(f)
    spot = pd.Series(s.spot.astype(float).values, index=pd.to_datetime(s.t, unit="ms"))
    from orb_futures_backtest import load
    k, fr = load(sym)
    k.index, fr.index = k.index.tz_localize(None), fr.index.tz_localize(None)
    # the 00:00 payment belongs to whoever held through the previous day
    fund = fr.groupby((fr.index - pd.Timedelta(minutes=1)).normalize()).sum()
    return pd.DataFrame({"spot": spot, "perp": k.c.resample("1D").last(), "fund": fund}).dropna()


if __name__ == "__main__":
    px, rf, vix, v3 = load_daily()
    print(px.index[0], px.index[-1], len(px))
    r = px.pct_change(fill_method=None)
    print(pd.DataFrame({"first": px.apply(lambda s: s.first_valid_index()), "gaps": px.apply(lambda s: s.loc[s.first_valid_index():].isna().sum()),
                        "min%": 100 * r.min(), "max%": 100 * r.max()}).round(1).to_string())
    print("rf", rf.isna().sum(), "vix", vix.first_valid_index(), vix.isna().sum(), "vix3m", v3.first_valid_index(), v3.isna().sum())
    for s in ("BTCUSDT", "ETHUSDT"):
        c = load_carry(s)
        print(s, c.index[0], c.index[-1], len(c), "basis% min/max", (100 * (c.perp / c.spot - 1)).agg(["min", "max"]).round(2).tolist(), "fund/yr%", round(100 * c.fund.mean() * 365, 1))
