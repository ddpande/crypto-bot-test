"""Does trend long-only 2x get better with more coins? Binance USDT perpetuals, daily bars, small account.

Rule unchanged: long while the last daily close is above its 50-day average, otherwise flat. The account is split into N equal
slots (position = leverage x slot), a coin without a signal leaves its slot in cash.
  top N       coins chosen on the 1st of each month by dollar volume of the previous 30 days, from every contract that existed
              then, including delisted ones. Volume stands in for market cap, which has no free history
  K of 164    watch the top 164, hold at most K: a free slot goes to the largest coin (by volume) with a long signal, and it
              stays there until its signal ends or it drops out of the 164
  today list  coins.json, chosen and ranked with today's market cap. BIASED: these are the coins that survived and grew.
              "10 of today list" is the rule of futures_crypto.py --coins many
Costs per side: 0.07% BTC/ETH, 0.15% other coins (wider spreads). Real funding where downloaded, otherwise that day's median.
Fill at the daily open. Orders under the exchange minimum are not sent. Isolated margin, 1.5% maintenance.

Run: ..\\.venv\\Scripts\\python many_coins_backtest.py      Education only, not financial advice.
"""
import json, math
import numpy as np, pandas as pd
from many_data import DIR, symbols
from orb_futures_backtest import HERE

MA, SKIP = 50, {"USDCUSDT", "XAUTUSDT", "PAXGUSDT", "BUSDUSDT", "FDUSDUSDT", "USD1USDT", "TUSDUSDT", "RLUSDUSDT", "USDEUSDT", "DEFIUSDT", "BTCDOMUSDT"}
MIN = {"BTCUSDT": 50.0, "ETHUSDT": 20.0, "BCHUSDT": 20.0, "LTCUSDT": 20.0, "ETCUSDT": 20.0, "LINKUSDT": 20.0}


def load():
    a, b = symbols()
    other = json.loads((DIR / "other.json").read_text())
    names = [s for s in a + b + other if s not in SKIP and (DIR / f"{s}_1d.csv").exists()]
    raw, fund = {}, {}
    for s in names:
        d = pd.read_csv(DIR / f"{s}_1d.csv")
        if len(d) > 60:
            raw[s] = d.set_index(pd.to_datetime(d.t, unit="ms")).drop(columns="t")
            f = DIR / f"{s}_fund.csv"
            if f.exists():
                x = pd.read_csv(f)
                if len(x):
                    # the payment at 00:00 belongs to the day before
                    fund[s] = x.groupby((pd.to_datetime(x.t, unit="ms").dt.round("min") - pd.Timedelta(minutes=1)).dt.normalize()).r.sum()
    m = {k: pd.DataFrame({s: d[k] for s, d in raw.items()}).sort_index().astype(float) for k in ("o", "h", "l", "c", "usd")}
    f = pd.DataFrame(fund).reindex(index=m["c"].index)
    f = f.where(f.notna(), np.nan).apply(lambda c: c.fillna(f.median(axis=1)))
    rest = m["c"].columns.difference(f.columns)
    f = pd.concat([f, pd.DataFrame({s: f.median(axis=1) for s in rest})], axis=1)
    m["fund"] = f[m["c"].columns].fillna(0)
    return m, [s for s in a if s in raw], b


def top(m, n):
    """Membership matrix, decided on the first day of each month from earlier days only."""
    vol = m["usd"].rolling(30, min_periods=30).mean().shift(1).where(m["c"].rolling(60).count().shift(1) >= 60)
    first = ~pd.Series(vol.index.to_period("M"), index=vol.index).duplicated()
    r = vol.rank(axis=1, ascending=False)
    return (r <= n).where(first, axis=0).astype(float).ffill().fillna(0) > 0


def direction(c, member, side="long"):
    """+1 long, -1 short, 0 flat, decided by the close of the day before. `side`: long, short, or both."""
    ma = c.rolling(MA).mean()
    up, down = c > ma, c < ma
    s = (up * 1.0 if side != "short" else up * 0.0) - (down * 1.0 if side != "long" else down * 0.0)
    return s.shift(1).fillna(0) * member


def slots(m, member, k, order=None, side="long"):
    """`order`: fixed ranking, best first. Otherwise by dollar volume of the previous 30 days."""
    c = m["c"]
    sig = direction(c, member, side).values != 0
    size = m["usd"].rolling(30, min_periods=30).mean().shift(1).fillna(0).values
    if order:
        rank = {s: -i for i, s in enumerate(order)}
        size = np.tile([rank.get(s, -1e9) for s in c.columns], (len(c), 1))
    out, held = np.zeros_like(sig), np.zeros(sig.shape[1], bool)
    for i in range(len(sig)):
        held &= sig[i]
        free = k - held.sum()
        if free > 0:
            cand = np.flatnonzero(sig[i] & ~held)
            held[cand[np.argsort(-size[i, cand])][:free]] = True
        out[i] = held
    return pd.DataFrame(out, index=member.index, columns=member.columns)


def simulate(m, member, n, lev, capital, start, other_cost=0.0015, side="long"):
    """`n`: number of slots, one number or one per day."""
    c = m["c"]
    sig = direction(c, member, side)
    cols = sig.columns[(sig.loc[start:] != 0).any()]
    o, l, cl, fu, s = (x[cols].loc[start:].values for x in (m["o"], m["l"], c, m["fund"], sig))
    h = l if side == "long" else m["h"][cols].loc[start:].values
    least = np.array([MIN.get(k, 5.0) for k in cols])
    cost = np.array([0.0007 if k in ("BTCUSDT", "ETHUSDT") else other_cost for k in cols])
    n = pd.Series(n, index=c.index).loc[start:].values
    btc = np.array([k == "BTCUSDT" for k in cols], bool)
    eq, q, path, liq, skipped, want_n = capital, np.zeros(len(cols)), [], 0, 0, 0
    for i in range(len(o)):
        px = o[i]
        live = np.isfinite(px)
        on = live & (s[i] != 0)
        tgt = np.where(on, s[i] * lev * eq / n[i], 0.0)
        tgt = np.where(btc & live, np.sign(tgt) * np.floor(np.abs(tgt) / np.where(live, px, 1) / 0.001) * 0.001 * np.where(live, px, 1), tgt)
        have = np.where(live, q * np.where(live, px, 0), 0)
        want_n += on.sum()
        small = np.abs(tgt - have) < least
        new = np.where(on, np.where(small, have, tgt), 0)
        skipped += (on & (new == 0)).sum()
        eq -= (np.abs(new - have) * cost).sum()
        nxt = np.where(np.isfinite(o[i + 1]), o[i + 1], cl[i]) if i + 1 < len(o) else cl[i]
        nxt = np.where(np.isfinite(nxt), nxt, px)
        ret = np.where(live, nxt / np.where(live, px, 1) - 1, 0)
        low = np.where(live, l[i] / np.where(live, px, 1) - 1, 0)
        high = np.where(live, h[i] / np.where(live, px, 1) - 1, 0)
        dead = (new > 0) & (low <= -(1 / lev - 0.015)) | (new < 0) & (high >= 1 / lev - 0.015)
        pnl = np.where(dead, -np.abs(new) / lev, np.maximum(new * (ret - fu[i]), -np.abs(new) / lev))
        liq += dead.sum()
        q = np.where(dead | ~live, 0, np.where(live, new / np.where(live, px, 1), 0))
        eq = max(eq + pnl.sum(), 0)
        path.append(eq)
    e = pd.Series(path, index=c.loc[start:].index)
    r = e / e.shift(1).fillna(capital) - 1
    return {"profit $": e.iloc[-1] - capital, "worst drop %": 100 * (e / e.cummax().clip(lower=capital) - 1).min(),
            "Sharpe": r.mean() / r.std() * math.sqrt(365) if r.std() > 0 else 0.0, "liquidations": liq, "signals too small %": 100 * skipped / max(want_n, 1)}, e


def main():
    m, today, delisted = load()
    cols = m["c"].columns
    print(f"{len(cols)} contracts, {sum(s in cols for s in delisted)} of them delisted; {sum(s in m['fund'] for s in today)} of {len(today)} current coins with data")
    big = lambda names: pd.DataFrame(np.tile([s in names for s in cols], (len(m["c"]), 1)), index=m["c"].index, columns=cols)
    uni = {"BTC+ETH": (big({"BTCUSDT", "ETHUSDT"}), 2), **{f"top {n}": (top(m, n), n) for n in (5, 10, 20, 50, 100, 164)},
           **{f"{k} of 164": (slots(m, top(m, 164), k), k) for k in (10, 20)},
           "today list (biased)": (big(set(today)), len(today)), "10 of today list (biased)": (slots(m, big(set(today)), 10, today), 10)}
    rows, curves = [], {}
    for name, (mem, n) in uni.items():
        for lev in (2, 1):
            row = {"coins": name, "lev": lev}
            for cap, tag in ((500, "$500"), (100_000, "$100k")):
                for lab, start in (("2020-08", "2020-08-01"), ("2024", "2024-01-01")):
                    if tag == "$100k" and lab == "2024":
                        continue
                    x, e = simulate(m, mem, n, lev, cap, start)
                    if tag == "$500":
                        row.update({f"{k} {lab}+": v for k, v in x.items()})
                        curves[name, lev, lab] = e
                    else:
                        row["Sharpe if size did not matter"] = x["Sharpe"]
            rows.append(row)
    t = pd.DataFrame(rows).set_index(["coins", "lev"]).sort_index(level="lev", ascending=False, sort_remaining=False)
    t.round(2).to_csv(HERE / "many_coins_results.csv")
    pd.set_option("display.width", 260, "display.max_columns", 30)
    print(t.round(2).T.to_string())
    yr = pd.DataFrame({k: 100 * (curves[k, 2, "2020-08"].groupby(curves[k, 2, "2020-08"].index.year).last().pipe(lambda e: e / e.shift(1).fillna(500) - 1)) for k in uni}).round(0)
    print("return % by year at 2x:\n" + yr.to_string())


if __name__ == "__main__":
    main()
