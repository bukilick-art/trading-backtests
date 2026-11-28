"""Long-only spot-style grid with regime filter, breakdown stop and re-centering.
5m bars. Levels below center spaced by `step` (fraction). Each level: buy limit at L_k, sell limit at L_k*(1+step).
Conservative fills: a level bought in a bar can't sell in the same bar. Orders refreshed on bar close."""
import numpy as np, pandas as pd, itertools, sys
from numba import njit
from engine import load, features

SYMS = ["BTC", "ETH", "SOL"]
SPLIT = pd.Timestamp("2025-11-28")


@njit(cache=True)
def gsim(o, h, l, c, er1h, nlev, step, useReg, erMax, stopSteps, cool, fee, start, stop_i):
    eq0 = 10000.0; cash = eq0; peak = eq0; mdd = 0.0
    held = np.zeros(nlev); qty = np.zeros(nlev)   # held[k]=1 if level k holds coins
    lev = np.zeros(nlev); active = False; center = 0.0; coolUntil = -1
    nround = 0; nstops = 0; notional = eq0 / nlev
    for i in range(start, stop_i):
        if active:
            boughtNow = np.zeros(nlev)
            # buys
            for k in range(nlev):
                if held[k] == 0 and l[i] <= lev[k]:
                    px = min(o[i], lev[k]); q = notional / px
                    if cash >= q * px * (1 + fee):
                        cash -= q * px * (1 + fee); held[k] = 1; qty[k] = q; boughtNow[k] = 1
            # sells
            for k in range(nlev):
                if held[k] == 1 and boughtNow[k] == 0:
                    tgt = lev[k] * (1 + step)
                    if h[i] >= tgt:
                        px = max(o[i], tgt); cash += qty[k] * px * (1 - fee); held[k] = 0; qty[k] = 0.0; nround += 1
        pos = 0.0
        for k in range(nlev):
            pos += qty[k]
        eq = cash + pos * c[i]
        if eq > peak: peak = eq
        dd = (peak - eq) / peak
        if dd > mdd: mdd = dd
        # bar-close logic
        if active:
            low_bound = lev[nlev - 1] * (1 - step * stopSteps)
            if stopSteps > 0 and c[i] < low_bound:
                # breakdown: sell everything at next open (approx: this close)
                for k in range(nlev):
                    if held[k] == 1:
                        cash += qty[k] * c[i] * (1 - fee); held[k] = 0; qty[k] = 0.0
                active = False; nstops += 1; coolUntil = i + cool
                continue
            if pos == 0.0 and c[i] > center * (1 + step):
                active = False   # re-center (trailing up)
        if not active and i > coolUntil:
            if (not useReg) or er1h[i] <= erMax:
                center = c[i]; active = True
                notional = (cash) / nlev
                for k in range(nlev):
                    lev[k] = center * (1 - step * (k + 1))
    pos = 0.0
    for k in range(nlev):
        pos += qty[k]
    eq = cash + pos * c[stop_i - 1]
    return eq / eq0 - 1.0, mdd, nround, nstops


def er_htf(df, n=20, tf="1h"):
    hc = df.c.resample(tf, label="left", closed="left").last().dropna()
    ch = (hc - hc.shift(n)).abs(); no = hc.diff().abs().rolling(n).sum()
    er = (ch / no).shift(1)            # last CLOSED htf bar
    return er.reindex(df.index, method="ffill").fillna(1.0).to_numpy()


if __name__ == "__main__":
    fee = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0005
    data = {}
    for s in SYMS:
        df = load(s, "5min"); sp = int(np.searchsorted(df.index, SPLIT))
        data[s] = (df.o.to_numpy(float), df.h.to_numpy(float), df.l.to_numpy(float), df.c.to_numpy(float),
                   {tf: er_htf(df, 20, tf) for tf in ("1h", "4h")}, sp, len(df))
    G = dict(nlev=[5, 8, 12, 20], step=[0.004, 0.006, 0.01, 0.015, 0.02], reg=["off", "1h", "4h"], erMax=[0.2, 0.3],
             stopSteps=[0, 1, 3], cool=[0, 288])
    rows = []
    for combo in itertools.product(*G.values()):
        p = dict(zip(G, combo))
        if p["reg"] == "off" and p["erMax"] != 0.2: continue
        r = dict(p)
        for s in SYMS:
            o, h, l, c, er, sp, n = data[s]; e = er["1h" if p["reg"] == "off" else p["reg"]]
            for tag, a, b in (("tr", 300, sp), ("te", sp, n)):
                x = gsim(o, h, l, c, e, p["nlev"], p["step"], p["reg"] != "off", p["erMax"], p["stopSteps"], p["cool"], fee, a, b)
                r[f"{s}_{tag}_ret"], r[f"{s}_{tag}_dd"], r[f"{s}_{tag}_n"], r[f"{s}_{tag}_stops"] = x
            r[f"{s}_bh_tr"] = c[sp - 1] / c[300] - 1; r[f"{s}_bh_te"] = c[n - 1] / c[sp] - 1
        rows.append(r)
    pd.DataFrame(rows).to_pickle(f"grid_{fee}.pkl"); print("rows", len(rows))
