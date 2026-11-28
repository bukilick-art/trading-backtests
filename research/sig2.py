"""New entry families on 5m + generic trade simulator. All signals use closed bars only."""
import numpy as np, pandas as pd, itertools, random, sys
from numba import njit
from engine import load, features, percentrank, ema

SYMS = ["BTC", "ETH", "SOL"]
SPLIT = pd.Timestamp("2025-11-28")


@njit(cache=True)
def sim(o, h, l, c, atr, sig, sd, day, tpR, beR, trail, maxBars, fee, slip, start, stop_i):
    eq = 10000.0; peak = eq; mdd = 0.0
    pos = 0; qty = 0.0; ent = 0.0; stp = 0.0; tp = 0.0; rd = 0.0; be = False; ebar = 0
    pend = 0; prd = 0.0; exitNext = False
    gp = 0.0; gl = 0.0; ntr = 0; nwin = 0; dayEq = eq; curDay = -1; streak = 0; coolUntil = -1
    for i in range(start, stop_i):
        if day[i] != curDay:
            curDay = day[i]; dayEq = eq
        if exitNext and pos != 0:
            px = o[i] * (1 - slip * pos); pnl = pos * qty * (px - ent) - fee * qty * px
            eq += pnl; ntr += 1
            if pnl > 0: gp += pnl; nwin += 1; streak = 0
            else: gl -= pnl; streak += 1
            pos = 0
        exitNext = False
        if pend != 0 and pos == 0:
            px = o[i] * (1 + slip * pend); pos = pend; ent = px; rd = prd
            qty = min(eq * 0.005 / rd, eq * 3.0 / px)
            stp = ent - pos * rd; tp = ent + pos * rd * tpR; be = False; ebar = i
            eq -= fee * qty * px
        pend = 0
        if pos != 0:
            hit = False; px = 0.0; istp = True
            if pos > 0:
                if o[i] <= stp: hit = True; px = o[i]
                elif l[i] <= stp: hit = True; px = stp
                elif h[i] >= tp: hit = True; px = tp; istp = False
            else:
                if o[i] >= stp: hit = True; px = o[i]
                elif h[i] >= stp: hit = True; px = stp
                elif l[i] <= tp: hit = True; px = tp; istp = False
            if hit:
                if istp: px = px * (1 - slip * pos)
                pnl = pos * qty * (px - ent) - fee * qty * px
                eq += pnl; ntr += 1
                if pnl > 0: gp += pnl; nwin += 1; streak = 0
                else: gl -= pnl; streak += 1
                pos = 0
                if streak >= 3: coolUntil = i + 30; streak = 0
        mtm = eq + (pos * qty * (c[i] - ent) if pos != 0 else 0.0)
        if mtm > peak: peak = mtm
        dd = (peak - mtm) / peak
        if dd > mdd: mdd = dd
        if pos != 0:
            if pos > 0:
                if (not be) and h[i] - ent >= rd * beR: stp = max(stp, ent + atr[i] * 0.1); be = True
                if be and trail > 0: stp = max(stp, c[i] - atr[i] * trail)
            else:
                if (not be) and ent - l[i] >= rd * beR: stp = min(stp, ent - atr[i] * 0.1); be = True
                if be and trail > 0: stp = min(stp, c[i] + atr[i] * trail)
            if maxBars > 0 and i - ebar >= maxBars: exitNext = True
            continue
        if i <= coolUntil or (eq - dayEq) / dayEq * 100 <= -2.0: continue
        if sig[i] != 0 and sd[i] > 0:
            pend = sig[i]; prd = sd[i]
    if pos != 0:
        px = c[stop_i - 1]; pnl = pos * qty * (px - ent) - fee * qty * px; eq += pnl; ntr += 1
        if pnl > 0: gp += pnl; nwin += 1
        else: gl -= pnl
    return eq / 10000.0 - 1.0, mdd, (gp / gl if gl > 0 else 99.0), ntr, nwin


class Data:
    def __init__(self, sym):
        df = load(sym, "5min"); self.df = df
        self.f = {htf: features(df, htf) for htf in ["1h", "4h", "1D"]}
        f = self.f["1h"]
        self.o, self.h, self.l, self.c, self.v, self.atr, self.day = f["o"], f["h"], f["l"], f["c"], f["v"], f["atr"], f["day"]
        self.atrpct = f["atrpct"]; self.er = f["er"]
        s = pd.Series(self.c); m = s.rolling(20).mean(); sdv = s.rolling(20).std(ddof=0)
        self.bbw = (4 * sdv / m).to_numpy(); self.bbrank = {k: percentrank(np.nan_to_num(self.bbw, nan=1.0), k) for k in (100, 288)}
        self.volsma = pd.Series(self.v).rolling(20).mean().to_numpy()
        self.hh = {}; self.ll = {}
        self.sp = int(np.searchsorted(df.index, SPLIT)); self.n = len(df)
        idx = df.index.tz_localize("UTC")
        self.local = {"LON": idx.tz_convert("Europe/London"), "NY": idx.tz_convert("America/New_York")}

    def donch(self, n):
        if n not in self.hh:
            self.hh[n] = pd.Series(self.h).rolling(n).max().shift(1).to_numpy()
            self.ll[n] = pd.Series(self.l).rolling(n).min().shift(1).to_numpy()
        return self.hh[n], self.ll[n]

    def htfdir(self, htf):
        if htf == "none":
            return np.ones(self.n, bool), np.ones(self.n, bool)
        f = self.f[htf]
        return (f["hC"] > f["hE"]) & (f["hS"] > 0), (f["hC"] < f["hE"]) & (f["hS"] < 0)


def regime_ok(D, p):
    if not p.get("volReg", False):
        return np.ones(D.n, bool)
    return (D.atrpct >= 10) & (D.atrpct <= 90)


def sig_squeeze(D, p):
    hh, ll = D.donch(p["donch"]); bull, bear = D.htfdir(p["htf"])
    sq = pd.Series(D.bbrank[p["rankLook"]] <= p["sqPct"]).rolling(6).max().to_numpy() > 0
    vol = D.v > p["volMult"] * D.volsma
    ok = sq & vol & regime_ok(D, p)
    L = ok & (D.c > hh) & bull; S = ok & (D.c < ll) & bear
    sig = np.where(L, 1, np.where(S, -1, 0)).astype(np.int64)
    if p["stopType"] == "box":
        sd = np.where(L, D.c - ll, np.where(S, hh - D.c, 0.0))
    else:
        sd = p["stopATR"] * D.atr
    return sig, np.maximum(np.nan_to_num(sd), D.c * p["minStop"] / 100)


def sig_orb(D, p):
    sig = np.zeros(D.n, np.int64); sd = np.zeros(D.n)
    bull, bear = D.htfdir(p["htf"]); reg = regime_ok(D, p)
    vol = D.v > p["volMult"] * D.volsma
    for sess in (["LON", "NY"] if p["sess"] == "both" else [p["sess"]]):
        loc = D.local[sess]; mod = (loc.hour * 60 + loc.minute).to_numpy()
        t0 = 8 * 60 if sess == "LON" else 9 * 60 + 30
        key = pd.Series(loc.date)
        inR = (mod >= t0) & (mod < t0 + p["orMin"])
        win = (mod >= t0 + p["orMin"]) & (mod < t0 + p["orMin"] + p["winH"] * 60)
        rh = pd.Series(np.where(inR, D.h, -np.inf)).groupby(key).transform("max").to_numpy()
        rl = pd.Series(np.where(inR, D.l, np.inf)).groupby(key).transform("min").to_numpy()
        L = win & (D.c > rh) & bull & vol & reg; S = win & (D.c < rl) & bear & vol & reg
        b = L | S
        first = (pd.Series(b.astype(int)).groupby(key).cumsum().to_numpy() == 1) & b
        L &= first; S &= first
        mid = (rh + rl) / 2
        if p["stopType"] == "opp":
            d = np.where(L, D.c - rl, np.where(S, rh - D.c, 0.0))
        else:
            d = np.where(L, D.c - mid, np.where(S, mid - D.c, 0.0))
        sig = np.where(L, 1, np.where(S, -1, sig)); sd = np.where(L | S, d, sd)
    return sig, np.maximum(np.nan_to_num(sd, posinf=0, neginf=0), D.c * p["minStop"] / 100)


def sig_trend(D, p):
    hh, ll = D.donch(p["donch"]); bull, bear = D.htfdir(p["htf"])
    ok = (D.er >= p["erMin"]) & regime_ok(D, p)
    L = ok & (D.c > hh) & bull; S = ok & (D.c < ll) & bear
    sig = np.where(L, 1, np.where(S, -1, 0)).astype(np.int64)
    return sig, np.maximum(p["stopATR"] * D.atr, D.c * p["minStop"] / 100)


FAM = {
    "squeeze": (sig_squeeze, dict(donch=[12, 24, 48], rankLook=[100, 288], sqPct=[10., 20.], volMult=[1.0, 1.5, 2.0],
                                 htf=["none", "1h", "4h"], stopType=["box", "atr"], stopATR=[1.5, 2.5], minStop=[0.3, 0.6], volReg=[False, True]),
                dict(tpR=[1.5, 2.0, 3.0, 5.0], beR=[1.0, 99.0], trail=[0.0, 1.5, 3.0], maxBars=[0, 144])),
    "orb": (sig_orb, dict(sess=["LON", "NY", "both"], orMin=[15, 30, 60], winH=[2, 4], htf=["none", "4h"], volMult=[1.0, 1.5],
                          stopType=["opp", "mid"], minStop=[0.3, 0.6], volReg=[False, True]),
            dict(tpR=[1.0, 1.5, 2.0, 3.0], beR=[1.0, 99.0], trail=[0.0, 1.5, 3.0], maxBars=[0, 96])),
    "trend": (sig_trend, dict(donch=[48, 96, 288], htf=["4h", "1D"], erMin=[0.0, 0.3, 0.45], stopATR=[2.0, 3.0, 4.0], minStop=[0.5, 1.0], volReg=[False, True]),
              dict(tpR=[3.0, 5.0, 99.0], beR=[1.0, 2.0, 99.0], trail=[2.0, 3.0, 5.0], maxBars=[0, 288])),
}


def main(fam, nsig, nexit, fee, out, seed=1):
    random.seed(seed)
    fn, sg, eg = FAM[fam]
    sigc = list(itertools.product(*sg.values())); exc = list(itertools.product(*eg.values()))
    sigc = random.sample(sigc, min(nsig, len(sigc)))
    data = {s: Data(s) for s in SYMS}
    rows = []
    for sc in sigc:
        sp = dict(zip(sg, sc))
        sigs = {s: fn(data[s], sp) for s in SYMS}
        for ec in random.sample(exc, min(nexit, len(exc))):
            ep = dict(zip(eg, ec)); r = dict(fam=fam, **sp, **ep)
            for s in SYMS:
                D = data[s]; sig, sd = sigs[s]
                for tag, a, b in (("tr", 300, D.sp), ("te", D.sp, D.n)):
                    x = sim(D.o, D.h, D.l, D.c, D.atr, sig, sd, D.day, ep["tpR"], ep["beR"], ep["trail"], ep["maxBars"], fee, 0.0001, a, b)
                    r[f"{s}_{tag}_ret"], r[f"{s}_{tag}_dd"], r[f"{s}_{tag}_pf"], r[f"{s}_{tag}_n"] = x[0], x[1], x[2], x[3]
            rows.append(r)
    pd.DataFrame(rows).to_pickle(out); print("done", fam, len(rows), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5])
