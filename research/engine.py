"""Bar-by-bar replica of the ARS Pine strategy (non-repainting semantics).
Signal on bar i close -> market fill at open of i+1. Stop/TP active from i+1.
If stop and TP both inside one bar -> stop assumed first (conservative)."""
import numpy as np, pandas as pd
from numba import njit

import os
DATA = os.environ.get("ARS_DATA", os.path.join(os.path.dirname(__file__), "data"))


def load(sym, tf):
    df = pd.read_csv(f"{DATA}/{sym}5.csv" if tf == "5min" else f"{DATA}/{sym}.csv")
    df.index = pd.to_datetime(df.t, unit="s")
    df = df[["o", "h", "l", "c", "v"]]
    if tf not in ("15min", "5min"):
        df = df.resample(tf, label="left", closed="left").agg(
            {"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"}).dropna()
    return df


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().values


def rma(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().values


@njit(cache=True)
def percentrank(x, n):
    out = np.full(len(x), np.nan)
    for i in range(n, len(x)):
        c = 0
        for j in range(i - n, i):
            if x[j] <= x[i]:
                c += 1
        out[i] = 100.0 * c / n
    return out


def features(df, htf, htf_len=50):
    o, h, l, c, v = (df[k].to_numpy(dtype=np.float64, copy=True) for k in "ohlcv")
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    atr = rma(tr, 14)
    up = h - np.r_[h[0], h[:-1]]; dn = np.r_[l[0], l[:-1]] - l
    pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    trs = rma(tr, 14)
    dip = 100 * rma(pdm, 14) / trs; dim = 100 * rma(mdm, 14) / trs
    dx = 100 * abs(dip - dim) / np.maximum(dip + dim, 1e-12)
    adx = rma(dx, 14)
    d = np.nan_to_num(pd.Series(c).diff().values)
    rs = rma(np.maximum(d, 0), 7) / np.maximum(rma(np.maximum(-d, 0), 7), 1e-12)
    rsi = 100 - 100 / (1 + rs)
    s = pd.Series(c)
    bbm = s.rolling(20).mean().values; sd = s.rolling(20).std(ddof=0).values
    er_ch = abs(s - s.shift(20)).values; er_no = s.diff().abs().rolling(20).sum().values
    er = np.where(er_no > 0, er_ch / er_no, 0.0)
    # HTF: value of last CLOSED htf bar, known from the start of the current htf bar
    hd = df.resample(htf, label="left", closed="left").agg({"c": "last"}).dropna()
    he = pd.Series(ema(hd.c.values, htf_len), index=hd.index)
    hslope = he - he.shift(3)
    hb = pd.DataFrame({"e": he.shift(1), "c": hd.c.shift(1), "s": hslope.shift(1)})
    hb = hb.reindex(df.index, method="ffill")
    return dict(o=o, h=h, l=l, c=c, v=v, atr=atr, adx=adx, dip=dip, dim=dim, rsi=rsi,
                eF=ema(c, 9), eS=ema(c, 21), eB=ema(c, 100), bbU=bbm + 2 * sd, bbL=bbm - 2 * sd,
                er=er, atrpct=percentrank(atr / c, 200), volsma=pd.Series(v).rolling(20).mean().values,
                hE=hb.e.values, hC=hb.c.values, hS=hb.s.values,
                day=((df.index - pd.Timestamp("1970-01-01")).days).to_numpy(dtype=np.int64))


@njit(cache=True)
def run(o, h, l, c, v, atr, adx, dip, dim, rsi, eF, eS, eB, bbU, bbL, er, atrpct, volsma, hE, hC, hS, day,
        useTrend, useRange, erT, erR, adxT, volHi, volLo, volFilt,
        slT, tpT, slR, tpR, beR, trail, minStop, maxBars, htfExit,
        riskPct, maxLev, fee, slip, dailyLoss, streakN, coolBars, start, stop_i):
    n = len(c)
    eq = 10000.0; peak = eq; mdd = 0.0
    pos = 0; qty = 0.0; ent = 0.0; stp = 0.0; tp = 0.0; rd = 0.0; be = False; ebar = 0
    pend = 0; pq = 0.0; prd = 0.0; ptpm = 0.0
    gp = 0.0; gl = 0.0; ntr = 0; nwin = 0
    dayEq = eq; curDay = -1; streak = 0; coolUntil = -1
    exitNext = False
    for i in range(start, stop_i):
        if day[i] != curDay:
            curDay = day[i]; dayEq = eq
        # ---- fills at open of bar i
        if exitNext and pos != 0:
            px = o[i] * (1 - slip * pos)
            pnl = pos * qty * (px - ent) - fee * qty * px
            eq += pnl; ntr += 1
            if pnl > 0:
                gp += pnl; nwin += 1; streak = 0
            else:
                gl -= pnl; streak += 1
            pos = 0; exitNext = False
        exitNext = False
        if pend != 0 and pos == 0:
            px = o[i] * (1 + slip * pend)
            pos = pend; qty = pq; ent = px; rd = prd
            stp = ent - pos * rd; tp = ent + pos * rd * ptpm
            be = False; ebar = i
            eq -= fee * qty * px
        pend = 0
        # ---- intrabar stop / tp
        if pos != 0:
            hit = False; px = 0.0
            if pos > 0:
                if o[i] <= stp:
                    hit = True; px = o[i]
                elif l[i] <= stp:
                    hit = True; px = stp
                elif h[i] >= tp:
                    hit = True; px = tp
            else:
                if o[i] >= stp:
                    hit = True; px = o[i]
                elif h[i] >= stp:
                    hit = True; px = stp
                elif l[i] <= tp:
                    hit = True; px = tp
            if hit:
                px = px * (1 - slip * pos) if px != tp else px
                pnl = pos * qty * (px - ent) - fee * qty * px
                eq += pnl; ntr += 1
                if pnl > 0:
                    gp += pnl; nwin += 1; streak = 0
                else:
                    gl -= pnl; streak += 1
                pos = 0
                if streak >= streakN:
                    coolUntil = i + coolBars; streak = 0
        # equity / dd (mark to close)
        mtm = eq + (pos * qty * (c[i] - ent) if pos != 0 else 0.0)
        if mtm > peak:
            peak = mtm
        dd = (peak - mtm) / peak
        if dd > mdd:
            mdd = dd
        if np.isnan(hE[i]) or np.isnan(atrpct[i]):
            continue
        hBull = hC[i] > hE[i] and hS[i] > 0
        hBear = hC[i] < hE[i] and hS[i] < 0
        # ---- manage open position at close
        if pos != 0:
            if pos > 0:
                if (not be) and h[i] - ent >= rd * beR:
                    stp = max(stp, ent + atr[i] * 0.1); be = True
                if be and trail > 0:
                    stp = max(stp, c[i] - atr[i] * trail)
            else:
                if (not be) and ent - l[i] >= rd * beR:
                    stp = min(stp, ent - atr[i] * 0.1); be = True
                if be and trail > 0:
                    stp = min(stp, c[i] + atr[i] * trail)
            if (maxBars > 0 and i - ebar >= maxBars) or (htfExit and ((pos > 0 and hBear) or (pos < 0 and hBull))):
                exitNext = True
            continue
        # ---- entries
        if i <= coolUntil or (eq - dayEq) / dayEq * 100 <= -dailyLoss:
            continue
        if volFilt and not (v[i] > volsma[i]):
            continue
        ap = atrpct[i]
        if ap > volHi or ap < volLo:
            continue
        isT = er[i] >= erT and adx[i] >= adxT
        isR = er[i] <= erR and adx[i] < adxT
        sig = 0; tl = False
        if useTrend and isT:
            if hBull and eF[i] > eS[i] and c[i] > eB[i] and l[i] <= eF[i] and c[i] > eF[i] and c[i] > o[i] and rsi[i] > 50 and dip[i] > dim[i]:
                sig = 1; tl = True
            elif hBear and eF[i] < eS[i] and c[i] < eB[i] and h[i] >= eF[i] and c[i] < eF[i] and c[i] < o[i] and rsi[i] < 50 and dim[i] > dip[i]:
                sig = -1; tl = True
        if sig == 0 and useRange and isR and i >= 2:
            rlo = min(rsi[i], min(rsi[i - 1], rsi[i - 2])); rhi = max(rsi[i], max(rsi[i - 1], rsi[i - 2]))
            if (not hBear) and l[i] < bbL[i] and c[i] > bbL[i] and rlo < 30 and c[i] > o[i]:
                sig = 1
            elif (not hBull) and h[i] > bbU[i] and c[i] < bbU[i] and rhi > 70 and c[i] < o[i]:
                sig = -1
        if sig != 0:
            d = max(atr[i] * (slT if tl else slR), c[i] * minStop / 100)
            q = min(eq * riskPct / 100 / d, eq * maxLev / c[i])
            pend = sig; pq = q; prd = d; ptpm = tpT if tl else tpR
    # close open at end
    if pos != 0:
        px = c[stop_i - 1]
        pnl = pos * qty * (px - ent) - fee * qty * px
        eq += pnl; ntr += 1
        if pnl > 0:
            gp += pnl; nwin += 1
        else:
            gl -= pnl
    return eq / 10000.0 - 1.0, mdd, (gp / gl if gl > 0 else 99.0), ntr, nwin
