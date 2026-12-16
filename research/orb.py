"""Replika 'ORB Opening Range Breakout [NR]'. Podaci: Polygon (AAOI 5m dionica, QQQ dnevno) kao zamjena za Pionex xStock perpove."""
import numpy as np, pandas as pd
from engine import rma
D="../data/"
HOL={20240101,20240115,20240219,20240329,20240527,20240619,20240704,20240902,20241128,20241225,20250101,20250109,20250120,20250217,20250418,20250526,20250619,20250704,20250901,20251127,20251225,20260101,20260119,20260216,20260403,20260525,20260619,20260703,20260907,20261126,20261225}
HALF={20240703,20241129,20241224,20250703,20251128,20251224,20261127,20261224}

def load_stock(sym="AAOI", tf=10):
    df=pd.read_csv(D+f"{sym}_5.csv"); idx=pd.to_datetime(df.t,unit="s",utc=True).dt.tz_convert("America/New_York")
    df=df.set_index(idx)[["o","h","l","c","v"]]
    if tf!=5:
        df=df.resample(f"{tf}min",origin="start_day").agg({"o":"first","h":"max","l":"min","c":"last","v":"sum"}).dropna()
    return df

def trend_series(df, ema_len=30, sym="QQQ"):
    q=pd.read_csv(D+f"{sym}_D.csv"); q["d"]=pd.to_datetime(q.t+6*3600,unit="s").dt.date
    q=q.set_index("d").c; e=q.ewm(span=ema_len,adjust=False).mean()
    up=(q>e).astype(int)-(q<e).astype(int)          # stanje NA ZATVARANJU tog dana
    prev=up.shift(1)                                  # za trgovanje dana d koristi se zatvoreni dan d-1
    days=pd.Series(df.index.date,index=df.index)
    return days.map(prev).fillna(0).to_numpy()

def run(df, p, start=None, end=None, return_trades=False):
    o,h,l,c=(df[k].to_numpy(float) for k in "ohlc"); n=len(c)
    pc=np.r_[c[0],c[:-1]]; tr=np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc))); atr=rma(tr,p["atr_len"])
    tf=int((df.index[1]-df.index[0]).total_seconds()//60) if p.get("tf") is None else p["tf"]
    mod=(df.index.hour*60+df.index.minute).to_numpy(); dk=(df.index.year*10000+df.index.month*100+df.index.day).to_numpy()
    wd=df.index.dayofweek.to_numpy()
    s0=p["sess_start"]; s1=16*60
    tdir=trend_series(df,p["ema_len"]) if p["trend"] else np.zeros(n)
    eq=100.0; peak=eq; mdd=0.0; pos=0; qty=0.0; ent=0.0; stop=tp=0.0; trades=[]
    orH=orL=np.nan; t0=None; broke=False; prevIn=False; pend=0; pstop=0.0; patr=0.0; exitNext=False
    lo_i=0 if start is None else int(np.searchsorted(df.index,pd.Timestamp(start,tz="America/New_York")))
    hi_i=n if end is None else int(np.searchsorted(df.index,pd.Timestamp(end,tz="America/New_York")))
    for i in range(max(lo_i,30),hi_i):
        endMin=13*60 if dk[i] in HALF else s1
        inS=(s0<=mod[i]<s1) and wd[i]<5 and dk[i] not in HOL
        # --- izvršenja na open svijeće i
        if exitNext and pos!=0:
            px=o[i]*(1-p["slip"]*pos); pnl=pos*qty*(px-ent)-p["fee"]*qty*px; eq+=pnl; trades.append((df.index[i],pnl)); pos=0
        exitNext=False
        if pend!=0 and pos==0:
            ent=o[i]*(1+p["slip"]*pend); pos=pend; qty=eq*p["frac"]/ent; eq-=p["fee"]*qty*ent
            if p["stop"]=="atr": stop=ent-pos*p["sl_atr"]*patr
            else: stop=pstop
            risk=abs(ent-stop)
            tp=np.nan if p["tp"]=="none" else (ent+pos*p["tp_val"]*patr if p["tp"]=="atr" else ent+pos*p["tp_val"]*risk)
            best=ent; riskV=risk
        pend=0
        # --- intrabar SL/TP (samo ako "usred svijece")
        if pos!=0 and not p["exit_on_close"]:
            if pos>0 and l[i]<=stop: px=min(o[i],stop)
            elif pos<0 and h[i]>=stop: px=max(o[i],stop)
            elif not np.isnan(tp) and ((pos>0 and h[i]>=tp) or (pos<0 and l[i]<=tp)): px=tp
            else: px=None
            if px is not None:
                pnl=pos*qty*(px-ent)-p["fee"]*qty*px; eq+=pnl; trades.append((df.index[i],pnl)); pos=0
        m=eq+(pos*qty*(c[i]-ent) if pos else 0.0); peak=max(peak,m); mdd=max(mdd,(peak-m)/peak)
        # --- sesija / range
        start_bar=inS and not prevIn; prevIn=inS
        if start_bar: orH=h[i]; orL=l[i]; t0=mod[i]; broke=False
        mins=(mod[i]-t0) if (inS and t0 is not None) else -1
        if inS and 0<=mins<p["or_min"] and not start_bar: orH=max(orH,h[i]); orL=min(orL,l[i])
        sessEnd=inS and mod[i]+tf>=endMin
        # trailing (na close)
        if pos!=0 and p["trail"]!="off" and riskV>0:
            best=max(best,h[i]) if pos>0 else min(best,l[i]); gR=(best-ent)*pos/riskV
            if gR>=p["tr_act"]:
                dist=p["tr_dist"]*(patr if p["trail"]=="atr" else riskV); ns=best-pos*dist
                stop=max(stop,ns) if pos>0 else min(stop,ns)
        if pos!=0 and p["exit_on_close"]:
            if (pos>0 and c[i]<=stop) or (pos<0 and c[i]>=stop) or (not np.isnan(tp) and ((pos>0 and c[i]>=tp) or (pos<0 and c[i]<=tp))): exitNext=True
        if pos!=0 and (sessEnd or not inS): exitNext=True
        if pos!=0 or exitNext: continue
        # --- ulaz
        ready=inS and mins>=p["or_min"]
        win=ready and mins<=p["last_min"] and not sessEnd and mod[i]+2*tf<=endMin
        if not win or broke: continue
        aL=p["dir"]!="short" and (not p["trend"] or tdir[i]>0); aS=p["dir"]!="long" and (not p["trend"] or tdir[i]<0)
        up=c[i]>orH; dn=c[i]<orL
        if (up and (aL or p["consume"])) or (dn and (aS or p["consume"])):
            broke=True
            mid=(orH+orL)/2
            if up and aL: pend=1; pstop={"mid":mid,"opp":orL}.get(p["stop"],0.0); patr=atr[i]
            elif dn and aS: pend=-1; pstop={"mid":mid,"opp":orH}.get(p["stop"],0.0); patr=atr[i]
    if pos!=0: eq+=pos*qty*(c[hi_i-1]-ent)
    pn=np.array([t[1] for t in trades]); w=(pn>0).sum()
    res=dict(ret=100*(eq/100-1),dd=100*mdd,n=len(pn),win=100*w/max(len(pn),1),pf=(pn[pn>0].sum()/-pn[pn<0].sum()) if (pn<0).any() else np.inf)
    return (res,trades) if return_trades else res

USER=dict(dir="both",or_min=10,last_min=150,sess_start=9*60+25,stop="atr",sl_atr=3.0,exit_on_close=True,tp="atr",tp_val=1.9,
          trail="off",tr_act=1.0,tr_dist=1.0,atr_len=10,trend=True,ema_len=30,consume=False,frac=0.9,fee=0.0005,slip=0.0)
