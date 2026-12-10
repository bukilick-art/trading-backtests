"""Replika 'VSW Scalper v6'. Ulaz na open sljedeće svijeće, SL/TP od ulaza, stop prije TP, time-stop -> izlaz na open sljedeće."""
import numpy as np, pandas as pd, sys
from numba import njit
from engine import load, rma

@njit(cache=True)
def sim(o,h,l,c,atr,sig,day,slM,tpM,maxB,cool,frac,fee,maxDD,start,stop_i):
    eq=10000.0; peak=eq; mdd=0.0; pos=0; qty=0.0; ent=0.0; sl=0.0; tp=0.0; pend=0; patr=0.0; sbar=0; ebar=0
    ntr=0; nwin=0; gp=0.0; gl=0.0; cur=-1; dPeak=eq; lastLoss=-10**9; exitNext=False
    for i in range(start,stop_i):
        if day[i]!=cur: cur=day[i]; dPeak=eq
        if exitNext and pos!=0:
            px=o[i]; p=pos*qty*(px-ent)-fee*qty*px; eq+=p; ntr+=1; pos=0
            if p>0: gp+=p; nwin+=1
            else: gl-=p; lastLoss=i
        exitNext=False
        if pend!=0 and pos==0:
            pos=pend; ent=o[i]*(1+0.0001*pos); qty=eq*frac/ent; eq-=fee*qty*ent
            sl=ent-pos*patr*slM; tp=ent+pos*patr*tpM; ebar=sbar
        pend=0
        if pos!=0:
            hit=False; px=0.0
            if pos>0:
                if l[i]<=sl: hit=True; px=min(o[i],sl)
                elif h[i]>=tp: hit=True; px=max(o[i],tp)
            else:
                if h[i]>=sl: hit=True; px=max(o[i],sl)
                elif l[i]<=tp: hit=True; px=min(o[i],tp)
            if hit:
                p=pos*qty*(px-ent)-fee*qty*px; eq+=p; ntr+=1; pos=0
                if p>0: gp+=p; nwin+=1
                else: gl-=p; lastLoss=i
        m=eq+(pos*qty*(c[i]-ent) if pos!=0 else 0.0)
        if m>peak: peak=m
        if (peak-m)/peak>mdd: mdd=(peak-m)/peak
        if m>dPeak: dPeak=m
        ddOk=(dPeak-m)/dPeak*100<maxDD
        if pos!=0:
            if (not ddOk) or i-ebar>=maxB: exitNext=True
            continue
        if ddOk and i-lastLoss>cool and sig[i]!=0:
            pend=sig[i]; patr=atr[i]; sbar=i
    return eq/10000-1, mdd, ntr, nwin, (gp/gl if gl>0 else 99.0)

def signals(df):
    o,h,l,c,v=(df[k].to_numpy(float) for k in "ohlcv")
    pc=np.r_[c[0],c[:-1]]; tr=np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc))); atr=rma(tr,14)
    day=((df.index-pd.Timestamp("1970-01-01")).days).to_numpy(np.int64)
    hlc3=(h+l+c)/3; g=pd.Series(day)
    vwap=(pd.Series(hlc3*v).groupby(g).cumsum()/pd.Series(v).groupby(g).cumsum()).to_numpy()
    vs=pd.Series(v); vz=((vs-vs.rolling(30).mean())/vs.rolling(30).std(ddof=0)).fillna(0).to_numpy()
    cs=pd.Series(c); basis=cs.rolling(20).mean().to_numpy(); dev=cs.rolling(20).std(ddof=0).to_numpy()*2
    up=basis+dev; lo=basis-dev
    lo1=np.r_[np.nan,lo[:-1]]; up1=np.r_[np.nan,up[:-1]]; l1=np.r_[np.nan,l[:-1]]; h1=np.r_[np.nan,h[:-1]]
    shock=(vz>=1.5)&(v>0)
    L=shock&(l1<lo1)&(c>lo)&(c>o)&((c>vwap)|(c>basis)); S=shock&(h1>up1)&(c<up)&(c<o)&((c<vwap)|(c<basis))
    sig=np.where(L,1,np.where(S,-1,0)).astype(np.int64)
    return o,h,l,c,atr,sig,day

SPL=pd.Timestamp("2025-11-28")
for s in (sys.argv[1].split(",") if __name__=="__main__" else []):
    tf=5
    if ":" in s: s,tf=s.split(":"); tf=int(tf)
    if tf==5: df=load(s,"5min")
    else:
        raw=pd.read_csv("../data/BTC1.csv"); raw.index=pd.to_datetime(raw.t,unit="s")
        df=raw[["o","h","l","c","v"]].resample(f"{tf}min",label="left",closed="left").agg({"o":"first","h":"max","l":"min","c":"last","v":"sum"}).dropna()
    o,h,l,c,atr,sig,day=signals(df); sp=int(np.searchsorted(df.index,SPL)); n=len(df)
    for fee,lab in [(0.0005,"samo provizija"),(0.001,"provizija+slippage")]:
        out=[]
        for a,b,pl in [(500,sp,"1.god"),(sp,n,"2.god")]:
            x=sim(o,h,l,c,atr,sig,day,1.1,1.8,18,6,0.15,fee,1.5,a,b)
            out.append(f"{pl} {100*x[0]:+6.1f}% (pad {100*x[1]:4.1f}%, {x[2]} tr, win {100*x[3]/max(x[2],1):.0f}%, PF {x[4]:.2f})")
        print(f"{s} {tf}m {lab:19s} | "+" | ".join(out))
    # bez troškova: ima li signal uopšte prednost?
    x1=sim(o,h,l,c,atr,sig,day,1.1,1.8,18,6,0.15,0.0,1.5,500,sp); x2=sim(o,h,l,c,atr,sig,day,1.1,1.8,18,6,0.15,0.0,1.5,sp,n)
    print(f"{s} {tf}m BEZ IKAKVIH TROŠKOVA  | 1.god {100*x1[0]:+6.1f}% PF {x1[4]:.2f} | 2.god {100*x2[0]:+6.1f}% PF {x2[4]:.2f}")
