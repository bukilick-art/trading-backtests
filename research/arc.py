"""Replika 'ARC Scalper v6' (korisnikova strategija). Ulaz na open sljedeće svijeće, SL/TP od cijene ulaza,
stop prije TP ako su oba u istoj svijeći. Trailing se aktivira tek na TP udaljenosti, pa TP uvijek zatvori prvi -> ignorisan."""
import numpy as np, pandas as pd, sys
from numba import njit
from engine import load, rma, ema

@njit(cache=True)
def sim(o,h,l,c,atr,sig,trend,day,slT,tpT,slR,tpR,frac,fee,maxDL,maxTr,start,stop_i):
    eq=10000.0; peak=eq; mdd=0.0; pos=0; qty=0.0; ent=0.0; sl=0.0; tp=0.0
    pend=0; psl=0.0; ptp=0.0; ntr=0; nwin=0; gp=0.0; gl=0.0; cur=-1; dEq=eq; tToday=0
    for i in range(start,stop_i):
        if day[i]!=cur: cur=day[i]; dEq=eq; tToday=0
        if pend!=0 and pos==0:
            pos=pend; ent=o[i]*(1+0.0001*pos); qty=eq*frac/ent; eq-=fee*qty*ent
            sl=ent-pos*psl; tp=ent+pos*ptp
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
                p=pos*qty*(px-ent)-fee*qty*px; eq+=p; ntr+=1; tToday+=1; pos=0
                if p>0: gp+=p; nwin+=1
                else: gl-=p
        m=eq+(pos*qty*(c[i]-ent) if pos!=0 else 0.0)
        if m>peak: peak=m
        if (peak-m)/peak>mdd: mdd=(peak-m)/peak
        ok=(dEq-m)/dEq*100<maxDL and tToday<maxTr
        if not ok and pos!=0:
            p=pos*qty*(c[i]-ent)-fee*qty*c[i]; eq+=p; ntr+=1; tToday+=1; pos=0
            if p>0: gp+=p; nwin+=1
            else: gl-=p
            continue
        if pos==0 and ok and sig[i]!=0:
            pend=sig[i]; psl=atr[i]*(slT if trend[i] else slR); ptp=atr[i]*(tpT if trend[i] else tpR)
    return eq/10000-1, mdd, ntr, nwin, (gp/gl if gl>0 else 99.0)

def signals(df):
    o,h,l,c=(df[k].to_numpy(float) for k in "ohlc")
    pc=np.r_[c[0],c[:-1]]; tr=np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc))); atr=rma(tr,14)
    up=h-np.r_[h[0],h[:-1]]; dn=np.r_[l[0],l[:-1]]-l
    pdm=np.where((up>dn)&(up>0),up,0.0); mdm=np.where((dn>up)&(dn>0),dn,0.0)
    dip=100*rma(pdm,14)/rma(tr,14); dim=100*rma(mdm,14)/rma(tr,14)
    adx=rma(100*abs(dip-dim)/np.maximum(dip+dim,1e-12),14)
    d=np.nan_to_num(np.diff(c,prepend=c[0])); rs=rma(np.maximum(d,0),14)/np.maximum(rma(np.maximum(-d,0),14),1e-12); rsi=100-100/(1+rs)
    fe=ema(c,9); se=ema(c,34)
    hc=df.c.resample("1h",label="left",closed="left").last().dropna()
    hf=pd.Series(ema(hc.values,20),index=hc.index).shift(1); hs=pd.Series(ema(hc.values,50),index=hc.index).shift(1)
    hf=hf.reindex(df.index,method="ffill").to_numpy(); hs=hs.reindex(df.index,method="ffill").to_numpy()
    bull=hf>hs; bear=hf<hs; isT=adx>=22; nv=(atr/c*100)<=2.5
    tL=isT&bull&(c>se)&(l<=fe)&(c>fe)&(rsi>48)&(dip>dim); tS=isT&bear&(c<se)&(h>=fe)&(c<fe)&(rsi<52)&(dim>dip)
    rL=(~isT)&(rsi<30)&(c>o); rS=(~isT)&(rsi>70)&(c<o)
    L=nv&(tL|rL); S=nv&(tS|rS)
    sig=np.where(L,1,np.where(S,-1,0)).astype(np.int64); trend=np.where(L,tL,tS)
    day=((df.index-pd.Timestamp("1970-01-01")).days).to_numpy(np.int64)
    return o,h,l,c,atr,sig,trend,day

SPL=pd.Timestamp("2025-11-28")
for s in sys.argv[1].split(","):
    tf=5
    if ":" in s: s,tf=s.split(":"); tf=int(tf)
    if tf==5: df=load(s,"5min")
    else:
        raw=pd.read_csv("../data/BTC1.csv"); raw.index=pd.to_datetime(raw.t,unit="s")
        df=raw[["o","h","l","c","v"]].resample(f"{tf}min",label="left",closed="left").agg({"o":"first","h":"max","l":"min","c":"last","v":"sum"}).dropna()
    o,h,l,c,atr,sig,trend,day=signals(df); sp=int(np.searchsorted(df.index,SPL)); n=len(df)
    for fee,lab in [(0.0005,"samo provizija"),(0.001,"provizija+slippage")]:
        out=[]
        for a,b,pl in [(500,sp,"1.god"),(sp,n,"2.god")]:
            x=sim(o,h,l,c,atr,sig,trend,day,1.2,2.0,1.0,1.4,0.25,fee,2.0,12,a,b)
            out.append(f"{pl} {100*x[0]:+6.1f}% (pad {100*x[1]:4.1f}%, {x[2]} tr, win {100*x[3]/max(x[2],1):.0f}%, PF {x[4]:.2f})")
        print(f"{s} {tf}m {lab:19s} | "+" | ".join(out))
