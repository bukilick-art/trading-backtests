"""Replika 'Crypto Scalper Pro v8 [Trend Pullback]' (EMA trend mod). Signal na close, ulaz na open sljedeće svijeće,
SL/TP/trailing kao stop/limit nalozi od svijeće ulaza; trailing se pomjera na close (po high/low svijeće)."""
import numpy as np, pandas as pd, sys
from numba import njit
from engine import rma, ema

@njit(cache=True)
def sim(o,h,l,c,ratr,sigL,sigS,slM,tpM,actM,offM,useTS,cool,frac,fee,slip,start,stop_i):
    eq=1000.0; peak=eq; mdd=0.0; pos=0; qty=0.0; ent=0.0; eatr=0.0; trail=np.nan; pend=0; lastExit=-10**9
    ntr=0; nw=0; gp=0.0; gl=0.0; sl=0.0; tp=0.0
    for i in range(start,stop_i):
        if pend!=0 and pos==0:
            pos=pend; ent=o[i]*(1+slip*pos); qty=eq*frac/ent; eq-=fee*qty*ent; trail=np.nan
        pend=0
        if pos!=0:
            # stop i tp vrijede od ove svijeće (izračunati na prethodnom close / signalu)
            hit=False; px=0.0
            if pos>0:
                if o[i]<=sl: hit=True; px=o[i]
                elif l[i]<=sl: hit=True; px=sl
                elif h[i]>=tp: hit=True; px=max(o[i],tp)
            else:
                if o[i]>=sl: hit=True; px=o[i]
                elif h[i]>=sl: hit=True; px=sl
                elif l[i]<=tp: hit=True; px=min(o[i],tp)
            if hit:
                px=px*(1-slip*pos); p=pos*qty*(px-ent)-fee*qty*px; eq+=p; ntr+=1; pos=0; lastExit=i
                if p>0: gp+=p; nw+=1
                else: gl-=p
        m=eq+(pos*qty*(c[i]-ent) if pos!=0 else 0.0)
        if m>peak: peak=m
        if (peak-m)/peak>mdd: mdd=(peak-m)/peak
        if pos!=0:
            base=ent; sld=eatr*slM; act=eatr*actM; off=eatr*offM
            if useTS and pos>0 and h[i]>=base+act:
                t0=base-sld if np.isnan(trail) else trail; trail=max(t0,h[i]-off)
            if useTS and pos<0 and l[i]<=base-act:
                t0=base+sld if np.isnan(trail) else trail; trail=min(t0,l[i]+off)
            if pos>0: sl=base-sld if np.isnan(trail) else max(base-sld,trail); tp=base+eatr*tpM
            else: sl=base+sld if np.isnan(trail) else min(base+sld,trail); tp=base-eatr*tpM
            continue
        if cool>0 and i-lastExit<cool: continue
        if sigL[i] or sigS[i]:
            pend=1 if sigL[i] else -1; eatr=ratr[i]
            sl=c[i]-pend*eatr*slM; tp=c[i]+pend*eatr*tpM      # nalog postavljen sa signalom (base=close)
    return eq/1000-1, mdd, ntr, nw, (gp/gl if gl>0 else 99.0)

def build(df,p):
    o,h,l,c,v=(df[k].to_numpy(float) for k in "ohlcv")
    pc=np.r_[c[0],c[:-1]]; tr=np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc)))
    ratr=rma(tr,p["risk_atr"]); atr14=rma(tr,14)
    ef=ema(c,p["ef"]); es=ema(c,p["es"])
    d=np.nan_to_num(np.diff(c,prepend=c[0])); rs=rma(np.maximum(d,0),p["rsi"])/np.maximum(rma(np.maximum(-d,0),p["rsi"]),1e-12); rsi=100-100/(1+rs)
    vma=pd.Series(v).rolling(p["vma"]).mean().to_numpy()
    up=h-np.r_[h[0],h[:-1]]; dn=np.r_[l[0],l[:-1]]-l
    pdm=np.where((up>dn)&(up>0),up,0.0); mdm=np.where((dn>up)&(dn>0),dn,0.0)
    dip=100*rma(pdm,14)/rma(tr,14); dim=100*rma(mdm,14)/rma(tr,14); adx=rma(100*abs(dip-dim)/np.maximum(dip+dim,1e-12),14)
    tl=(l<=ef); ts=(h>=ef)
    lb=p["pb"]; touchL=np.zeros(len(c),bool); touchS=np.zeros(len(c),bool)
    for k in range(lb): touchL|=np.r_[np.zeros(k,bool),tl[:len(c)-k]]; touchS|=np.r_[np.zeros(k,bool),ts[:len(c)-k]]
    h1=np.r_[np.inf,h[:-1]]; l1=np.r_[-np.inf,l[:-1]]
    tu=(ef>es)&(c>es); td=(ef<es)&(c<es)
    filt=(v>vma*p["vmult"])&(adx>p["adx"])
    L=tu&touchL&(c>ef)&(c>o)&(c>h1)&(rsi<p["rsi_max"])&filt&(c-ef<=ratr*p["ext"])
    S=td&touchS&(c<ef)&(c<o)&(c<l1)&(rsi>p["rsi_min"])&filt&(ef-c<=ratr*p["ext"])
    return o,h,l,c,ratr,L,S

USER=dict(risk_atr=24,sl=2.0,tp=19.0,act=2.0,off=1.9,ts=True,ef=6,es=21,pb=2,rsi=21,rsi_max=80,rsi_min=30,vma=15,vmult=1.0,adx=20,ext=2.0,cool=2)
def load(sym="SITM",tf=2):
    df=pd.read_csv(f"../data/{sym}_{tf}.csv"); df.index=pd.DatetimeIndex(pd.to_datetime(df.t,unit="s",utc=True)).tz_convert("America/New_York"); return df[["o","h","l","c","v"]]
def per(df,a,b):
    i0=0 if a is None else int(np.searchsorted(df.index,pd.Timestamp(a,tz="America/New_York")))
    i1=len(df) if b is None else int(np.searchsorted(df.index,pd.Timestamp(b,tz="America/New_York")))
    return max(i0,300),i1
if __name__=="__main__":
    df=load(); p=USER; o,h,l,c,ratr,L,S=build(df,p)
    print("SITM",df.index[0].date(),"->",df.index[-1].date(),f"{c[0]:.0f} -> {c[-1]:.0f}","| signala:",int(L.sum()),"long",int(S.sum()),"short")
    for frac in [0.1,0.5,1.0]:
        for fee,slip,lab in [(0.0005,0.0,"samo provizija"),(0.0005,0.0005,"+ slippage 0.05%")]:
            out=[]
            for pl,a,b in [("5.okt-16.dec","2026-10-05",None),("1.god",None,"2025-12-16"),("2.god","2025-12-16",None)]:
                i0,i1=per(df,a,b); x=sim(o,h,l,c,ratr,L,S,p["sl"],p["tp"],p["act"],p["off"],p["ts"],p["cool"],frac,fee,slip,i0,i1)
                out.append(f"{pl} {100*x[0]:+7.1f}% (pad {100*x[1]:4.1f}%, {x[2]} tr, win {100*x[3]/max(x[2],1):.0f}%, PF {x[4]:.2f})")
            print(f"{int(frac*100):3d}% kapitala {lab:17s} | "+" | ".join(out))
