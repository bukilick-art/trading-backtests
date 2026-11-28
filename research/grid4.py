import numpy as np, pandas as pd, sys
from numba import njit
from engine import load
from grid import er_htf
from grid2 import trend_dir

@njit(cache=True)
def g(o,h,l,c,er,tdir,nlev,step,erMax,stopSteps,maxOpen,frac,fee,start,stop_i):
    eq0=100.0; real=eq0; peak=eq0; mdd=0.0
    held=np.zeros(nlev); qty=np.zeros(nlev); epx=np.zeros(nlev); lev=np.zeros(nlev)
    active=False; center=0.0; d=1; wins=0; losses=0; worst=0.0; sumloss=0.0; sumwin=0.0; nstop=0
    for i in range(start,stop_i):
        if active:
            bn=np.zeros(nlev)
            for k in range(nlev):
                nopen=0
                for j in range(nlev): nopen+=held[j]
                if nopen>=maxOpen: break
                if held[k]==0 and ((d==1 and l[i]<=lev[k]) or (d==-1 and h[i]>=lev[k])):
                    px=min(o[i],lev[k]) if d==1 else max(o[i],lev[k])
                    notional=max(real,0.0)*frac
                    qty[k]=notional/px; epx[k]=px; held[k]=1; bn[k]=1; real-=fee*notional
            for k in range(nlev):
                if held[k]==1 and bn[k]==0:
                    tgt=lev[k]*(1+step*d)
                    if (d==1 and h[i]>=tgt) or (d==-1 and l[i]<=tgt):
                        px=max(o[i],tgt) if d==1 else min(o[i],tgt)
                        p=d*qty[k]*(px-epx[k])-fee*qty[k]*px; real+=p; held[k]=0
                        if p>0: wins+=1; sumwin+=p
                        else: losses+=1; sumloss-=p
        un=0.0; npos=0
        for k in range(nlev):
            if held[k]==1: un+=d*qty[k]*(c[i]-epx[k]); npos+=1
        eq=real+un
        if eq>peak: peak=eq
        dd=(peak-eq)/peak
        if dd>mdd: mdd=dd
        if active:
            far=lev[nlev-1]*(1-step*stopSteps*d)
            brk=(d==1 and c[i]<far) or (d==-1 and c[i]>far)
            flip=tdir[i]!=0 and tdir[i]!=d
            if brk or flip:
                for k in range(nlev):
                    if held[k]==1:
                        p=d*qty[k]*(c[i]-epx[k])-fee*qty[k]*c[i]; real+=p; held[k]=0
                        if p>0: wins+=1; sumwin+=p
                        else:
                            losses+=1; sumloss-=p
                            if -p/eq0 > worst: worst=-p/eq0
                active=False
                if brk: nstop+=1
                continue
            if npos==0 and ((d==1 and c[i]>center*(1+step)) or (d==-1 and c[i]<center*(1-step))): active=False
        if not active:
            nd=tdir[i]
            if nd!=0 and er[i]<=erMax:
                d=nd; center=c[i]; active=True
                for k in range(nlev): lev[k]=center*(1-step*(k+1)*d)
    un=0.0
    for k in range(nlev):
        if held[k]==1: un+=d*qty[k]*(c[stop_i-1]-epx[k])
    return (real+un)/eq0-1.0, mdd, wins, losses, sumwin, sumloss, nstop

syms=sys.argv[1].split(","); 
for s in syms:
    df=load(s,"5min"); er=er_htf(df,20,"2h"); td=trend_dir(df,"1D")
    o,h,l,c=(df[k].to_numpy(float) for k in "ohlc")
    print(f"\n{s}")
    for name,mo,fr in [("TVOJA podešavanja: 1 nivo otvoren, 90% kapitala",1,0.90),("moja: svih 20 nivoa, 5% po nivou",20,0.05)]:
        for per,a,b in [("zadnjih 26 dana",int(np.searchsorted(df.index,pd.Timestamp("2026-11-02"))),len(df)),
                        ("1. godina",300,int(np.searchsorted(df.index,pd.Timestamp("2025-11-28")))),
                        ("2. godina",int(np.searchsorted(df.index,pd.Timestamp("2025-11-28"))),len(df))]:
            r=g(o,h,l,c,er,td,20,0.01,0.3,1,mo,fr,0.0005,a,b)
            n=r[2]+r[3]; pf=r[4]/r[5] if r[5]>0 else float('inf')
            print(f"  {name:48s} {per:16s} rez {100*r[0]:7.1f}%  DD {100*r[1]:5.1f}%  tradeova {n:4d}  win {100*r[2]/max(n,1):5.1f}%  PF {pf:6.2f}  stopova {r[6]}")
