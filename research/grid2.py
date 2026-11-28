"""Direction-aware grid (long grid in uptrend, short grid in downtrend) + regime filter + breakdown stop.
Conservative fills; trend read from last CLOSED higher-timeframe bar."""
import numpy as np, pandas as pd, itertools, sys
from numba import njit
from engine import load
from grid import er_htf, SYMS, SPLIT

@njit(cache=True)
def gsim2(o,h,l,c,er,tdir,nlev,step,useReg,erMax,stopSteps,mode,flipExit,fee,start,stop_i):
    eq0=10000.0; real=eq0; peak=eq0; mdd=0.0
    held=np.zeros(nlev); qty=np.zeros(nlev); epx=np.zeros(nlev); lev=np.zeros(nlev)
    active=False; center=0.0; d=1; notional=eq0/nlev; nround=0; nstop=0
    for i in range(start,stop_i):
        if active:
            bn=np.zeros(nlev)
            for k in range(nlev):
                if held[k]==0 and ((d==1 and l[i]<=lev[k]) or (d==-1 and h[i]>=lev[k])):
                    px=min(o[i],lev[k]) if d==1 else max(o[i],lev[k])
                    qty[k]=notional/px; epx[k]=px; held[k]=1; bn[k]=1; real-=fee*notional
            for k in range(nlev):
                if held[k]==1 and bn[k]==0:
                    tgt=lev[k]*(1+step*d)
                    if (d==1 and h[i]>=tgt) or (d==-1 and l[i]<=tgt):
                        px=max(o[i],tgt) if d==1 else min(o[i],tgt)
                        real+=d*qty[k]*(px-epx[k])-fee*qty[k]*px; held[k]=0; qty[k]=0.0; nround+=1
        un=0.0; npos=0
        for k in range(nlev):
            if held[k]==1:
                un+=d*qty[k]*(c[i]-epx[k]); npos+=1
        eq=real+un
        if eq>peak: peak=eq
        dd=(peak-eq)/peak
        if dd>mdd: mdd=dd
        if active:
            far=lev[nlev-1]*(1-step*stopSteps*d)
            brk=stopSteps>0 and ((d==1 and c[i]<far) or (d==-1 and c[i]>far))
            flip=flipExit and mode==0 and tdir[i]!=0 and tdir[i]!=d
            if brk or flip:
                for k in range(nlev):
                    if held[k]==1:
                        real+=d*qty[k]*(c[i]-epx[k])-fee*qty[k]*c[i]; held[k]=0; qty[k]=0.0
                active=False
                if brk: nstop+=1
                continue
            if npos==0 and ((d==1 and c[i]>center*(1+step)) or (d==-1 and c[i]<center*(1-step))):
                active=False
        if not active:
            nd = 1 if mode==1 else (-1 if mode==2 else tdir[i])
            if nd!=0 and ((not useReg) or er[i]<=erMax):
                d=nd; center=c[i]; active=True; notional=max(real,0.0)/nlev
                for k in range(nlev):
                    lev[k]=center*(1-step*(k+1)*d)
    un=0.0
    for k in range(nlev):
        if held[k]==1: un+=d*qty[k]*(c[stop_i-1]-epx[k])
    return (real+un)/eq0-1.0, mdd, nround, nstop

def trend_dir(df, tf, n=50):
    hc=df.c.resample(tf,label="left",closed="left").last().dropna()
    e=hc.ewm(span=n,adjust=False).mean(); s=e-e.shift(3)
    dr=np.where((hc>e)&(s>0),1,np.where((hc<e)&(s<0),-1,0))
    return pd.Series(dr,index=hc.index).shift(1).reindex(df.index,method="ffill").fillna(0).to_numpy(np.int64)

if __name__=="__main__":
    fee=float(sys.argv[1]); data={}
    for s in SYMS:
        df=load(s,"5min"); sp=int(np.searchsorted(df.index,SPLIT))
        data[s]=(df.o.to_numpy(float),df.h.to_numpy(float),df.l.to_numpy(float),df.c.to_numpy(float),
                 {tf:er_htf(df,20,tf) for tf in ("1h","4h")},{tf:trend_dir(df,tf) for tf in ("4h","1D")},sp,len(df),
                 df.c.iloc[sp-1]/df.c.iloc[300]-1, df.c.iloc[-1]/df.c.iloc[sp]-1)
    G=dict(mode=[0,1],ttf=["4h","1D"],nlev=[5,10,20],step=[0.004,0.007,0.01,0.015,0.02],reg=["off","1h","4h"],erMax=[0.3],
           stopSteps=[0,1,3],flipExit=[False,True])
    rows=[]
    for combo in itertools.product(*G.values()):
        p=dict(zip(G,combo))
        if p["mode"]==1 and (p["ttf"]!="4h" or p["flipExit"]): continue
        r=dict(p)
        for s in SYMS:
            o,h,l,c,er,td,sp,n,bhtr,bhte=data[s]
            for tag,a,b in (("tr",300,sp),("te",sp,n)):
                x=gsim2(o,h,l,c,er["1h" if p["reg"]=="off" else p["reg"]],td[p["ttf"]],p["nlev"],p["step"],p["reg"]!="off",p["erMax"],p["stopSteps"],p["mode"],p["flipExit"],fee,a,b)
                r[f"{s}_{tag}_ret"],r[f"{s}_{tag}_dd"],r[f"{s}_{tag}_n"],r[f"{s}_{tag}_stops"]=x
        rows.append(r)
    d=pd.DataFrame(rows); d.to_pickle(f"grid2_{fee}.pkl"); print("rows",len(d))
