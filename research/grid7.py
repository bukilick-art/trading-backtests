"""grid4 + PAUSE: no NEW grid entries while the last closed 1h bar shows a strong move (ER > pauseER) against the grid.
Existing levels keep their take-profit exits. Pause flag decided on previous bar close (as in Pine)."""
import numpy as np, pandas as pd
from numba import njit

@njit(cache=True)
def g7(o,h,l,c,atr,er,erdir,tdir,nlev,step,erMax,stopSteps,frac,fee,pauseER,spk,nb,cool,start,stop_i):
    eq0=100.0; real=eq0; peak=eq0; mdd=0.0; rpeak=eq0; rmdd=0.0
    held=np.zeros(nlev); qty=np.zeros(nlev); epx=np.zeros(nlev); lev=np.zeros(nlev)
    active=False; center=0.0; d=1; paused=False; nstop=0; pbars=0; spikeUntil=-1
    for i in range(start,stop_i):
        if active:
            bn=np.zeros(nlev)
            if not paused:
                for k in range(nlev):
                    if held[k]==0 and ((d==1 and l[i]<=lev[k]) or (d==-1 and h[i]>=lev[k])):
                        px=min(o[i],lev[k]) if d==1 else max(o[i],lev[k])
                        notional=max(real,0.0)*frac
                        qty[k]=notional/px; epx[k]=px; held[k]=1; bn[k]=1; real-=fee*notional
            for k in range(nlev):
                if held[k]==1 and bn[k]==0:
                    tgt=lev[k]*(1+step*d)
                    if (d==1 and h[i]>=tgt) or (d==-1 and l[i]<=tgt):
                        px=max(o[i],tgt) if d==1 else min(o[i],tgt)
                        real+=d*qty[k]*(px-epx[k])-fee*qty[k]*px; held[k]=0
        un=0.0; npos=0
        for k in range(nlev):
            if held[k]==1: un+=d*qty[k]*(c[i]-epx[k]); npos+=1
        eq=real+un
        if real>rpeak: rpeak=real
        if (rpeak-real)/rpeak>rmdd: rmdd=(rpeak-real)/rpeak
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
                        real+=d*qty[k]*(c[i]-epx[k])-fee*qty[k]*c[i]; held[k]=0
                active=False; paused=False
                if brk: nstop+=1
                continue
            if npos==0 and ((d==1 and c[i]>center*(1+step)) or (d==-1 and c[i]<center*(1-step))): active=False
        if not active:
            nd=tdir[i]
            if nd!=0 and er[i]<=erMax:
                d=nd; center=c[i]; active=True
                for k in range(nlev): lev[k]=center*(1-step*(k+1)*d)
        if spk>0 and i>=nb and active:
            mv=c[i]-c[i-nb]
            if (d==1 and -mv>spk*atr[i]) or (d==-1 and mv>spk*atr[i]):
                spikeUntil=i+cool
        paused = active and ((pauseER>0 and er[i]>pauseER and erdir[i]==-d) or i<spikeUntil)
        if paused: pbars+=1
    un=0.0
    for k in range(nlev):
        if held[k]==1: un+=d*qty[k]*(c[stop_i-1]-epx[k])
    return (real+un)/eq0-1.0, mdd, rmdd, nstop

def er_and_dir(df, n=20, tf="1h"):
    hc=df.c.resample(tf,label="left",closed="left").last().dropna()
    ch=(hc-hc.shift(n)); no=hc.diff().abs().rolling(n).sum()
    er=(ch.abs()/no).shift(1); dr=np.sign(ch).shift(1)
    return (er.reindex(df.index,method="ffill").fillna(1.0).to_numpy(),
            dr.reindex(df.index,method="ffill").fillna(0).to_numpy(np.int64))
