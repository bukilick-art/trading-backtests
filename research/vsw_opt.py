import numpy as np, pandas as pd, itertools
from numba import njit
from engine import load, rma
from grid2 import trend_dir
from vsw import sim
SPL=pd.Timestamp("2025-11-28")
def base(df):
    o,h,l,c,v=(df[k].to_numpy(float) for k in "ohlcv")
    pc=np.r_[c[0],c[:-1]]; tr=np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc))); atr=rma(tr,14)
    day=((df.index-pd.Timestamp("1970-01-01")).days).to_numpy(np.int64)
    hlc3=(h+l+c)/3; g=pd.Series(day)
    vwap=(pd.Series(hlc3*v).groupby(g).cumsum()/pd.Series(v).groupby(g).cumsum()).to_numpy()
    vs=pd.Series(v); vz=((vs-vs.rolling(30).mean())/vs.rolling(30).std(ddof=0)).fillna(0).to_numpy()
    cs=pd.Series(c); basis=cs.rolling(20).mean().to_numpy(); sd=cs.rolling(20).std(ddof=0).to_numpy()
    return dict(o=o,h=h,l=l,c=c,atr=atr,day=day,vwap=vwap,vz=vz,basis=basis,sd=sd,
                td1=trend_dir(df,"1h"),td4=trend_dir(df,"4h"),sp=int(np.searchsorted(df.index,SPL)),n=len(df))
def sig(B,vzMin,dm,tf):
    o,h,l,c=B["o"],B["h"],B["l"],B["c"]; up=B["basis"]+dm*B["sd"]; lo=B["basis"]-dm*B["sd"]
    lo1=np.r_[np.nan,lo[:-1]]; up1=np.r_[np.nan,up[:-1]]; l1=np.r_[np.nan,l[:-1]]; h1=np.r_[np.nan,h[:-1]]
    sh=B["vz"]>=vzMin
    L=sh&(l1<lo1)&(c>lo)&(c>o)&((c>B["vwap"])|(c>B["basis"])); S=sh&(h1>up1)&(c<up)&(c<o)&((c<B["vwap"])|(c<B["basis"]))
    if tf=="1h": L&=B["td1"]==1; S&=B["td1"]==-1
    if tf=="4h": L&=B["td4"]==1; S&=B["td4"]==-1
    return np.where(L,1,np.where(S,-1,0)).astype(np.int64)
D={s:base(load(s,"5min")) for s in ["BTC","ETH","SOL"]}
rows=[]
for vzMin,dm,tf,slM,tpM,minS,maxB in itertools.product([1.5,2.5,3.5],[2.0,2.5,3.0],["off","1h","4h"],[1.1,2.0,3.0],[1.8,3.0,5.0],[0.0,0.4,0.8],[18,60]):
    r=dict(vz=vzMin,dev=dm,trend=tf,sl=slM,tp=tpM,minStop=minS,maxBars=maxB)
    for s,B in D.items():
        sg=sig(B,vzMin,dm,tf)
        atr=np.maximum(B["atr"],B["c"]*minS/100/slM) if minS>0 else B["atr"]   # min. stop u % cijene
        for tag,a,b in (("1g",500,B["sp"]),("2g",B["sp"],B["n"])):
            x=sim(B["o"],B["h"],B["l"],B["c"],atr,sg,B["day"],slM,tpM,maxB,6,0.15,0.001,1.5,a,b)
            r[f"{s}_{tag}"]=100*x[0]; r[f"{s}_{tag}_n"]=x[2]; r[f"{s}_{tag}_dd"]=100*x[1]
    rows.append(r)
d=pd.DataFrame(rows); S=["BTC","ETH","SOL"]
for t in ["1g","2g"]:
    d["min_"+t]=d[[f"{s}_{t}" for s in S]].min(axis=1); d["avg_"+t]=d[[f"{s}_{t}" for s in S]].mean(axis=1); d["n_"+t]=d[[f"{s}_{t}_n" for s in S]].mean(axis=1)
print("kombinacija:",len(d),"| pozitivno na sva 3 coina u 1. god:",int((d.min_1g>0).sum()),"| u obje godine:",int(((d.min_1g>0)&(d.min_2g>0)).sum()))
pd.set_option("display.width",250)
print(d.sort_values("avg_1g",ascending=False).head(10)[["vz","dev","trend","sl","tp","minStop","maxBars","avg_1g","min_1g","n_1g","avg_2g","min_2g","n_2g"]].round(1).to_string(index=False))
d.to_pickle("vsw_opt.pkl")
