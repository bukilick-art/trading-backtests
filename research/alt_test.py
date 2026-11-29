import numpy as np, pandas as pd, sys
from grid6 import g6
from grid5 import er_and_dir
from engine import load
from grid2 import trend_dir
SPL=pd.Timestamp("2025-11-28")
for s in sys.argv[1].split(","):
    df=load(s,"5min"); o,h,l,c=(df[k].to_numpy(float) for k in "ohlc")
    days=(df.index[-1]-df.index[0]).days
    dly=df.resample("1D").agg({"h":"max","l":"min","c":"last","v":"sum"}).dropna()
    rng=((dly.h-dly.l)/dly.c).median()*100; vol_usd=(dly.v*dly.c).median()
    sp=int(np.searchsorted(df.index,SPL)); has1=sp>2000
    print(f"\n{s}: podaci od {df.index[0].date()} ({days} dana), cijena {c[-1]:.4g}, tipičan dnevni raspon {rng:.1f}%, dnevni volumen (Coinbase) ~{vol_usd/1e6:.1f}M USD")
    if has1: print(f"   buy&hold 1.god {100*(c[sp-1]/c[300]-1):+.0f}%  2.god {100*(c[-1]/c[sp]-1):+.0f}%")
    er,ed=er_and_dir(df,20,"1h"); td=trend_dir(df,"1D")
    for nl,lv in [(15,1),(15,3),(10,3)]:
        out=[]
        per=[(300,sp,"1.god"),(sp,len(df),"2.god")] if has1 else [(300,len(df),"cijeli period")]
        for a,b,lab in per:
            q=g6(o,h,l,c,er,ed,td,nl,0.02,0.3,1,lv/nl,0.001,0.0,a,b)
            out.append(f"{lab} {100*q[0]:+6.1f}% (pad {100*q[1]:4.1f}%, stop {q[3]})")
        print(f"   {nl} nivoa x 2%, {lv}x: " + " | ".join(out))
