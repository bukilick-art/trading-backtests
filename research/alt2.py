import numpy as np, pandas as pd, sys
from grid7 import g7
from grid5 import er_and_dir
from engine import load
from grid2 import trend_dir
SPL=pd.Timestamp("2025-11-28")
for s in sys.argv[1].split(","):
    df=load(s,"5min"); o,h,l,c=(df[k].to_numpy(float) for k in "ohlc"); sp=int(np.searchsorted(df.index,SPL))
    dly=df.resample("1D").agg({"h":"max","l":"min","c":"last","v":"sum"}).dropna(); rng=((dly.h-dly.l)/dly.c).median()*100; vol=(dly.v*dly.c).median()/1e6
    pc=np.r_[c[0],c[:-1]]; tr=np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc))); atr=pd.Series(tr).ewm(alpha=1/14,adjust=False).mean().to_numpy()
    er,ed=er_and_dir(df,20,"1h"); td=trend_dir(df,"1D")
    print(f"\n{s}: dnevni raspon {rng:.1f}%, volumen ~{vol:.1f}M USD/dan, buy&hold {100*(c[sp-1]/c[300]-1):+.0f}% / {100*(c[-1]/c[sp]-1):+.0f}%")
    for lv in [1,2,3]:
        row=[]
        for a,b in [(300,sp),(sp,len(df))]:
            q=g7(o,h,l,c,atr,er,ed,td,15,0.02,0.3,1,lv/15,0.001,0.0,3,6,12,a,b); row.append(f"{100*q[0]:+6.1f}% (pad {100*q[1]:4.1f}%, stop {q[2]})")
        print(f"   15x2% {lv}x | 1.god {row[0]} | 2.god {row[1]}")
