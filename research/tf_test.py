import numpy as np, pandas as pd
from grid7 import g7
from grid5 import er_and_dir
from grid2 import trend_dir
SPL=pd.Timestamp("2025-11-28")
raw=pd.read_csv("../data/BTC1.csv"); raw.index=pd.to_datetime(raw.t,unit="s"); raw=raw[["o","h","l","c","v"]]
print("1m svijeća:",len(raw), raw.index[0], raw.index[-1])
for tf in [1,2,3,5]:
    df=raw if tf==1 else raw.resample(f"{tf}min",label="left",closed="left").agg({"o":"first","h":"max","l":"min","c":"last","v":"sum"}).dropna()
    o,h,l,c=(df[k].to_numpy(float) for k in "ohlc"); sp=int(np.searchsorted(df.index,SPL))
    pc=np.r_[c[0],c[:-1]]; tr=np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc))); atr=pd.Series(tr).ewm(alpha=1/14,adjust=False).mean().to_numpy()
    er,ed=er_and_dir(df,20,"1h"); td=trend_dir(df,"1D")
    nb=max(1,round(30/tf)); cool=max(1,round(60/tf)); w=int(1500/tf)
    for spk in [0,3,4,5]:
        row=[]
        for a,b in [(w,sp),(sp,len(df))]:
            q=g7(o,h,l,c,atr,er,ed,td,15,0.02,0.3,1,3/15,0.001,0.0,spk,nb,cool,a,b)
            row.append(f"{100*q[0]:+6.1f}% (pad {100*q[1]:4.1f}%)")
        lab="bez zaštite" if spk==0 else f"zaštita {spk}xATR"
        print(f"{tf}m {lab:16s} | 1.god {row[0]} | 2.god {row[1]}")
