import numpy as np, pandas as pd, itertools
from grid5 import g5, er_and_dir
from engine import load
from grid2 import trend_dir
SPL=pd.Timestamp("2025-11-28")
syms=["BTC","ETH","SOL","LINK","XRP"]
D={}
for s in syms:
    df=load(s,"5min"); o,h,l,c=(df[k].to_numpy(float) for k in "ohlc")
    D[s]=dict(o=o,h=h,l=l,c=c,er={tf:er_and_dir(df,20,tf) for tf in ("1h","4h")},
              td={(tf,n):trend_dir(df,tf,n) for tf in ("4h","1D") for n in (20,50)},sp=int(np.searchsorted(df.index,SPL)),n=len(df))
G=dict(nlev=[10,20,30],step=[0.015,0.02,0.025,0.03],erTf=["1h","4h"],erMax=[0.3,0.4,0.5],ttf=["1D","4h"],tlen=[20,50],pause=[0.0,0.4])
rows=[]
for combo in itertools.product(*G.values()):
    p=dict(zip(G,combo)); frac=3.0/p["nlev"]   # ukupna izloženost uvijek 3x
    r=dict(p)
    for s in syms:
        x=D[s]; er,ed=x["er"][p["erTf"]]; td=x["td"][(p["ttf"],p["tlen"])]
        for tag,a,b in (("tr",300,x["sp"]),("te",x["sp"],x["n"])):
            q=g5(x["o"],x["h"],x["l"],x["c"],er,ed,td,p["nlev"],p["step"],p["erMax"],1,frac,0.001,p["pause"],a,b)
            r[f"{s}_{tag}"]=q[0]; r[f"{s}_{tag}_dd"]=q[1]; r[f"{s}_{tag}_st"]=q[2]
    rows.append(r)
pd.DataFrame(rows).to_pickle("opt_grid.pkl"); print(len(rows))
