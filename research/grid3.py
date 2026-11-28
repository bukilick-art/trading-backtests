import numpy as np, pandas as pd, itertools, sys
from engine import load
from grid import er_htf, SPLIT
from grid2 import gsim2, trend_dir
fee=0.0005; syms=sys.argv[1].split(",")
data={}
for s in syms:
    df=load(s,"5min"); sp=int(np.searchsorted(df.index,SPLIT))
    data[s]=(df.o.to_numpy(float),df.h.to_numpy(float),df.l.to_numpy(float),df.c.to_numpy(float),
             {tf:er_htf(df,20,tf) for tf in ("1h","4h")},trend_dir(df,"1D"),sp,len(df),
             df.c.iloc[sp-1]/df.c.iloc[300]-1, df.c.iloc[-1]/df.c.iloc[sp]-1, df.index[300])
G=dict(nlev=[10,20,30],step=[0.015,0.02,0.025],reg=["1h","4h"],stopSteps=[1,2],flipExit=[True])
rows=[]
for combo in itertools.product(*G.values()):
    p=dict(zip(G,combo)); r=dict(p)
    for s in syms:
        o,h,l,c,er,td,sp,n,bhtr,bhte,t0=data[s]
        for tag,a,b in (("tr",300,sp),("te",sp,n)):
            x=gsim2(o,h,l,c,er[p["reg"]],td,p["nlev"],p["step"],True,0.3,p["stopSteps"],0,p["flipExit"],fee,a,b)
            r[f"{s}_{tag}"]=x[0]; r[f"{s}_{tag}_dd"]=x[1]; r[f"{s}_{tag}_n"]=x[2]
    rows.append(r)
d=pd.DataFrame(rows); d.to_pickle("grid3.pkl")
pd.set_option("display.width",250); pd.set_option("display.max_columns",60)
print("start podataka:",{s:str(data[s][10].date()) for s in syms})
print("Buy&hold 1.god / 2.god:",{s:(round(100*data[s][8]),round(100*data[s][9])) for s in syms})
base=d[(d.nlev==20)&(d.step==0.02)&(d.reg=="1h")&(d.stopSteps==1)].iloc[0]
print("\nKANDIDAT (20 nivoa, 2%, 1h range, stop 1 nivo, dnevni trend):")
for s in syms: print(f"  {s:5s} 1.god {100*base[s+'_tr']:6.1f}% (DD {100*base[s+'_tr_dd']:4.1f}%)   2.god {100*base[s+'_te']:6.1f}% (DD {100*base[s+'_te_dd']:4.1f}%)  tradeova 2.god {int(base[s+'_te_n'])}")
for p in ["tr","te"]:
    d[f"pos_{p}"]=(d[[f"{s}_{p}" for s in syms]]>0).sum(axis=1)
    d[f"avg_{p}"]=d[[f"{s}_{p}" for s in syms]].mean(axis=1)
    d[f"mdd_{p}"]=d[[f"{s}_{p}_dd" for s in syms]].max(axis=1)
print(f"\nSUSJEDNE POSTAVKE ({len(d)} komb.): koliko coina u plusu (od {len(syms)})")
print(d[["nlev","step","reg","stopSteps","pos_tr","avg_tr","mdd_tr","pos_te","avg_te","mdd_te"]].round(3).sort_values("avg_te",ascending=False).to_string(index=False))
