import sys, pandas as pd
from orb import *
CFG={"TVOJA (OR10, ATR3 stop, TP 1.9ATR, EMA30)":dict(USER),
     "OR20, stop sredina, TP 2R, bez trenda":dict(USER,or_min=20,stop="mid",tp="R",tp_val=2.0,trend=False),
     "OR30, stop sredina, TP 2R, bez trenda":dict(USER,or_min=30,stop="mid",tp="R",tp_val=2.0,trend=False),
     "OR20, stop sredina, TP 2R, EMA20":dict(USER,or_min=20,stop="mid",tp="R",tp_val=2.0,trend=True,ema_len=20)}
for s in sys.argv[1].split(","):
    df=load_stock(s,10)
    print(f"\n{s}: {df.c.iloc[0]:.2f} -> {df.c.iloc[-1]:.2f}")
    for name,p in CFG.items():
        p=dict(p,slip=0.0005)
        a=run(df,p,None,"2025-12-16"); b=run(df,p,"2025-12-16",None)
        print(f"  {name:42s} | 1.god {a['ret']:+7.1f}% (pad {a['dd']:4.1f}%) | 2.god {b['ret']:+7.1f}% (pad {b['dd']:4.1f}%) | PF {a['pf']:.2f}/{b['pf']:.2f}")
