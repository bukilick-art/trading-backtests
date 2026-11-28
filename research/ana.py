import pandas as pd, numpy as np, sys
d=pd.read_pickle(sys.argv[1] if len(sys.argv)>1 else "res.pkl")
S=["BTC","ETH","SOL"]
for p in ["tr","te"]:
    d[f"min_{p}"]=d[[f"{s}_{p}_ret" for s in S]].min(axis=1)
    d[f"avg_{p}"]=d[[f"{s}_{p}_ret" for s in S]].mean(axis=1)
    d[f"mdd_{p}"]=d[[f"{s}_{p}_dd" for s in S]].max(axis=1)
    d[f"n_{p}"]=d[[f"{s}_{p}_n" for s in S]].min(axis=1)
print("share positive on all 3 coins: train %.1f%%, test %.1f%%, both %.1f%%"%(100*(d.min_tr>0).mean(),100*(d.min_te>0).mean(),100*((d.min_tr>0)&(d.min_te>0)).mean()))
print(d.groupby(["tf","htf"])[["avg_tr","avg_te"]].median().round(3))
print(d.groupby("mode")[["avg_tr","avg_te"]].median().round(3))
ok=d[(d.n_tr>=30)]
ok=ok.assign(score=ok.min_tr/ok.mdd_tr.clip(lower=0.03))
top=ok.sort_values("score",ascending=False).head(15)
cols=["tf","htf","mode","erT","adxT","slT","tpT","slR","tpR","trail","beR","minStop","maxBars","volFilt","htfExit","min_tr","mdd_tr","n_tr","min_te","avg_te","mdd_te","n_te"]
pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
print(top[cols].round(3).to_string())
print("corr train/test avg:",d[["avg_tr","avg_te"]].corr().iloc[0,1].round(3))
