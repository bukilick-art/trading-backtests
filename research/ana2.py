import pandas as pd, numpy as np, sys
S=["BTC","ETH","SOL"]
pd.set_option("display.width",260); pd.set_option("display.max_columns",50)
for f in sys.argv[1:]:
    d=pd.read_pickle(f)
    for p in ["tr","te"]:
        d[f"min_{p}"]=d[[f"{s}_{p}_ret" for s in S]].min(axis=1)
        d[f"avg_{p}"]=d[[f"{s}_{p}_ret" for s in S]].mean(axis=1)
        d[f"mdd_{p}"]=d[[f"{s}_{p}_dd" for s in S]].max(axis=1)
        d[f"n_{p}"]=d[[f"{s}_{p}_n" for s in S]].mean(axis=1)
    both=(d.min_tr>0)&(d.min_te>0)
    print(f"\n===== {f}: {len(d)} komb. | pozitivno sva 3 coina: train {100*(d.min_tr>0).mean():.1f}%  test {100*(d.min_te>0).mean():.1f}%  obje {100*both.mean():.2f}% | median avg_te {100*d.avg_te.median():.1f}%")
    ok=d[d.n_tr>=40].copy(); ok["score"]=ok.min_tr/ok.mdd_tr.clip(lower=0.03)
    top=ok.sort_values("score",ascending=False).head(10)
    pcols=[c for c in d.columns if not any(c.startswith(x) for x in S+["min_","avg_","mdd_","n_","score","fam"])]
    print(top[pcols+["min_tr","avg_tr","mdd_tr","n_tr","min_te","avg_te","mdd_te","n_te"]].round(3).to_string())
