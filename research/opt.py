import numpy as np, pandas as pd, itertools, random, sys, json
from engine import *

F = ["o","h","l","c","v","atr","adx","dip","dim","rsi","eF","eS","eB","bbU","bbL","er","atrpct","volsma","hE","hC","hS","day"]
SYMS = ["BTC", "ETH", "SOL"]
SPLIT = pd.Timestamp("2025-11-28")
CONFIGS = [("15min", "1h"), ("15min", "4h"), ("1h", "4h"), ("1h", "1D")]

GRID = dict(mode=["trend", "range", "both"], erT=[0.25, 0.35, 0.45], adxT=[18., 25.],
            slT=[1.0, 1.5, 2.0, 3.0], tpT=[1.5, 2.0, 3.0], slR=[1.0, 1.5], tpR=[1.0, 1.5],
            trail=[0.0, 1.0, 2.0], beR=[1.0, 99.0], minStop=[0.3, 0.6], maxBars=[0, 60],
            volFilt=[False, True], htfExit=[False, True])
KEYS = list(GRID)


FEE = 0.0005
def call(f, p, a, b):
    fee = FEE
    return run(*[f[k] for k in F], p["mode"] != "range", p["mode"] != "trend", p["erT"], 0.20, p["adxT"], 90., 10.,
               p["volFilt"], p["slT"], p["tpT"], p["slR"], p["tpR"], p["beR"], p["trail"], p["minStop"],
               p["maxBars"], p["htfExit"], 0.5, 3.0, fee, 0.0001, 2.0, 3, 30, a, b)


def main(nsamp=3000, seed=1):
    random.seed(seed)
    allc = list(itertools.product(*GRID.values()))
    samp = random.sample(allc, nsamp)
    rows = []
    for tf, htf in CONFIGS:
        feats = {}
        for s in SYMS:
            df = load(s, tf); f = features(df, htf)
            sp = int(np.searchsorted(df.index, SPLIT)); feats[s] = (f, 250, sp, len(df))
        for combo in samp:
            p = dict(zip(KEYS, combo))
            r = dict(tf=tf, htf=htf, **p)
            for s in SYMS:
                f, a, sp, n = feats[s]
                tr = call(f, p, a, sp); te = call(f, p, sp, n)
                r[f"{s}_tr_ret"], r[f"{s}_tr_dd"], r[f"{s}_tr_pf"], r[f"{s}_tr_n"] = tr[0], tr[1], tr[2], tr[3]
                r[f"{s}_te_ret"], r[f"{s}_te_dd"], r[f"{s}_te_pf"], r[f"{s}_te_n"] = te[0], te[1], te[2], te[3]
            rows.append(r)
        print("done", tf, htf, flush=True)
    pd.DataFrame(rows).to_pickle(OUT)


if __name__ == "__main__":
    FEE = float(sys.argv[2]); CONFIGS = [tuple(x.split(":")) for x in sys.argv[3].split(",")]; OUT = sys.argv[4]
    main(int(sys.argv[1]))
