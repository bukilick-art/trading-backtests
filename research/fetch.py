import json, time, sys, urllib.request, datetime as dt, pandas as pd
prod, out = sys.argv[1], sys.argv[2]
g=int(sys.argv[3]) if len(sys.argv)>3 else 900; step=300*g
end=int(time.time())//g*g; start=end-730*86400
rows=[]; t=start
while t<end:
    e=min(t+step,end)
    u=f"https://api.exchange.coinbase.com/products/{prod}/candles?granularity={g}&start={dt.datetime.utcfromtimestamp(t).isoformat()}&end={dt.datetime.utcfromtimestamp(e).isoformat()}"
    for k in range(5):
        try:
            r=json.load(urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"backtest-client"}),timeout=20)); break
        except Exception as ex:
            time.sleep(1+k)
    else: raise SystemExit("fail "+u)
    rows+=r; t=e; time.sleep(0.12)
df=pd.DataFrame(rows,columns=["t","l","h","o","c","v"]).drop_duplicates("t").sort_values("t")
df[["t","o","h","l","c","v"]].to_parquet(out) if False else df[["t","o","h","l","c","v"]].to_csv(out,index=False)
print(prod,len(df),dt.datetime.utcfromtimestamp(df.t.iloc[0]),dt.datetime.utcfromtimestamp(df.t.iloc[-1]))
