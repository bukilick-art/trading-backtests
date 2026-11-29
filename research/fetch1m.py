import json, time, urllib.request, datetime as dt, pandas as pd, sys
from concurrent.futures import ThreadPoolExecutor
prod,out=sys.argv[1],sys.argv[2]; g=60; step=300*g
end=int(time.time())//g*g; start=end-730*86400
chunks=[(t,min(t+step,end)) for t in range(start,end,step)]
def get(ch):
    t,e=ch
    u=f"https://api.exchange.coinbase.com/products/{prod}/candles?granularity={g}&start={dt.datetime.utcfromtimestamp(t).isoformat()}&end={dt.datetime.utcfromtimestamp(e).isoformat()}"
    for k in range(8):
        try:
            time.sleep(0.5)
            return json.load(urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"backtest-client"}),timeout=20))
        except Exception: time.sleep(1+k)
    return []
rows=[]
with ThreadPoolExecutor(5) as ex:
    for r in ex.map(get,chunks): rows+=r
df=pd.DataFrame(rows,columns=["t","l","h","o","c","v"]).drop_duplicates("t").sort_values("t")
df[["t","o","h","l","c","v"]].to_csv(out,index=False); print(prod,len(df),"od",len(chunks)*300)
