import json, time, urllib.request, sys, pandas as pd
tk,mult,span,frm,to,out=sys.argv[1:7]
url=f"https://api.polygon.io/v2/aggs/ticker/{tk}/range/{mult}/{span}/{frm}/{to}?adjusted=true&sort=asc&limit=50000"
rows=[]
while url:
    for k in range(10):
        try:
            r=json.load(urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"backtest-client"}),timeout=60))
            if r.get("status")=="ERROR": raise Exception(r.get("error"))
            break
        except Exception as e:
            print("cekam:",str(e)[:80],flush=True); time.sleep(15)
    rows+=r.get("results",[]); url=r.get("next_url"); print(tk,len(rows),flush=True)
    time.sleep(13)
df=pd.DataFrame(rows).rename(columns={"o":"o","h":"h","l":"l","c":"c","v":"v"})
df["t"]=df.t//1000; df[["t","o","h","l","c","v"]].drop_duplicates("t").to_csv(out,index=False)
print("gotovo",tk,len(df),pd.to_datetime(df.t.min(),unit="s"),pd.to_datetime(df.t.max(),unit="s"))
