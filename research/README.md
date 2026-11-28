# ARS research (Python replica + optimizer)

- `fetch.py PRODUCT OUT.csv [granularity_s]`: 2 godine svijeća s Coinbasea (npr. `BTC-USD data/BTC5.csv 300`)
- `engine.py`: replika Pine strategije, svijeća po svijeću (ulaz na open sljedeće svijeće, konzervativno stop-prije-TP)
- `opt.py N FEE TF:HTF,... OUT.pkl`: nasumičnih N kombinacija; train = 1. godina, test = 2. godina
- `ana.py OUT.pkl`: sažetak + top kombinacije

Rezultat (2024-11 → 2026-11, BTC/ETH/SOL, rizik 0.5%/trade):
- 5m, fee 0.05%: 0 od 6000 kombinacija u plusu na sva 3 coina, ni u jednoj godini
- 5m, fee 0.02%: najbolje ~+1% prosjek u test godini, max DD ~12%, nema stabilnog edgea
- 15m/1h, fee 0.05%: 0.2% kombinacija pozitivno u obje godine
