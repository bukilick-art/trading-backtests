# ARS research (Python replica + optimizer)

- `fetch.py PRODUCT OUT.csv [granularity_s]`: 2 godine svijeća s Coinbasea (npr. `BTC-USD data/BTC5.csv 300`)
- `engine.py`: replika Pine strategije, svijeća po svijeću (ulaz na open sljedeće svijeće, konzervativno stop-prije-TP)
- `opt.py N FEE TF:HTF,... OUT.pkl`: nasumičnih N kombinacija; train = 1. godina, test = 2. godina
- `ana.py OUT.pkl`: sažetak + top kombinacije

Rezultat (2024-11 → 2026-11, BTC/ETH/SOL, rizik 0.5%/trade):
- 5m, fee 0.05%: 0 od 6000 kombinacija u plusu na sva 3 coina, ni u jednoj godini
- 5m, fee 0.02%: najbolje ~+1% prosjek u test godini, max DD ~12%, nema stabilnog edgea
- 15m/1h, fee 0.05%: 0.2% kombinacija pozitivno u obje godine

## Drugi krug: nove vrste ulaza na 5m (`sig2.py`, `ana2.py`), fee 0.05%
`python3 sig2.py {trend|squeeze|orb} N_SIG N_EXIT FEE OUT.pkl`

| Ulaz | Kombinacija | Pozitivno na sva 3 coina u obje godine | Medijan test godine |
|---|---|---|---|
| Trend breakout (Donchian + 4h/1D trend) | 11.664 | 0.03% (3 komb.) | −11.7% |
| Squeeze breakout (BB suženje + volumen) | 9.600 | 0% | −34.6% |
| Proboj otvaranja London/NY sesije | 7.200 | 0% | −12.1% |

Zaključak: nijedan klasični TA ulaz na 5m nema stabilan edge na BTC/ETH/SOL (2024-11 → 2026-11).

## Grid (`grid.py`, `grid2.py`, `grid3.py`), 5m svijeće, fee 0.05%
- Long-only grid: gubi u padajućem tržištu (DD 40%+).
- Grid sa smjerom po dnevnom trendu (long/short), samo u 1h rangeu (ER ≤ 0.3), stop 1 nivo ispod/iznad grida, zatvaranje pri okretu dnevnog trenda:
  20 nivoa × 2% → 2. godina u plusu na svih 9 coina (prosjek +10.9%, max DD 17.9%); 1. godina 6/9 u plusu (prosjek +4.5%, max DD 41% na ADA).
  `python3 grid3.py SOL,DOGE,XRP,ADA,AVAX,LINK,SUI,BTC,ETH`
