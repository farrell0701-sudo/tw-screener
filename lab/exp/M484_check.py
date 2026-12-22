# M-484 補充檢查（結果後做，屬觀察）：MOPS 頁缺漏的上市櫃公司是否為後來下市者。
import sys; sys.path[:0]=['lab/kit','lab/core','lab/exp','lab/data']
import numpy as np,pandas as pd
from data import Base; import engine,full,M120
B=Base(); sim=full.FullSim(engine.load_spec('x_dh5'),B); keys=np.asarray(B.keys).astype(str); d=sim.dates
v=pd.read_parquet(M120.TWD/'derived'/'month_revenue.parquet'); v=v[v.security_key.notna()&v.security_key.ne('')&(v.revenue>0)].copy()
v['m']=pd.to_datetime(v.period_end).dt.to_period('M'); has=set(zip(v.security_key.astype(str),v.m)); sid=dict(zip(v.security_key.astype(str),v.stock_id.astype(str)))
o=pd.read_parquet('../tw-data/staged/MopsMonthRevenue/mops_revenue.parquet'); mp=set(zip(o.stock_id,pd.PeriodIndex(o.period,freq='M')))
rows=[]
for t in sim.rd:
    if d[t]>pd.Timestamp('2024-12-31') or d[t]<pd.Timestamp('2005-02-01'): continue
    m=d[t].to_period('M')-1
    for lab,J in (('U',np.nonzero(sim.U[t])[0]),('list',sim.lists(t))):
        k=[keys[j] for j in J]; a=[x for x in k if (x,m) in has]; b=[x for x in a if (sid[x],m) not in mp]
        rows.append((d[t].year,lab,len(k),len(a),len(b),b if lab=='list' else None))
r=pd.DataFrame(rows,columns=['y','lab','n','finmind','no_mops','who'])
print(r.groupby(['lab',pd.cut(r.y,[2004,2012,2015,2024])])[['n','finmind','no_mops']].sum())
print('每年 U 內缺', r[r.lab=='U'].groupby('y').no_mops.sum().to_dict())
print('名單內缺', r[(r.lab=='list')&(r.no_mops>0)][['y','who']].to_string()[:1500])
print('=====')
dl=pd.to_datetime(B.P['meta']['delist_date']).to_numpy(); dl=dict(zip(keys,dl)); R=[]
for t in sim.rd:
    if d[t]>pd.Timestamp('2024-12-31') or d[t]<pd.Timestamp('2005-02-01'): continue
    m=d[t].to_period('M')-1
    for j in np.nonzero(sim.U[t])[0]:
        x=keys[j]
        if (x,m) in has: R.append((d[t].year,x,(sid[x],m) not in mp,dl.get(x)))
q=pd.DataFrame(R,columns=['y','k','miss','dl']); q['gone']=q.dl.notna()
q['era']=pd.cut(q.y,[2004,2010,2012,2015,2020,2024]).astype(str)
print(q.groupby(['era','miss']).agg(n=('gone','size'),later_delisted=('gone','mean')))
g=q[q.gone&(q.y>=2013)]; print('2013+ 後來下市者缺頁比例 依下市年'); print(g.groupby(pd.to_datetime(g.dl).dt.year).miss.agg(['size','mean']).T.round(2).to_string())
s=q[q.miss&~q.gone]; print('未下市卻缺', len(s), s.k.nunique(), s.k.value_counts().head(12).to_dict())
