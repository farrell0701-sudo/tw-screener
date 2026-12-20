import sys, io, contextlib
sys.path[:0]=['lab/kit','lab/core','lab/exp','lab/data','lab/workbench']
import numpy as np, pandas as pd, wb
wb.plt=None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d=wb._d(); C=pd.DataFrame(d.C).ffill(); dates=pd.DatetimeIndex(d.dates)
um=wb._mask(wb.universe(min_amt_q=0.2))
me=pd.Series(np.arange(len(dates)),index=dates).groupby(dates.to_period('M')).max()
me=me[(me.index>='2005-01')&(me.index<='2026-10')]
mom=(C.shift(21)/C.shift(252)-1).to_numpy()
ret=(C.shift(-21)/C-1).to_numpy()
rows=[]
for p,t in me.items():
    m=um[t]&np.isfinite(mom[t])&np.isfinite(ret[t]) if t+21<len(dates) else um[t]&np.isfinite(mom[t])
    t2=min(t+21,len(dates)-1); r=(C.iloc[t2].to_numpy()/C.iloc[t].to_numpy()-1)
    m=um[t]&np.isfinite(mom[t])&np.isfinite(r)
    q=np.nanquantile(mom[t][m],[.1,.9])
    w=r[m&(mom[t]>=q[1])].mean(); l=r[m&(mom[t]<=q[0])].mean(); a=r[m].mean()
    rows.append((str(p+1),w,l,w-l,a))
D=pd.DataFrame(rows,columns=['m','w','l','s','a']); print(D.nsmallest(8,'s').to_string(float_format=lambda x:f'{x:+.1%}')); print('mean spread',D.s.mean(),'sd',D.s.std()); print(D.nlargest(5,'w').to_string(float_format=lambda x:f'{x:+.1%}'))
