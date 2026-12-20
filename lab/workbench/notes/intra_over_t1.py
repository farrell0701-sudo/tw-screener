import pandas as pd, numpy as np
P=pd.read_pickle('lab/cache/intra_over.pkl'); S=P[P.pool=='T1 事件'].copy()
rng=np.random.default_rng(1)
def terc(S,col,by='yr'): return pd.cut(S.groupby(by)[col].rank(pct=True),[0,1/3,2/3,1.0001],labels=['低','中','高'],include_lowest=True)
for col in ['d20','d60','i20','o20','gap0']:
    S['q']=terc(S,col); a,b=S[S.q=='高'],S[S.q=='低']
    ys=S.yr.unique(); bs=[]
    for _ in range(300):
        x=pd.concat([S[S.yr==y] for y in rng.choice(ys,len(ys))]); bs.append(x[x.q=='高'].x50.mean()-x[x.q=='低'].x50.mean())
    p={k:S[(S.期==k)&(S.q=='高')].x50.mean()-S[(S.期==k)&(S.q=='低')].x50.mean() for k in ['2005–15','2016–24']}
    print(col, f"低 {b.x50.mean():+.3f} 中 {S[S.q=='中'].x50.mean():+.3f} 高 {a.x50.mean():+.3f} 差 {a.x50.mean()-b.x50.mean():+.3f} CI {np.quantile(bs,.025):+.3f}~{np.quantile(bs,.975):+.3f} 期 {p['2005–15']:+.3f}/{p['2016–24']:+.3f} 左尾 {b.ltail.mean():.3f}->{a.ltail.mean():.3f} 右尾 {b.rtail.mean():.3f}->{a.rtail.mean():.3f}")
S['q']=terc(S,'d20')
for ctl in ['tot20','ap','dh']:
    S['c']=terc(S,ctl)
    r=[]
    for c,g in S.groupby('c',observed=True):
        g=g.copy(); g['q']=terc(g,'d20'); r.append(f"{c}:{g[g.q=='高'].x50.mean()-g[g.q=='低'].x50.mean():+.3f}")
    print('控制',ctl,' '.join(r))
