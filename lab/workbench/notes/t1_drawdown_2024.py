# 觀察 O-129：T1 2024-08-15→11-18 回撤拆解（既有策略歸因，不改規則；到 2024-11-24）。
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, panel as PN
from rank import RankSim
NP = 100; B = Base(); dt = pd.DatetimeIndex(B.dates); T = int(dt.searchsorted(pd.Timestamp('2024-11-24'), side='right')); S = RankSim(engine.load_spec('v41'), B)
def one(p): r, tr, x = S.path(p, end=T); return r, tr, x
if __name__ == '__main__':
    with Pool(2) as po: R = po.map(one, range(NP), chunksize=5)
    a, b = pd.Timestamp('2024-08-15'), pd.Timestamp('2024-11-18'); m = pd.concat([r for r, _, _ in R], axis=1).fillna(0).mean(axis=1); e = pd.concat([x for _, _, x in R], axis=1).fillna(0).mean(axis=1); tr = PN.load(['EMG'])['index']['TAIEX_TR'].reindex(dt).ffill()
    nm = PN.load(['EMG'])['meta'].set_index('security_key'); TR = pd.concat([pd.DataFrame(t, columns=['c', 'd0', 'd1', 'w', 'ret', 'hold', 'why', 'st', 'lk']).assign(p=i) for i, (_, t, _) in enumerate(R)]); TR = TR[TR.why != '期末未平倉']
    each = [np.prod(1 + r.loc[a:b].iloc[1:]) - 1 for r, _, _ in R]; print(f'一、{a.date()}→{b.date()}：T1 路徑平均 {np.prod(1 + m.loc[a:b].iloc[1:]) - 1:+.1%}（各路徑 {np.percentile(each, 5):+.1%}～{np.percentile(each, 95):+.1%}）、大盤 {tr[b] / tr[a] - 1:+.1%}；持股比例 {e.loc[a:b].mean():.0%}'); print('按月', {str(k): f'{np.prod(1 + g) - 1:+.1%}（大盤 {np.prod(1 + tr.pct_change().reindex(g.index)) - 1:+.1%}、持股 {e.reindex(g.index).mean():.0%}）' for k, g in m.loc['2024-06-01':].groupby(m.loc['2024-06-01':].index.to_period('M'))})
    Q = TR[(TR.d0 >= a) & (TR.d0 <= b)]; f = lambda x: f'每筆 {x.ret.mean():+.2%}、中位 {x.ret.median():+.2%}、勝率 {(x.ret > 0).mean():.0%}、≤−10% {(x.ret <= -.1).mean():.0%}、≥+20% {(x.ret >= .2).mean():.0%}、平均賺 {x.ret[x.ret > 0].mean():+.1%}／賠 {x.ret[x.ret <= 0].mean():+.1%}'
    print(f'\n二、這段進場的交易：每路徑 {len(Q) / NP:.1f} 筆、{Q.c.nunique()} 檔不同股票；{f(Q)}'); O = TR[(TR.d0 >= '2016-01-01') & (TR.d0 < a)]; print('對照 2016～2024-08 進場：', f'每路徑每年 {len(O) / NP / 8.6:.0f} 筆；{f(O)}'); print('出場原因', {k: f'{len(g) / len(Q):.0%} 平均 {g.ret.mean():+.1%}' for k, g in Q.groupby('why')}, '｜平常', {k: f'{len(g) / len(O):.0%} 平均 {g.ret.mean():+.1%}' for k, g in O.groupby('why')})
    H = TR[(TR.d1 >= a) & (TR.d0 <= b)].copy(); H['ct'] = H.w * H.ret / NP; g = H.groupby('c').agg(ct=('ct', 'sum'), n=('p', 'nunique'), ret=('ret', 'mean')).sort_values('ct'); neg = g.ct[g.ct < 0]; print(f'\n三、股票貢獻（點）：總 {g.ct.sum() * 100:+.1f}；賠錢 {len(neg)} 檔合計 {neg.sum() * 100:+.1f}、最差 5 檔占賠錢的 {neg.iloc[:5].sum() / neg.sum():.0%}、最差 10 檔 {neg.iloc[:10].sum() / neg.sum():.0%}；賺錢 {(g.ct > 0).sum()} 檔合計 {g.ct[g.ct > 0].sum() * 100:+.1f}')
    n_ = lambda c: str(nm.loc[c, 'name']) if c in nm.index else c; print('最差：', '、'.join(f'{n_(c)} {r.ct * 100:+.1f}（{r.n:.0f} 路徑、平均 {r.ret:+.0%}）' for c, r in g.head(8).iterrows())); print('最好：', '、'.join(f'{n_(c)} {r.ct * 100:+.1f}' for c, r in g.tail(5)[::-1].iterrows())); ig = H.assign(i=[str(nm.loc[c, 'ind_pk']) for c in H.c]).groupby('i').ct.sum().sort_values(); print('產業', {k: f'{v * 100:+.1f}' for k, v in ig.head(6).items()})
    # 四、同樣事件全部候選（不受名額影響）
    RK = S.RK; C = np.asarray(B.get('CAff'), float); OA = np.asarray(B.get('OA32'), float); rows = []
    for t in range(S.s0, T - 21):
        j = np.nonzero(np.isfinite(RK[t]))[0]; j = j[OA[t + 1, j] > 0]
        rows += [(dt[t], C[t + 20, k] / OA[t + 1, k] - 1 - .0077, tr.iloc[t + 20] / tr.iloc[t] - 1) for k in j]
    V = pd.DataFrame(rows, columns=['d', 'r', 'm']); V['x'] = V.r - V.m; q = V[(V.d >= a) & (V.d <= '2024-10-20')]; print(f'\n四、全部突破候選（固定抱 20 日、不看名額）：這段 {len(q)} 個 平均 {q.r.mean():+.2%}、勝率 {(q.r > 0).mean():.0%}、減大盤 {q.x.mean():+.2%}'); 
    ql = V.groupby(V.d.dt.to_period('Q')).agg(n=('r', 'size'), r=('r', 'mean'), x=('x', 'mean')); ql = ql[ql.n >= 20]; print('每季減大盤：2024Q3 排名（由差到好）', int((ql.x < ql.x.get('2024Q3', np.nan)).sum()) + 1, '／', len(ql), '；2024Q4', int((ql.x < ql.x.get('2024Q4', np.nan)).sum()) + 1, '；近 12 季', {str(k): f'{v.x * 100:+.1f}({v.n:.0f})' for k, v in ql.tail(12).iterrows()})
    print('\n五、是不是近年失效：逐年 T1 年報酬／每筆／勝率／全部候選減大盤')
    for y in range(2005, 2025): x = TR[TR.d0.dt.year == y]; v = V[V.d.dt.year == y]; print(y, f'{np.prod(1 + m[m.index.year == y]) - 1:+.0%}', f'{x.ret.mean():+.1%}', f'{(x.ret > 0).mean():.0%}', f'{v.x.mean() * 100:+.1f}')
    w = (1 + m).cumprod(); mdd = w / w.cummax() - 1; gg = (mdd == 0).cumsum(); d_ = mdd.groupby(gg).min().nsmallest(8); print('六、T1 路徑平均最深 8 段', [(str(mdd[gg == k].idxmin().date()), f'{v:.0%}') for k, v in d_.items()])
    r63 = (1 + m).rolling(63).apply(np.prod, raw=True) - 1; print(f'任意 63 日報酬 ≤ 本段的比例（2005 起）{(r63.dropna() <= np.prod(1 + m.loc[a:b].iloc[1:]) - 1).mean():.1%}')
