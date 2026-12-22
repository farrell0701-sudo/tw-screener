# 觀察 O-105（奇數）：T_ld 池內「還有多少報酬可抓」——橫斷面離散、計分解釋力、依分數實際取前段（同分平均填滿）vs 池平均；含／不含 X1 主候選
import sys
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import numpy as np, pandas as pd
from data import Base
import engine, full
B = Base(); D = pd.read_pickle(LAB / 'cache/tld_score.pkl')
xh = full.FullSim(engine.load_spec('x_dh5'), B); L = {t: set(xh.lists(t)) for t in D.t.unique()}
D['inH'] = [j in L[t] for t, j in zip(D.t, D.j)]
D['F5'] = D[['R4', 'DH', 'ST', 'RT', 'GM']].sum(1); D['F4'] = D[['DH', 'ST', 'RT', 'GM']].sum(1); D['F1'] = D.R4.astype(int); D['F2'] = D.R4.astype(int) + D.DH.astype(int)
K = 3   # T2 全代碼取 6 檔 → 奇數約 3 檔
def pick(g, s, k=K):
    """依分數取前 k，同分者平均分攤剩餘名額；回傳權重"""
    w = pd.Series(0.0, index=g.index); left = k
    for v in sorted(g[s].unique(), reverse=True):
        i = g.index[g[s] == v]
        if len(i) <= left: w[i] = 1; left -= len(i)
        else: w[i] = left / len(i); left = 0
        if left <= 0: break
    return w / w.sum()
rng = np.random.default_rng(6); out = ['# O-105 T_ld 池內還有多少報酬可抓（奇數、每月 1 次、2005-01～2024-08、50 日）\n']
sd = D.groupby('t').x50.std().mean(); orc = D.groupby('t').x50.apply(lambda x: x.nlargest(K).mean() - x.mean()).mean()
out.append(f'同日橫斷面標準差平均 {sd:.1%}；事後最好 {K} 檔 − 池平均 {orc:+.1%}（後見之明上限）')
for s in ('F5', 'F4', 'F2', 'F1'):
    z = D[s] - D.groupby('t')[s].transform('mean'); c = np.corrcoef(z, D.xd50)[0, 1]
    ic = D.groupby('t').apply(lambda g: g[s].corr(g.x50, method='spearman')); out.append(f'{s}: 同日相關 {c:+.3f}、解釋變異 {c*c:.2%}、月 rank IC {ic.mean():+.3f}（IC>0 月份 {(ic > 0).mean():.0%}）')
def run(X, s, nm):
    r = []
    for t, g in X.groupby('t'):
        if len(g) < 10: continue
        w = pick(g, s); r.append(dict(t=t, d=(w * g.x50).sum() - g.x50.mean(), lt=(w * g.ltl).sum(), rt=(w * g.rtl).sum(), ov=(w * g.inH).sum(), y=g.yr.iloc[0]))
    r = pd.DataFrame(r); ys = r.y.unique(); by = {y: r[r.y == y].d for y in ys}
    bs = [pd.concat([by[y] for y in rng.choice(ys, len(ys))]).mean() for _ in range(1000)]
    return {'股池': nm, '分數': s, '前段 − 池平均': r.d.mean(), '年區塊95%': f'{np.quantile(bs,.025):+.1%}～{np.quantile(bs,.975):+.1%}', '2005–15': r[r.y <= 2015].d.mean(), '2016–24': r[r.y > 2015].d.mean(), '左尾': r['lt'].mean(), '右尾': r['rt'].mean(), 'X1 重疊': r.ov.mean()}
rows = [run(D, s, '全池') for s in ('F5', 'F4', 'F2', 'F1')] + [run(D[~D.inH], s, '排除 X1 主候選') for s in ('F5', 'F4')]
out.append(f'\n池平均左尾 {D.ltl.mean():.1%}、右尾 {D.rtl.mean():.1%}\n\n' + pd.DataFrame(rows).to_markdown(index=False, floatfmt='.3f'))
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_池內上限.md', 'w').write(txt)
