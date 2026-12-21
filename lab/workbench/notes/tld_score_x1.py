# 觀察 O-104（奇數）：O-103 計分 ≥2 分的 T_ld 池股票與 X1 名單（x 原版、x_dh5 主候選）的重疊，以及不重疊部分的表現
import sys
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import numpy as np, pandas as pd
from data import Base
import engine, full
B = Base(); dates = pd.DatetimeIndex(B.dates)
D = pd.read_pickle(LAB / 'cache/tld_score.pkl')
xo = full.FullSim(engine.load_spec('x'), B); xh = full.FullSim(engine.load_spec('x_dh5'), B)
rdset = set(xo.rd)
LX = {t: set(xo.lists(t)) for t in D.t.unique() if t in rdset}; LH = {t: set(xh.lists(t)) for t in D.t.unique() if t in rdset}
print('取樣日與 X1 換股日相同的比例', np.mean([t in rdset for t in D.t.unique()]))
D = D[D.t.isin(list(LX))].copy()
D['inX'] = [j in LX[t] for t, j in zip(D.t, D.j)]; D['inH'] = [j in LH[t] for t, j in zip(D.t, D.j)]
D['grp'] = np.select([D.分數5 >= 4, D.分數5 >= 2], ['4–5 分', '2–3 分'], '0–1 分')
out = [f'# O-104 O-103 計分（T_ld 池，奇數）與 X1 名單重疊（同一換股日；{len(D):,} 筆）\n']
t = D.groupby('分數5').agg(筆數=('j', 'size'), 在X1原版=('inX', 'mean'), 在X1主候選=('inH', 'mean'))
out.append('## 依分數：在 X1 名單內的比例\n' + t.to_markdown(floatfmt='.3f'))
hi = D[D.分數5 >= 2]
out.append(f'\n**2 分以上**：{len(hi):,} 筆、每月平均 {hi.groupby("t").size().mean():.1f} 檔；在 X1 原版 {hi.inX.mean():.1%}、在 X1 主候選 {hi.inH.mean():.1%}。')
xs_n = pd.Series({t: len(v) for t, v in LX.items()}); xh_n = pd.Series({t: len(v) for t, v in LH.items()})
odd_share = pd.Series({t: np.mean([B.keys[j][-1] in '13579' for j in v]) if len(v) else np.nan for t, v in LX.items()})
out.append(f'同期 X1 原版名單每月平均 {xs_n.mean():.1f} 檔、主候選 {xh_n.mean():.1f} 檔（全部代碼；奇數約一半）。反向看：X1 主候選（奇數）有多少在 T_ld 池且 ≥2 分 → 見下表。')
# 反向：X1 主候選奇數中，有多少在 T_ld 池、幾分
rev = []
for t, v in LH.items():
    sub = D[D.t == t].set_index('j')
    for j in v:
        if not B.keys[j][-1] in '13579': continue
        rev.append(dict(t=t, inpool=j in sub.index, score=sub.loc[j, '分數5'] if j in sub.index else np.nan))
R = pd.DataFrame(rev)
out.append(f'\nX1 主候選（奇數）{len(R):,} 筆：在 T_ld 池 {R.inpool.mean():.1%}；在池內者分數分布 ' + '、'.join(f'{int(k)} 分 {v:.0%}' for k, v in R.score.value_counts(normalize=True).sort_index().items()))
def st(x): return pd.Series({'筆數': len(x), '50日超額': x.x50.mean(), '同日去均值': x.xd50.mean(), '左尾': x.ltl.mean(), '右尾': x.rtl.mean(), '2005–15': x[x.期 == '2005–15'].x50.mean(), '2016–24': x[x.期 == '2016–24'].x50.mean()})
g = D.groupby(['grp', 'inX']).apply(st)
out.append('\n## 表現：依分數組 × 是否在 X1 原版名單\n' + g.to_markdown(floatfmt='.3f'))
g2 = D.groupby(['grp', 'inH']).apply(st)
out.append('\n## 表現：依分數組 × 是否在 X1 主候選\n' + g2.to_markdown(floatfmt='.3f'))
# 不含 R4 的 2 分以上（排除 X1 核心條件）
nr = D[(~D.R4)]
out.append('\n## 拿掉 R4 後（R4 不成立的股票），其餘 4 因子計分\n' + nr.assign(s4=nr[['DH', 'ST', 'RT', 'GM']].sum(1)).groupby('s4').apply(st).to_markdown(floatfmt='.3f'))
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_TLD計分與X1重疊.md', 'w').write(txt)
