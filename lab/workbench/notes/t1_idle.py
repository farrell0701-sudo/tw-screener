# 觀察 O-088：T1（舊 V4.1）閒置現金——閒置原因拆開，以及閒置期間 T2、X1 主候選、大盤的表現（同期與之後）
import sys
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import numpy as np, pandas as pd
from data import Base
import engine, full
from rank import RankSim
B = Base(); d = pd.DatetimeIndex(B.dates); T = len(d)
END = pd.Timestamp('2024-11-24'); NP = 20
s1 = RankSim(engine.load_spec('v41'), B); RK = np.asarray(s1.RK); blk = np.asarray(s1.block, bool); bear = np.asarray(s1.flags['BEAR_MODE'], bool)
ncand = np.isfinite(RK).sum(1)
R1 = [s1.path(p) for p in range(NP)]
ex1 = pd.concat([x for _, _, x in R1], axis=1).reindex(d)
r1 = pd.concat([r for r, _, _ in R1], axis=1).reindex(d).mean(1)
s2 = RankSim(engine.load_spec('x1'), B); R2 = [s2.path(p) for p in range(NP)]
r2 = pd.concat([r for r, _, _ in R2], axis=1).reindex(d).mean(1); ex2 = pd.concat([x for _, _, x in R2], axis=1).reindex(d).mean(1)
xs = full.FullSim(engine.load_spec('x_dh5'), B); r3 = pd.concat([xs.path(p, 1000, end=str(END.date()))[0] for p in range(NP)], axis=1).reindex(d).mean(1)
tr = pd.Series(B.get('TAIEX_TR_RET'), index=d).fillna(0)
ti = (1 + tr).cumprod(); b200 = (ti < ti.rolling(200).mean()).shift(1).fillna(False).to_numpy()
# 每條路徑每日：閒置比例＋原因（看前一日決策）
rows = []
pv = np.r_[0, np.arange(T - 1)]  # 前一日索引
for p in range(NP):
    e = ex1[p].to_numpy(); ok = np.isfinite(e) & (d >= '2005-03-01') & (d <= END)
    idle = np.where(ok, 1 - e, np.nan)
    emp = np.rint(idle * 4)
    rs = np.where(blk[pv], 'A IAKF 禁止進場',
         np.where(ncand[pv] == 0, 'B 沒有任何候選',
         np.where(ncand[pv] < emp, 'C 候選少於空位', 'D 有候選仍空（出場當天／隨機略過／漲停）')))
    rows.append(pd.DataFrame(dict(t=d, p=p, idle=idle, why=rs))[ok])
D = pd.concat(rows); D = D[D.idle > 0.02]
tot = pd.concat(rows).idle.sum()
out = [f'# O-088 T1 閒置現金：原因與閒置期間其他策略表現（全部代碼、組合層無法奇偶切分；2005-03～2024-11-24；T1／T2／X1 各 {NP} 條路徑）\n']
E1 = ex1.loc['2005-03':END].mean(1)
out.append(f'T1 平均持股 {E1.mean():.0%}（2005–15 {E1[:"2015"].mean():.0%}、2016–24 {E1["2016":].mean():.0%}）；完全空手（<5%）天數 {(E1 < .05).mean():.0%}；滿倉（>90%）{(E1 > .9).mean():.0%}')
g = D.groupby('why').idle.sum() / tot
g2 = D.assign(per=np.where(D.t.dt.year <= 2015, '2005–15', '2016–24')).groupby(['per', 'why']).idle.sum().unstack(0)
g2 = g2 / g2.sum()
out.append('\n## 1. 閒置現金的原因（占全部閒置「現金×天數」）\n' + pd.concat([g.rename('全期'), g2], axis=1).to_markdown(floatfmt='.1%'))
# B 類再拆：大盤狀態
dd = pd.DataFrame(dict(t=d, nc=ncand, blk=blk, b200=b200, bear=bear))
Db = D.merge(dd, on='t')
out.append('\n### 各原因發生時：大盤 200 日線下比例、BEAR_MODE 比例\n' + Db.groupby('why').apply(lambda x: pd.Series({'閒置占比': x.idle.sum() / tot,
           '200 日線下': np.average(x.b200, weights=x.idle), 'BEAR_MODE': np.average(x.bear, weights=x.idle), '前一日候選數中位': x.nc.median()})).to_markdown(floatfmt='.2f'))
# 2 日層級：T1 平均閒置 × 其他策略同期
idle_d = (1 - ex1.mean(1)).loc['2005-03':END]
why_d = D.groupby(['t', 'why']).idle.sum().unstack(fill_value=0).reindex(idle_d.index, fill_value=0) / NP
dom = why_d.idxmax(1).where(idle_d > .1, '— 持股 ≥90%')
# 前瞻
def fwd(r, h): c = (1 + r.fillna(0)).cumprod(); return (c.shift(-h) / c - 1).loc[idle_d.index]
mdd60 = pd.Series([(ti.iloc[i:i + 61] / ti.iloc[i]).min() - 1 for i in range(T)], index=d).loc[idle_d.index]
F = pd.DataFrame(dict(idle=idle_d, dom=dom, T1=r1.loc[idle_d.index], T2=r2.loc[idle_d.index], X1=r3.loc[idle_d.index], 大盤=tr.loc[idle_d.index],
                      T2_20=fwd(r2, 20), X1_20=fwd(r3, 20), 大盤_20=fwd(tr, 20), T2_60=fwd(r2, 60), X1_60=fwd(r3, 60), 大盤_60=fwd(tr, 60), dd60=mdd60, b200=b200[d.get_indexer(idle_d.index)]))
F['桶'] = pd.cut(F.idle, [-1, .1, .4, .7, .95, 1.01], labels=['持股≥90%', '閒置 10–40%', '閒置 40–70%', '閒置 70–95%', '幾乎全空'])
def agg(x):
    return pd.Series({'天數占比': len(x) / len(F), 'T1 同期年化': x.T1.mean() * 252, 'T2 同期年化': x.T2.mean() * 252, 'X1 同期年化': x.X1.mean() * 252, '大盤 同期年化': x.大盤.mean() * 252,
                      'T2 之後20日': x.T2_20.mean(), 'X1 之後20日': x.X1_20.mean(), '大盤 之後20日': x.大盤_20.mean(), 'T2 之後60日': x.T2_60.mean(), 'X1 之後60日': x.X1_60.mean(),
                      '大盤 之後60日': x.大盤_60.mean(), '之後60日大盤跌≥10%': (x.dd60 <= -.10).mean(), '200日線下': x.b200.mean()})
for col, ttl in (('桶', '依 T1 閒置程度'), ('dom', '依主要閒置原因（閒置 >10% 的日子）')):
    for per, X in (('全期', F), ('2005–15', F[:'2015']), ('2016–24', F['2016':])):
        out.append(f'\n## 2. {ttl}｜{per}\n' + X.groupby(col, observed=True).apply(agg).to_markdown(floatfmt='.3f'))
# 3 年度：T1 閒置 vs T2、X1、大盤年報酬
Y = pd.DataFrame({'T1 平均閒置': (1 - ex1.mean(1)).loc['2005':END].groupby(lambda x: x.year).mean()})
for k, s in (('T1', r1), ('T2', r2), ('X1', r3), ('大盤', tr)): Y[k] = s.loc['2005':END].groupby(lambda x: x.year).apply(lambda x: (1 + x).prod() - 1)
out.append('\n## 3. 年度\n' + Y.to_markdown(floatfmt='.1%'))
out.append(f'\n年度相關：T1 閒置 vs 大盤 {Y["T1 平均閒置"].corr(Y["大盤"]):.2f}、vs T2 {Y["T1 平均閒置"].corr(Y["T2"]):.2f}、vs X1 {Y["T1 平均閒置"].corr(Y["X1"]):.2f}')
# 4 借錢模擬（粗）：T1 閒置現金逐日放進 T2 或 X1（只算報酬，不含換手成本）
for k, s in (('T2', r2), ('X1', r3)):
    for nm, msk in (('全部閒置', F.idle > -1), ('排除 IAKF 禁止期', F.dom != 'A IAKF 禁止進場'), ('只在 200 日線上', ~F.b200.astype(bool))):
        add = (F.idle * s.loc[F.index] * msk).fillna(0)
        F[f'+{k}_{nm}'] = F.T1 + add
def met(r):
    e = (1 + r).cumprod(); ann = e.iloc[-1] ** (252 / len(r)) - 1; mdd = (e / e.cummax() - 1).min(); return f'{ann:+.1%}／{mdd:.1%}／{ann / -mdd:.2f}'
cols = ['T1'] + [c for c in F.columns if c.startswith('+')]
out.append('\n## 4. 粗算：T1 帳戶把閒置現金放進 T2／X1（日報酬相加，不含換手成本與名額限制；年化／回撤／Calmar）\n| 版本 | 2005–15 | 2016–20 | 2021–24-11 |\n|---|---|---|---|')
for c in cols:
    out.append(f'| {c} | ' + ' | '.join(met(F[c].loc[a:b]) for a, b in (('2005', '2015'), ('2016', '2020'), ('2021', END))) + ' |')
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_T1閒置.md', 'w').write(txt); F.to_pickle(LAB / 'cache/t1_idle.pkl')
