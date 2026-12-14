# 觀察：X2 兩因子 vs X1 主候選（x_dh5）在空頭／弱年的持股差異與原因（全部代碼；策略診斷，不產生規則）
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
sys.path.insert(0, str(LAB / 'workbench'))
import numpy as np, pandas as pd
from data import Base
import engine, full
from L191 import CapSim
import wb
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
dd = wb._d()
B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N; assert list(B.keys) == list(dd.keys)
ind = np.asarray(dd.industry, dtype=object)
S = dict(engine.load_spec('x_dh5'), start='2010-01-01', filters=[], pool={'factor': 'R4M', 'top_pct': 0.10, 'min_universe': 50})
sim = CapSim(S, B, 10); U = sim.U
R4 = np.asarray(B.get('R4M'), np.float64); DH = np.asarray(B.get('DHC250'), np.float64)
MC = np.asarray(wb._shares()[0], np.float64) * dd.C; ATR = np.asarray(wb.f('atrp', n=20).a, np.float64)
xs = full.FullSim(engine.load_spec('x_dh5'), B)
CA = np.asarray(B.F['CA'], np.float64); Cf = np.asarray(B.get('CAff'), np.float64); Cv = np.where(np.asarray(B.F['VALID'], bool) & (Cf > 0), Cf, np.nan)
Cff = pd.DataFrame(Cv).ffill().to_numpy()
rd = [t for t in sim.rd if d[t] >= pd.Timestamp('2010-01-01') and d[t] <= pd.Timestamp('2024-11-24')]
trp = pd.Series(B.get('TAIEX_TR_RET'), index=d)
rows = []; names = []
for a, t in enumerate(rd[:-1]):
    t1 = rd[a + 1]; jj = np.nonzero(U[t])[0]
    f = pd.DataFrame({'a': R4[t, jj], 'b': DH[t, jj]}, index=jj).dropna()
    if len(f) < 200: continue
    rk = f.rank(pct=True); comp = rk.mean(axis=1); top = comp.sort_values(ascending=False).index[:10].to_numpy()
    xl = np.asarray(xs.lists(t)); both = set(top) & set(xl); o2 = [j for j in top if j not in both]; ox = [j for j in xl if j not in both]
    r = lambda j: Cff[t1, j] / Cff[t, j] - 1
    mk = (1 + trp.iloc[t + 1:t1 + 1]).prod() - 1
    R2 = np.mean([r(j) for j in top]); RX = (np.sum([r(j) for j in xl]) / max(len(xl), 10)) if len(xl) else 0.0
    rows.append(dict(date=d[t], n_x=len(xl), n_both=len(both), r2=R2, rx=RX, mkt=mk,
                     r_both=np.mean([r(j) for j in both]) if both else np.nan, r_o2=np.mean([r(j) for j in o2]) if o2 else np.nan,
                     r_ox=np.mean([r(j) for j in ox]) if ox else np.nan, n_o2=len(o2)))
    for g, js in (('兩者', both), ('只兩因子', o2), ('只X1', ox)):
        for j in js:
            names.append(dict(date=d[t], g=g, code=B.keys[j], ind=ind[j], r=r(j), r4p=rk.a.get(j, np.nan), dhp=rk.b.get(j, np.nan), dh=DH[t, j],
                              mcp=pd.Series(MC[t, jj]).rank(pct=True).to_numpy()[np.searchsorted(jj, j)] if j in set(jj) else np.nan, atr=ATR[t, j] if ATR is not None else np.nan))
R = pd.DataFrame(rows).set_index('date'); NM = pd.DataFrame(names)
R['yr'] = R.index.year; NM['yr'] = NM.date.dt.year
out = ['# X2 兩因子 vs X1 主候選：每月持股差異（固定名單、不含略過、收盤到收盤、未扣成本；全部代碼）\n']
# 年度拆解：兩因子 − X1 ＝ 現金效果（X1 不足 10 檔）＋ 選股差
R['cash_x'] = 1 - R.n_x.clip(upper=10) / 10
yr = R.groupby('yr').agg(兩因子=('r2', lambda x: (1 + x).prod() - 1), X1=('rx', lambda x: (1 + x).prod() - 1), 大盤=('mkt', lambda x: (1 + x).prod() - 1),
                          X1平均檔數=('n_x', 'mean'), 重疊檔數=('n_both', 'mean'), X1現金=('cash_x', 'mean'))
out.append('## 年度（簡化重算；與回測路徑平均略有差異）\n' + yr.to_markdown(floatfmt='.3f'))
for y in (2011, 2015, 2018, 2022):
    X = R[R.yr == y]
    out.append(f'\n## {y} 逐月\n' + X[['n_x', 'n_both', 'r2', 'rx', 'mkt', 'r_both', 'r_o2', 'r_ox']].to_markdown(floatfmt='.3f'))
    G = NM[NM.yr == y].groupby('g').agg(筆數=('r', 'size'), 平均報酬=('r', 'mean'), 營收百分位=('r4p', 'median'), 距高百分位=('dhp', 'median'),
                                        距250日高=('dh', 'median'), 市值百分位=('mcp', 'median'), ATR=('atr', 'median'))
    out.append(f'\n### {y} 三類持股特徵（中位數）\n' + G.to_markdown(floatfmt='.3f'))
    ti = NM[(NM.yr == y) & (NM.g == '只兩因子')].groupby('ind').agg(筆數=('r', 'size'), 平均=('r', 'mean')).sort_values('筆數', ascending=False).head(6)
    tx = NM[(NM.yr == y) & (NM.g == '只X1')].groupby('ind').agg(筆數=('r', 'size'), 平均=('r', 'mean')).sort_values('筆數', ascending=False).head(6)
    out.append(f'\n### {y} 只兩因子的產業前 6\n' + ti.to_markdown(floatfmt='.3f') + f'\n\n### {y} 只X1 的產業前 6\n' + tx.to_markdown(floatfmt='.3f'))
# 全期：三類
G = NM.groupby('g').agg(筆數=('r', 'size'), 平均報酬=('r', 'mean'), 營收百分位=('r4p', 'median'), 距高百分位=('dhp', 'median'), 距250日高=('dh', 'median'), 市值百分位=('mcp', 'median'), ATR=('atr', 'median'))
out.append('\n## 全期 2010～2024-11 三類持股\n' + G.to_markdown(floatfmt='.3f'))
# 大盤 200 日線下的月份：X1 檔數 vs 兩因子
tx_ = (1 + trp.fillna(0)).cumprod(); below = (tx_ < tx_.rolling(200).mean()).shift(1)
R['below'] = below.reindex(R.index).to_numpy()
out.append('\n## 依大盤 200 日線（換股日前一日）\n' + R.groupby('below').agg(月數=('r2', 'size'), 兩因子月均=('r2', 'mean'), X1月均=('rx', 'mean'), 大盤月均=('mkt', 'mean'), X1檔數=('n_x', 'mean')).to_markdown(floatfmt='.4f'))
txt = '\n'.join(out); print(txt); Path('out_regime').mkdir(exist_ok=True); open('out_regime/結果_X2空頭年.md', 'w').write(txt)
NM.to_pickle(LAB / 'cache/x2_bear_NM.pkl'); R.to_pickle(LAB / 'cache/x2_bear_R.pkl')
