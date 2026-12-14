# 觀察（奇數 QT）：①QT 組合與 X1／合併版／T2／T1 的相關與互補 ②QT 距高廣度是否為大盤領先訊號
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab'); sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C = d.C; um = wb._mask(wb.universe(min_amt_q=0.2)); T = d.T; odd = d.parity == 1; dates = pd.DatetimeIndex(d.dates)
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy()
SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
DH = C / pd.DataFrame(C).rolling(50, min_periods=45).max().to_numpy() - 1; ok = np.isfinite(SP) & np.isfinite(AP)
U = um & odd[None, :]
QT = ok & (((SP >= 10) & (AP < 2.5)) | ((SP >= 30) & (SP < 50) & (AP >= 2.5) & (AP < 4.26))) & U; QH = QT & (DH >= -.03)
O, LUL = d.Ofill, d.LUL; rd = list(wb._sample_idx('2005-01-01', '2024-11-24', 'M'))
def port(M, N):
    w_old = pd.Series(dtype=float); rets = []
    for a_, t in enumerate(rd[:-1]):
        t2 = rd[a_ + 1]; js = [j for j in np.nonzero(M[t])[0] if not LUL[t + 1, j] and O[t + 1, j] > 0]; n = len(js)
        w = pd.Series(1.0 / max(n, N), index=js) if n else pd.Series(dtype=float)
        r = np.where(np.isfinite(O[t2 + 1, js] / O[t + 1, js] - 1), O[t2 + 1, js] / O[t + 1, js] - 1, 0.0) if n else np.array([])
        g = float((w.values * r).sum()); rets.append(g - w.sub(w_old, fill_value=0).abs().sum() * .0077 / 2)
        w_old = w * (1 + pd.Series(r, index=js)) / (1 + g) if n else w
    return pd.Series(rets, index=dates[rd[:-1]].to_period('M'))
qt = port(QH, 20)
# 既有策略日報酬 → 月
def load(f, nm):
    z = np.load(LAB / f, allow_pickle=True); i = list(z['names']).index(nm)
    s = pd.Series(z['values'][:, i], index=pd.to_datetime(z['dates'], unit='D')); return s.groupby(s.index.to_period('M')).apply(lambda x: (1 + x).prod() - 1)
S = pd.DataFrame({'QT∩距高（N=20）': qt, '合併版（T2 60%＋T1 40%）': load('results/L163/series.npz', 'merge_A'), 'T2': load('results/L163/series.npz', 'X_A'),
                  'T1': load('results/L163/series.npz', 'V_A'), 'X1 原版': load('results/L171/series.npz', 'X E1')})
tx = pd.Series(d.taiex_tr, index=dates); S['加權報酬指數'] = tx.groupby(tx.index.to_period('M')).last().pct_change()
S = S.loc['2005-02':'2024-10'].dropna()
out = [f'# ① QT∩距高（N=20，奇數月換股）與既有策略月報酬（{S.index[0]}～{S.index[-1]}，{len(S)} 個月）\n', '## 月報酬相關\n' + S.corr().to_markdown(floatfmt='.2f')]
for p, (a, b) in {'2005–15': ('2005', '2015'), '2016–24': ('2016', '2024')}.items():
    out.append(f'\n## {p} 相關（QT 對各策略）\n' + S.loc[a:b].corr().iloc[0, 1:].to_frame('相關').T.to_markdown(floatfmt='.2f'))
X = S.drop(columns='加權報酬指數'); ex = X.sub(S['加權報酬指數'], axis=0)
out.append('\n## 超額（減加權報酬）相關\n' + ex.corr().to_markdown(floatfmt='.2f'))
Y = (1 + S).groupby(S.index.year).prod() - 1
out.append('\n## 逐年報酬\n' + Y.T.to_markdown(floatfmt='+.0%'))
lag = [2009, 2010, 2019, 2020]; lead = [2007, 2008, 2011, 2013, 2017, 2022]
out.append('\n## QT 落後年 vs 領先年（平均年報酬）\n' + pd.DataFrame({'QT 落後年（2009、2010、2019、2020）': Y.loc[lag].mean(), 'QT 領先年（2007、2008、2011、2013、2017、2022）': Y.loc[lead].mean()}).T.to_markdown(floatfmt='+.1%'))
# 組合：合併版 + QT、X1 + QT
def st(r):
    o = {}
    for nm, (a, b) in {'2005–15': ('2005', '2015'), '2016–24': ('2016', '2024')}.items():
        x = r.loc[a:b]; eq = (1 + x).cumprod(); cg = eq.iloc[-1] ** (12 / len(x)) - 1; md = (eq / eq.cummax() - 1).min(); o[nm] = f'{cg:+.1%}｜{md:.1%}｜{cg / -md:.2f}'
    return o
mix = {'合併版': S['合併版（T2 60%＋T1 40%）'], 'QT': S['QT∩距高（N=20）'], '合併版 50%＋QT 50%': .5 * S['合併版（T2 60%＋T1 40%）'] + .5 * S['QT∩距高（N=20）'],
       'X1 原版': S['X1 原版'], 'X1 50%＋QT 50%': .5 * S['X1 原版'] + .5 * S['QT∩距高（N=20）'], '合併版 1/3＋X1 1/3＋QT 1/3': (S['合併版（T2 60%＋T1 40%）'] + S['X1 原版'] + S['QT∩距高（N=20）']) / 3}
out.append('\n## 月再平衡組合（月資料，年化｜回撤｜Calmar；QT 為奇數樣本內、其他為全部代碼）\n' + pd.DataFrame({k: st(v) for k, v in mix.items()}).T.to_markdown())
# ② 領先訊號？週資料
wk = pd.Series(np.arange(T), index=dates); m_ = (wk.index >= '2005-01-01') & (wk.index <= '2024-11-24'); wk = wk[m_].groupby(wk[m_].index.to_period('W')).last()
W = pd.DataFrame({'QH占比': QH[wk.values].sum(1) / U[wk.values].sum(1), 'QT占比': QT[wk.values].sum(1) / U[wk.values].sum(1)}, index=dates[wk.values])
W['比例'] = QH[wk.values].sum(1) / np.maximum(QT[wk.values].sum(1), 1); W['mk'] = tx.loc[W.index].values
for h in (4, 13): W[f'後{h}週'] = W.mk.shift(-h) / W.mk - 1; W[f'前{h}週'] = W.mk / W.mk.shift(h) - 1
W['QH占比4週變化'] = W.QH占比 - W.QH占比.shift(4)
res = []
for k in ('QH占比', 'QT占比', 'QH占比4週變化'):
    for col in ('前4週', '前13週', '後4週', '後13週'):
        x = W[[k, col]].dropna(); res.append((k, col, x.corr(method='spearman').iloc[0, 1]))
out.append('\n# ② QT／距高廣度是領先還是落後？（週資料、奇數；Spearman 相關）\n' + pd.DataFrame(res, columns=['指標', '大盤報酬', '相關']).pivot(index='指標', columns='大盤報酬', values='相關')[['前13週', '前4週', '後4週', '後13週']].to_markdown(floatfmt='.2f'))
cc = [(L, W['QH占比4週變化'].corr(W.mk.pct_change(4).shift(-L))) for L in range(-12, 13)]
out.append('\n## 交叉相關：QH 占比 4 週變化 vs 大盤 4 週報酬平移 L 週（L>0＝大盤在後＝指標領先）\n' + pd.DataFrame(cc, columns=['L', '相關']).set_index('L').T.to_markdown(floatfmt='.2f'))
W['q'] = pd.qcut(W['QH占比4週變化'], 5, labels=['急降', '降', '平', '升', '急升'])
W['期'] = np.where(W.index < '2016-01-01', '2005–15', '2016–24')
out.append('\n## 依 QH 占比 4 週變化五分位：大盤前後報酬（平均）\n' + W.groupby('q', observed=True)[['前13週', '前4週', '後4週', '後13週']].mean().to_markdown(floatfmt='+.2%'))
out.append('\n## 同上，分兩期（後 13 週）\n' + W.groupby(['期', 'q'], observed=True)['後13週'].mean().unstack().to_markdown(floatfmt='+.2%'))
txt = '\n'.join(out); print(txt); os.makedirs('out_qt', exist_ok=True); open('out_qt/結果_相關與領先.md', 'w').write(txt)
