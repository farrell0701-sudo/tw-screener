# 觀察（奇數）：QT 週線檔數 vs 加權指數；QT∩距高≤3% 月換股粗略組合
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab'); sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C = d.C; um = wb._mask(wb.universe(min_amt_q=0.2)); T = d.T; odd = d.parity == 1
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy()
SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
DH = C / pd.DataFrame(C).rolling(50, min_periods=45).max().to_numpy() - 1
ok = np.isfinite(SP) & np.isfinite(AP)
QT = ok & (((SP >= 10) & (AP < 2.5)) | ((SP >= 30) & (SP < 50) & (AP >= 2.5) & (AP < 4.26))) & um & odd[None, :]
QH = QT & (DH >= -.03)
dates = pd.DatetimeIndex(d.dates); END = pd.Timestamp('2024-11-24'); BEG = pd.Timestamp('2005-01-01')
# ① 週線
wk = pd.Series(np.arange(T), index=dates); wk = wk[(wk.index >= BEG) & (wk.index <= END)].groupby(wk[(wk.index >= BEG) & (wk.index <= END)].index.to_period('W')).last()
W = pd.DataFrame({'QT': QT[wk.values].sum(1), 'QT距高≤3%': QH[wk.values].sum(1), '股池': (um & odd[None, :])[wk.values].sum(1)}, index=dates[wk.values])
tx = pd.Series(d.taiex_tr, index=dates).loc[W.index]
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9, 'axes.spines.top': False})
fig, a = plt.subplots(figsize=(15, 5))
a.fill_between(W.index, W.QT, color='#9fc5f0', lw=0, label='QT 檔數'); a.plot(W.index, W['QT距高≤3%'], color='#1f5fb4', lw=1.2, label='其中距 50 日高 ≤3%')
a.set_ylabel('檔數（奇數代碼、週末）'); b = a.twinx(); b.plot(tx.index, tx.values, color='#222', lw=1.2, label='加權報酬指數（右軸，對數）'); b.set_yscale('log'); b.set_yticks([]); b.spines['top'].set_visible(False)
h1, l1 = a.get_legend_handles_labels(); h2, l2 = b.get_legend_handles_labels(); a.legend(h1 + h2, l1 + l2, loc='upper left', frameon=False, fontsize=8.5)
a.set_title('QT 穩勢區訊號數量（週）vs 加權報酬指數｜奇數代碼、2005-01～2024-11-24', loc='left'); a.set_xlim(W.index[0], W.index[-1])
fig.tight_layout(); os.makedirs('out_qt', exist_ok=True); fig.savefig('out_qt/fig_qt_weekly.png', dpi=140)
# ② 月換股粗略組合
O = d.Ofill; LUL = d.LUL
rd = [t for t in wb._sample_idx('2005-01-01', '2024-11-24', 'M')]
def port(M, N):
    w_old = pd.Series(dtype=float); rets = []; expo = []
    for a_, t in enumerate(rd[:-1]):
        t2 = rd[a_ + 1]; js = [j for j in np.nonzero(M[t])[0] if not LUL[t + 1, j] and O[t + 1, j] > 0]
        n = len(js); w = pd.Series(1.0 / max(n, N), index=js) if n else pd.Series(dtype=float)
        r = (O[t2 + 1, js] / O[t + 1, js] - 1) if n else np.array([])
        r = np.where(np.isfinite(r), r, 0.0)
        turn = w.sub(w_old, fill_value=0).abs().sum(); cost = turn * .0077 / 2
        rets.append(float((w.values * r).sum()) - cost); expo.append(w.sum())
        w_old = w * (1 + pd.Series(r, index=js)) / (1 + float((w.values * r).sum())) if n else w
    return pd.Series(rets, index=dates[rd[:-1]]), pd.Series(expo, index=dates[rd[:-1]])
U = um & odd[None, :]
def ewu():
    rr = []
    for a_, t in enumerate(rd[:-1]):
        t2 = rd[a_ + 1]; js = np.nonzero(U[t])[0]; r = O[t2 + 1, js] / O[t + 1, js] - 1; rr.append(np.nanmean(r))
    return pd.Series(rr, index=dates[rd[:-1]])
mtx = pd.Series([pd.Series(d.taiex_tr).iloc[rd[a_ + 1] + 1] / pd.Series(d.taiex_tr).iloc[t + 1] - 1 for a_, t in enumerate(rd[:-1])], index=dates[rd[:-1]])
A200 = np.asarray(wb.f('mkt_above_ma', n=200).a, bool)
def stats(r, e=None):
    o = {}
    for nm, (s, t) in {'2005–15': ('2005', '2015'), '2016–24': ('2016', '2024'), '全期': ('2005', '2024')}.items():
        x = r.loc[s:t]; eq = (1 + x).cumprod(); yrs = len(x) / 12; cagr = eq.iloc[-1] ** (1 / yrs) - 1; mdd = (eq / eq.cummax() - 1).min()
        o[nm] = f'{cagr:+.1%}｜{mdd:.1%}｜{cagr / -mdd:.2f}'
    if e is not None:
        bear = ~A200[np.array(rd[:-1])]
        o['平均持股比例（多頭／200MA 下）'] = f'{e[~bear].mean():.0%}／{e[bear].mean():.0%}'
    return o
res = {}
for nm, M, N in (('QT∩距高≤3%，N=10', QH, 10), ('QT∩距高≤3%，N=20', QH, 20), ('QT 全部，N=20', QT, 20), ('QT 全部，N=40', QT, 40)):
    r, e = port(M, N); res[nm] = stats(r, e); res[nm]['月均持股檔數'] = f'{QH[rd].sum(1).mean() if M is QH else QT[rd].sum(1).mean():.0f}'
    if nm == 'QT∩距高≤3%，N=20': R20 = r
res['奇數股池等權（每月全額）'] = stats(ewu()); res['加權報酬指數'] = stats(mtx)
out = '# QT 月換股粗略組合（奇數、每月第一個交易日隔日開盤換股、每檔 1/max(n,N)、不足留現金、成本按權重變動 ×0.77%÷2；無停損；下市未特別處理）\n格式：年化｜最大回撤｜Calmar（月資料）\n\n' + pd.DataFrame(res).T.to_markdown()
yr = R20.groupby(R20.index.year).apply(lambda x: (1 + x).prod() - 1); ty = mtx.groupby(mtx.index.year).apply(lambda x: (1 + x).prod() - 1)
out += '\n\n## QT∩距高≤3%（N=20）逐年 vs 加權報酬指數\n' + pd.DataFrame({'QT∩距高': yr, '加權報酬': ty, '差': yr - ty}).T.to_markdown(floatfmt='+.1%')
print(out); open('out_qt/結果.md', 'w').write(out)
fig, a = plt.subplots(figsize=(14, 4.5))
for nm, M, N, c in (('QT∩距高≤3%（N=20）', QH, 20, '#1f5fb4'), ('QT 全部（N=40）', QT, 40, '#9fc5f0')):
    r, _ = port(M, N); a.plot((1 + r).cumprod(), color=c, lw=1.8, label=nm)
a.plot((1 + mtx).cumprod(), color='#222', lw=1.2, label='加權報酬指數'); a.plot((1 + ewu()).cumprod(), color='#999', lw=1, ls='--', label='奇數股池等權')
a.set_yscale('log'); a.legend(frameon=False, fontsize=8.5); a.set_title('QT 月換股粗略組合淨值（奇數代碼、對數）', loc='left'); a.spines['top'].set_visible(False); a.spines['right'].set_visible(False)
fig.tight_layout(); fig.savefig('out_qt/fig_qt_port.png', dpi=140)
