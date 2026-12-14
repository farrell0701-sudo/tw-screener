# 觀察（奇數）：VZ 區內距 50 日高的分辨力；大盤多空下 VZ 訊號數量與表現
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C = d.C; um = wb._mask(wb.universe(min_amt_q=0.2))
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy()
SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
H50 = pd.DataFrame(C).rolling(50, min_periods=45).max().to_numpy(); DH = C / H50 - 1
BULL = np.asarray(wb.f('mkt_bull').a, bool); A200 = np.asarray(wb.f('mkt_above_ma', n=200).a, bool)
f60 = wb._fwd(60); b60 = np.nanmean(np.where(um, f60, np.nan), 1)
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); rows = []
for t in idx:
    js = np.nonzero((d.parity == 1) & um[t] & np.isfinite(SP[t]) & np.isfinite(AP[t]) & np.isfinite(f60[t]))[0]
    for j in js: rows.append((t, j, SP[t, j], AP[t, j], DH[t, j], f60[t, j] - b60[t], f60[t, j] - .0077))
D = pd.DataFrame(rows, columns=['t', 'j', 'sp', 'ap', 'dh', 'x60', 'r60']); D['date'] = d.dates[D.t]; D['期'] = np.where(D.date < '2016-01-01', '2005–15', '2016–24')
D['VZ'] = ((D.sp >= 10) & (D.ap < 2.5)) | ((D.sp >= 30) & (D.sp < 50) & (D.ap >= 2.5) & (D.ap < 4.26))
D['位置'] = np.where(D.VZ, 'VZ', np.where(D.sp >= 10, 'VZ 外、價差≥10%', '價差<10%'))
D['距高'] = pd.cut(D.dh, [-1, -.15, -.07, -.03, -1e-9, 1], labels=['>15%', '7～15%', '3～7%', '0～3%', '在高點'])
def agg(g): return pd.Series({'筆數': len(g), '60日超額': g.x60.mean(), '左尾': (g.r60 <= -.2).mean(), '右尾': (g.r60 >= .3).mean(), '2005–15': g[g.期 == '2005–15'].x60.mean(), '2016–24': g[g.期 == '2016–24'].x60.mean()})
out = ['# ① 距 50 日高 × 位置（奇數、每月取樣）\n']
for m in ('60日超額', '左尾', '筆數', '2005–15', '2016–24'):
    out.append(f'\n## {m}\n' + D.groupby(['位置', '距高'], observed=True).apply(agg)[m].unstack().to_markdown(floatfmt='.3f'))
rng = np.random.default_rng(1); res = []
for z in ['VZ', 'VZ 外、價差≥10%', '價差<10%']:
    g = D[D.位置 == z]; yr = g.date.dt.year; ys = np.unique(yr); by = {y: g[yr == y] for y in ys}
    def dif(x): return x[x.dh >= -.03].x60.mean() - x[x.dh < -.03].x60.mean()
    bs = [dif(pd.concat([by[y] for y in rng.choice(ys, len(ys))])) for _ in range(500)]
    res.append((z, (g.dh >= -.03).mean(), dif(g), np.quantile(bs, .025), np.quantile(bs, .975), dif(g[g.期 == '2005–15']), dif(g[g.期 == '2016–24'])))
out.append('\n## 距高 ≤3% − 距高 >3%（年區塊 95%）\n' + pd.DataFrame(res, columns=['位置', '距高≤3%占比', '差', '下界', '上界', '2005–15', '2016–24']).to_markdown(index=False, floatfmt='.4f'))
# ② 大盤多空
D['多空點'] = np.where(BULL[D.t], '多頭', '空頭'); D['200MA'] = np.where(A200[D.t], '200MA 上', '200MA 下')
mo = D.groupby('t').agg(VZ數=('VZ', 'sum'), 股池=('VZ', 'size')); mo['VZ占比'] = mo.VZ數 / mo.股池; mo['多空點'] = np.where(BULL[mo.index], '多頭', '空頭'); mo['200MA'] = np.where(A200[mo.index], '200MA 上', '200MA 下')
for k in ('多空點', '200MA'):
    out.append(f'\n# ② 依{k}：每月 VZ 檔數與占比（奇數）\n' + mo.groupby(k).agg(月數=('VZ數', 'size'), VZ檔數中位=('VZ數', 'median'), VZ檔數平均=('VZ數', 'mean'), VZ占比平均=('VZ占比', 'mean'), 零檔月份=('VZ數', lambda s: (s == 0).mean())).to_markdown(floatfmt='.3f'))
    out.append(f'\n## 依{k}：VZ vs 其他 60 日超額\n' + D.groupby([k, 'VZ']).apply(agg)[['筆數', '60日超額', '左尾', '右尾']].to_markdown(floatfmt='.3f'))
txt = '\n'.join(out); print(txt); os.makedirs('out_vz', exist_ok=True); open('out_vz/結果.md', 'w').write(txt)
# 圖：VZ 占比時間序列 vs 加權報酬指數，空頭底色
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9, 'axes.spines.top': False})
fig, a = plt.subplots(figsize=(14, 4.6)); dt = d.dates[mo.index]
a.bar(dt, mo.VZ占比 * 100, width=25, color=np.where(mo.多空點 == '多頭', '#257de0', '#f47230'), label='VZ 占股池比例（藍＝多空點多頭月、橘＝空頭月）')
a.set_ylabel('VZ 占股池（%）'); b = a.twinx(); tr = pd.Series(d.taiex_tr, index=d.dates).loc[dt.min():dt.max()]
b.plot(tr.index, tr.values, color='#222', lw=1.1, label='加權報酬指數（右軸，對數）'); b.set_yscale('log'); b.set_yticks([])
a.legend(loc='upper left', frameon=False, fontsize=8); b.legend(loc='upper center', frameon=False, fontsize=8)
a.set_title('VZ 訊號數量隨大盤變化（奇數代碼、每月第一個交易日）', loc='left')
fig.tight_layout(); fig.savefig('out_vz/fig_vz_regime.png', dpi=140)
