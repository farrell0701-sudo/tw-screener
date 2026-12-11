# 觀察（觀察期，奇數代碼，每月第一個交易日 2005-01～2024-08，全部股池股票，不限 T_ld）：價差％ × ATR％ 二維；趨勢確認；規則比較
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
um = wb._mask(wb.universe(min_amt_q=0.2)); C = d.C; TL = np.asarray(wb.f('tld').a, np.float64)
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy()
SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
A120 = np.asarray(wb.f('atrp', n=120).a, np.float64) * 100
f60 = wb._fwd(60); b60 = np.nanmean(np.where(um, f60, np.nan), axis=1)
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); rows = []
for t in idx:
    js = np.nonzero(um[t] & np.isfinite(SP[t]) & np.isfinite(AP[t]) & np.isfinite(f60[t]) & np.isfinite(TL[t]))[0]
    for j in js: rows.append((t, j, SP[t, j], AP[t, j], AP[t, j] / A120[t, j], TL[t, j], f60[t, j] - b60[t], f60[t, j] - 0.0077))
D = pd.DataFrame(rows, columns=['t', 'j', 'sp', 'atr', 'vchg', 'tld', 'x60', 'r60']); D['date'] = d.dates[D.t]
SB = [-999, -10, 0, 5, 10, 20, 30, 50, 999]; SL = ['< −10%', '−10～0', '0～5', '5～10', '10～20', '20～30', '30～50', '50%+']
qa = D.atr.quantile([.2, .4, .6, .8]).to_list(); AB = [0] + qa + [99]; AL = [f'V{i}' for i in range(1, 6)]
D['價差帶'] = pd.cut(D.sp, SB, labels=SL); D['波動'] = pd.cut(D.atr, AB, labels=AL)
pv = D.pivot_table(index='價差帶', columns='波動', values='x60', aggfunc='mean', observed=True)
pn = D.pivot_table(index='價差帶', columns='波動', values='x60', aggfunc='size', observed=True)
pl = D.pivot_table(index='價差帶', columns='波動', values='r60', aggfunc=lambda s: (s <= -0.2).mean(), observed=True)
pw = D.pivot_table(index='價差帶', columns='波動', values='r60', aggfunc=lambda s: (s > 0).mean(), observed=True)
p1 = D[D.date <= '2015-12-31'].pivot_table(index='價差帶', columns='波動', values='x60', aggfunc='mean', observed=True)
p2 = D[D.date >= '2016-01-01'].pivot_table(index='價差帶', columns='波動', values='x60', aggfunc='mean', observed=True)
L_ = [f'# 價差％ × ATR％（全部股池股票、奇數、每月第一個交易日 2005-01～2024-08；ATR％ 五分位切點 ' + '、'.join(f'{v:.2f}%' for v in qa) + '）\n',
      '## 60 日超額\n' + pv.to_markdown(floatfmt='.3f'), '\n## 筆數\n' + pn.to_markdown(), '\n## 60 日跌 > 20%\n' + pl.to_markdown(floatfmt='.3f'), '\n## 60 日淨勝率\n' + pw.to_markdown(floatfmt='.3f'),
      '\n## 2005–15\n' + p1.to_markdown(floatfmt='.3f'), '\n## 2016–24\n' + p2.to_markdown(floatfmt='.3f')]
# 低波動（V1）內，依趨勢（T_ld）——檢查「T_ld 有確認趨勢的功能」
V1 = D[D.波動 == 'V1'].copy(); V1['T_ld 帶'] = pd.cut(V1.tld, [-99, -2, 0, 2, 4, 6, 8, 99], labels=['< −2', '−2～0', '0～2', '2～4', '4～6', '6～8', '8+'])
agg = lambda g: pd.Series({'筆數': len(g), '60日超額': g.x60.mean(), '60日淨勝率': (g.r60 > 0).mean(), '跌>20%': (g.r60 <= -0.2).mean(), '漲>30%': (g.r60 >= 0.3).mean(),
                           '2005–15': g[g.date <= '2015-12-31'].x60.mean(), '2016–24': g[g.date >= '2016-01-01'].x60.mean(), '每月檔數': g.groupby('t').size().mean()})
L_.append('\n## 最低波動 V1 內，依 T_ld（趨勢確認）\n' + V1.groupby('T_ld 帶', observed=True).apply(agg).to_markdown(floatfmt='.3f'))
# 波動收斂（ATR20÷ATR120）× 價差帶，限價差 > 0
U2 = D[D.sp > 0].copy(); U2['收斂'] = pd.qcut(U2.vchg, 3, labels=['收斂', '中', '擴張'])
L_.append('\n## 價差 > 0：價差帶 × 近期波動變化（ATR20÷ATR120 三分位）60 日超額\n' + U2.pivot_table(index='價差帶', columns='收斂', values='x60', aggfunc='mean', observed=True).to_markdown(floatfmt='.3f'))
# 規則比較
lowv = D.波動.isin(['V1', 'V2'])
R = {'T_ld ≥ 8': D.tld >= 8, 'T_ld ≥ 6': D.tld >= 6, '純低波動（V1，不看趨勢）': D.波動 == 'V1',
     '價差 10～50%＋低波動（V1–V2）': D.sp.between(10, 50) & lowv,
     '使用者規則：價差 5～20% 全做＋價差 ≥20% 只做低波動（V1–V2）': D.sp.between(5, 20) | ((D.sp >= 20) & lowv),
     '價差 5～50%＋低波動＋T_ld ≥ 4': D.sp.between(5, 50) & lowv & (D.tld >= 4)}
L_.append('\n## 規則比較\n' + pd.DataFrame({k: agg(D[v]) for k, v in R.items()}).T.to_markdown(floatfmt='.3f'))
txt = '\n'.join(L_); print(txt); open('out_tld6/結果_價差x波動.md', 'w').write(txt); D.to_pickle('/home/claude/tw-screener/lab/cache/spread_vol_grid.pkl')
# 圖
INK, INK2 = '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 8.5, 'axes.titlesize': 10})
from matplotlib.colors import LinearSegmentedColormap
cm = LinearSegmentedColormap.from_list('div', ['#f47230', '#f3f3f3', '#257de0'])
fig, ax = plt.subplots(1, 3, figsize=(15, 5.2))
def heat(a, M, title, fmt, norm, nmask=None):
    v = M.to_numpy(dtype=float); vc = np.ma.masked_invalid(np.where(nmask < 150, np.nan, v)) if nmask is not None else v
    cmap_ = (cm if norm is not None else plt.get_cmap('Oranges')).copy(); cmap_.set_bad('#ffffff'); im = a.imshow(vc, cmap=cmap_, norm=norm, aspect='auto')
    for i in range(v.shape[0]):
        for k in range(v.shape[1]):
            if np.isfinite(v[i, k]):
                small = nmask is not None and nmask[i, k] < 150
                a.text(k, i, fmt(v[i, k]) + ('*' if small else ''), ha='center', va='center', fontsize=7.5, color=INK if not small else INK2)
    a.set_xticks(range(v.shape[1]), [f'{c}\n{lo:.1f}～{hi:.1f}%' if hi < 90 else f'{c}\n> {lo:.1f}%' for c, lo, hi in zip(M.columns, AB[:-1], AB[1:])], fontsize=7)
    a.set_yticks(range(v.shape[0]), M.index, fontsize=8); a.set_title(title); a.set_xlabel('每日波動（ATR％ 五分位，左＝低）'); a.set_ylabel('價差％（EMA12−EMA200）÷EMA200')
nm = pn.reindex(index=pv.index, columns=pv.columns).to_numpy(dtype=float)
heat(ax[0], pv * 100, '60 日超額（%）', lambda x: f'{x:+.1f}', TwoSlopeNorm(0, -6, 6), nm)
heat(ax[1], pl * 100, '60 日跌 > 20% 比例（%）', lambda x: f'{x:.0f}', None, nm)
heat(ax[2], pw * 100 - 50, '60 日淨勝率 − 50（百分點）', lambda x: f'{x + 50:.0f}', TwoSlopeNorm(0, -12, 12), nm)
fig.suptitle('漲多不一定危險，漲多又波動大才危險：價差％ × 每日波動％｜奇數代碼、股池全部股票、每月第一個交易日 2005-01～2024-08', fontsize=11, x=0.01, ha='left', color=INK)
fig.text(0.01, 0.005, '隔日開盤進、持有 60 日；超額＝減同日股池平均（未扣成本）；勝率與尾部為扣成本 0.77% 淨報酬。* ＝筆數 < 150。', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.93)); fig.savefig('out_tld6/圖4_價差x波動.png', dpi=140)
