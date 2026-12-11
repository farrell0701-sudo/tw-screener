# 觀察（觀察期，奇數代碼，2005-01～2024-08 每月第一個交易日）：
# ① T_ld 固定門檻 × 名額上限（1／max(n,K)，不足留現金）是否自帶擇時；② T_ld 分母改 ATR12／ATR200，及 T_ld/12 × T_ld/200 同步判斷
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
Uall = wb._mask(wb.universe(min_amt_q=0.2, parity='all')); um = Uall & (d.parity == 1)[None, :]
C = d.C; TL = np.asarray(wb.f('tld').a, np.float64)
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy()
def tl_n(n):
    a = np.asarray(wb.f('atrp', n=n).a, np.float64) * C; a = np.maximum(a, C * 0.005)
    return np.where(cnt >= 200, (e12 - e200) / a, np.nan)
T12, T200 = tl_n(12), tl_n(200)
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); idx = idx[idx < T - 30]
tr_ = d.taiex_tr; ma = pd.Series(tr_).rolling(200).mean().to_numpy(); bull = np.r_[False, (tr_ > ma)[:-1]]
O1 = np.full((T, N), np.nan); O1[:-1] = d.O[1:]; LU1 = np.zeros((T, N), bool); LU1[:-1] = d.LUL[1:]
# ---------- ① 擇時籃子 ----------
K = 30; COSTS = 0.00385
def basket(sel_fn, cap=True):
    rets, expo, ncount, wprev = [], [], [], {}
    for a, b in zip(idx[:-1], idx[1:]):
        m = sel_fn(a) & um[a] & np.isfinite(O1[a]) & ~LU1[a]
        js = np.nonzero(m)[0]; n = len(js); w = 1 / max(n, K) if cap else (1 / n if n else 0)
        r = np.clip(d.Ofill[b + 1, js] / O1[a, js] - 1, -0.9, 3) if n else np.array([])
        wnew = {j: w for j in js}; turn = sum(abs(wnew.get(j, 0) - wprev.get(j, 0)) for j in set(wnew) | set(wprev))
        rets.append(w * np.nansum(r) - COSTS * turn); expo.append(w * n); ncount.append(n); wprev = wnew
    return pd.DataFrame({'r': rets, 'expo': expo, 'n': ncount}, index=d.dates[idx[:-1]])
def q90(a): m = Uall[a] & np.isfinite(TL[a]); return np.nanquantile(TL[a, m], 0.9)
sels = {'前 10%（全投入，現行邏輯）': (lambda a: TL[a] >= q90(a), False), '前 10%＋名額 30': (lambda a: TL[a] >= q90(a), True)}
for k in (4, 6, 8): sels[f'T_ld ≥ {k}＋名額 30'] = (lambda a, k=k: TL[a] >= k, True)
BK = {nm: basket(f, c) for nm, (f, c) in sels.items()}
mk = pd.Series([tr_[b + 1] / tr_[a + 1] - 1 for a, b in zip(idx[:-1], idx[1:])], index=d.dates[idx[:-1]])
bmask = pd.Series(bull[idx[:-1]], index=d.dates[idx[:-1]])
def met(r):
    eq = (1 + r).cumprod(); yrs = len(r) / 12; ann = eq.iloc[-1] ** (1 / yrs) - 1; dd = (eq / eq.cummax() - 1).min(); return ann, dd, ann / -dd if dd < 0 else np.nan
rows = []
for nm, B_ in list(BK.items()) + [('加權報酬指數', pd.DataFrame({'r': mk, 'expo': 1.0, 'n': np.nan}))]:
    o = {'版本': nm}
    for sg, (lo, hi) in {'2005–15': ('2005', '2015'), '2016–24': ('2016', '2024')}.items():
        a_, dd_, c_ = met(B_.r.loc[lo:hi]); o[f'{sg} 年化'] = a_; o[f'{sg} 回撤'] = dd_; o[f'{sg} Calmar'] = c_
    o['平均持股比例'] = B_.expo.mean(); o['多頭月持股'] = B_.expo[bmask].mean(); o['空頭月持股'] = B_.expo[~bmask].mean()
    o['空頭月平均報酬'] = B_.r[~bmask].mean(); o['與大盤月報酬相關'] = B_.r.corr(mk)
    rows.append(o)
R1 = pd.DataFrame(rows).set_index('版本')
# 持股比例與大盤下一月報酬：固定門檻的入選檔數是否領先大盤
nn = BK['T_ld ≥ 6＋名額 30'].n
lead = pd.DataFrame({'入選檔數變化': nn.diff(), '下月大盤': mk.shift(-1), '當月大盤': mk}).dropna()
L_ = ['# ① T_ld 固定門檻 × 名額上限的擇時效果（奇數、每月第一個交易日換股、隔日開盤進出、單邊成本 0.385%×換手）\n', R1.to_markdown(floatfmt='.3f'),
      f"\n入選檔數（≥6）月變化 vs 下月大盤報酬 Spearman {lead[['入選檔數變化', '下月大盤']].corr('spearman').iloc[0, 1]:.2f}；vs 當月大盤 {lead[['入選檔數變化', '當月大盤']].corr('spearman').iloc[0, 1]:.2f}"]
# ---------- ② ATR 分母 ----------
f20, f60 = wb._fwd(20), wb._fwd(60); rows = []
for a in idx:
    m = um[a] & np.isfinite(TL[a]) & np.isfinite(T12[a]) & np.isfinite(T200[a]) & np.isfinite(f20[a])
    if m.sum() < 50: continue
    b20 = np.nanmean(f20[a, Uall[a]]); b60 = np.nanmean(f60[a, Uall[a]]); js = np.nonzero(m)[0]
    for j in js: rows.append((a, j, TL[a, j], T12[a, j], T200[a, j], f20[a, j] - b20, f60[a, j] - b60, f60[a, j]))
D = pd.DataFrame(rows, columns=['t', 'j', 'T20', 'T12', 'T200', 'x20', 'x60', 'r60']).dropna(subset=['x60']); D['date'] = d.dates[D.t]; D['左尾'] = (D.r60 <= -0.2).astype(float)
D['收斂比'] = D.T12 / D.T200     # ＝ ATR200 ÷ ATR12（>1：近期波動比長期小＝收斂）
def ic(col, y='x60'): return D.groupby('t').apply(lambda g: g[col].corr(g[y], method='spearman')).mean()
L_.append('\n# ② T_ld 分母 ATR12／ATR20／ATR200\n\n截面 IC（每月平均 Spearman，vs 60 日／20 日超額）：' + '；'.join(f"{c} {ic(c):.3f}／{ic(c, 'x20'):.3f}" for c in ('T12', 'T20', 'T200')))
L_.append('三者截面相關（每月平均）：T12–T20 {:.2f}、T20–T200 {:.2f}、T12–T200 {:.2f}'.format(*[D.groupby('t').apply(lambda g, a=a, b=b: g[a].corr(g[b], method='spearman')).mean() for a, b in (('T12', 'T20'), ('T20', 'T200'), ('T12', 'T200'))]))
def top(col, q=0.9):
    s = D[D.groupby('t')[col].rank(pct=True) >= q]; return pd.Series({'筆數': len(s), '60日超額': s.x60.mean(), '60日跌>20%': s.左尾.mean(), '2005–15': s[s.date <= '2015-12-31'].x60.mean(), '2016–24': s[s.date >= '2016-01-01'].x60.mean()})
L_.append('\n## 各版本前 10%\n' + pd.DataFrame({c: top(c) for c in ('T12', 'T20', 'T200')}).T.to_markdown(floatfmt='.3f'))
# 同步判斷：T200 前 10% 內，依收斂比三分位；以及「兩者都前 10%」vs「只有一個」
S = D[D.groupby('t').T200.rank(pct=True) >= 0.9].copy(); S['收斂'] = S.groupby('t').收斂比.transform(lambda s: pd.qcut(s.rank(method='first'), 3, labels=['擴張', '中', '收斂']) if len(s) >= 6 else np.nan)
agg = lambda g: pd.Series({'筆數': len(g), '20日超額': g.x20.mean(), '60日超額': g.x60.mean(), '60日跌>20%': g.左尾.mean(), '2005–15': g[g.date <= '2015-12-31'].x60.mean(), '2016–24': g[g.date >= '2016-01-01'].x60.mean()})
L_.append('\n## T200 前 10% 內，依「T_ld/12 ÷ T_ld/200」（＝ATR200÷ATR12）三分位\n' + S.groupby('收斂', observed=True).apply(agg).to_markdown(floatfmt='.3f'))
p12 = D.groupby('t').T12.rank(pct=True) >= 0.9; p200 = D.groupby('t').T200.rank(pct=True) >= 0.9
G = {'兩者皆前 10%': p12 & p200, '只有 T_ld/12 前 10%（近期波動小）': p12 & ~p200, '只有 T_ld/200 前 10%（近期波動大）': ~p12 & p200}
L_.append('\n## 同步 vs 單一\n' + pd.DataFrame({k: agg(D[v]) for k, v in G.items()}).T.to_markdown(floatfmt='.3f'))
txt = '\n'.join(L_); print(txt)
import os; os.makedirs('out_tld_fixed', exist_ok=True); open('out_tld_fixed/結果_擇時與ATR.md', 'w').write(txt)
# 圖
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 10})
fig, ax = plt.subplots(2, 1, figsize=(12, 6.4), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
cols = {'前 10%（全投入，現行邏輯）': GRAY, '前 10%＋名額 30': '#7fb2ee', 'T_ld ≥ 6＋名額 30': BLUE, 'T_ld ≥ 8＋名額 30': '#174f91'}
for nm, c in cols.items(): ax[0].plot((1 + BK[nm].r).cumprod(), color=c, lw=1.6, label=nm)
ax[0].plot((1 + mk).cumprod(), color=ORANGE, lw=1.2, ls='--', label='加權報酬指數'); ax[0].set_yscale('log'); ax[0].legend(frameon=False, fontsize=7.5); ax[0].set_title('淨值（對數，奇數代碼股票池）'); ax[0].grid(color='#f0f0f0', lw=.6)
for nm in ('T_ld ≥ 6＋名額 30', 'T_ld ≥ 8＋名額 30'): ax[1].plot(BK[nm].expo * 100, color=cols[nm], lw=1.3, label=nm)
for s_, e_ in zip(bmask.index[(~bmask).astype(int).diff() == 1], bmask.index[(~bmask).astype(int).diff() == -1]): ax[1].axvspan(s_, e_, color='#eeeeee', zorder=0)
ax[1].set_title('持股比例（%；灰底＝大盤 200 日線下）'); ax[1].legend(frameon=False, fontsize=7.5); ax[1].set_ylim(0, 105)
fig.suptitle('T_ld 固定門檻＋名額 30（不足留現金）是否自帶擇時｜奇數代碼、每月換股、2005-01～2024-08', fontsize=11, x=0.01, ha='left', color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig('out_tld_fixed/圖2_擇時籃子.png', dpi=140)
