# 觀察（奇數）：用過去 250 日報酬相關性自動分群（統計題材群），看「題材群動能」能否吃掉「產業內動能」
import sys, io, contextlib, os
sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C = d.C; T, N = C.shape; um = wb._mask(wb.universe(min_amt_q=0.2)); dates = pd.DatetimeIndex(d.dates)
Cf = pd.DataFrame(C).ffill().to_numpy(); r = np.full((T, N), np.nan); r[1:] = C[1:] / Cf[:-1] - 1; r = np.clip(r, -.5, 1.)
R120 = np.full_like(C, np.nan); R120[125:] = C[120:-5] / C[:-125] - 1
F = {21: wb._fwd(21), 50: wb._fwd(50)}
ind = np.asarray(d.industry, dtype=object); odd = d.parity == 1; keys = list(d.keys)
idx = [t for t in wb._sample_idx('2005-01-01', '2024-08-31', 'M') if t >= 260]
KS = (20, 40, 80); MAIN = 40; WIN = int(os.environ.get('WIN', 250)); TAG = '' if WIN == 250 else f'_w{WIN}'
def loo(g, x):
    s = pd.Series(x).groupby(g).transform('sum').to_numpy(); n = pd.Series(x).groupby(g).transform('size').to_numpy()
    return np.where(n >= 5, (s - x) / np.maximum(n - 1, 1), np.nan)
def spread(f, x):
    ok = np.isfinite(f) & np.isfinite(x); f, x = f[ok], x[ok]; f = f - f.mean(); q = pd.Series(x).rank(pct=True).to_numpy()
    return f[q > .8].mean() - f[q <= .2].mean()
rows = []; ari = []; ex = {}
for t in idx:
    U = np.nonzero(um[t] & np.isfinite(R120[t]) & pd.notna(ind))[0]
    W = r[t - WIN + 1:t + 1, U]; ok = np.isfinite(W).sum(0) >= int(WIN * .8); U = U[ok]; W = W[:, ok]
    W = W - np.nanmean(W, 1, keepdims=True); W = np.nan_to_num(W); W = (W - W.mean(0)) / (W.std(0) + 1e-9)   # 去大盤、標準化 → 歐氏距離∝1−相關
    x = R120[t, U]; gi = pd.factorize(ind[U])[0]; ri = loo(gi, x); res_i = x - ri
    rec = {'date': dates[t]}
    for K in KS:
        lab = KMeans(K, n_init=2, random_state=0).fit_predict(W.T)
        rc = loo(lab, x); res_c = x - rc
        thm_in = loo(lab, np.nan_to_num(res_i, nan=0.0)); thm_in = np.where(np.isfinite(res_i), thm_in, np.nan); left = res_i - thm_in   # 產業內殘差拆成：題材群（留一）平均＋剩餘
        if K == MAIN:
            ari.append((dates[t], adjusted_rand_score(gi, lab)))
            if dates[t].strftime('%Y-%m') in ('2023-07', '2024-07'): ex[dates[t]] = pd.DataFrame({'code': [keys[j] for j in U], 'ind': ind[U], 'cl': lab, 'r120': x})
        for h in (21, 50):
            f = F[h][t, U]; o = odd[U]
            for nm, v in (('總', x), ('產業', ri), ('產業內', res_i), ('題材', rc), ('題材內', res_c), ('產業內∩題材', thm_in), ('產業內剩餘', left)):
                if K != MAIN and nm in ('總', '產業', '產業內'): continue
                rec[(K, h, nm)] = spread(f[o], v[o])
        # Fama-MacBeth：下 21 日報酬 ~ 產業動能 + 題材動能 + 個股剩餘（百分位，奇數）
        if K == MAIN:
            o = odd[U] & np.isfinite(ri) & np.isfinite(rc) & np.isfinite(F[21][t, U])
            A = np.column_stack([x[o], ri[o], rc[o]]); Rk = pd.DataFrame(A).rank(pct=True).to_numpy()
            # 剩餘＝個股 120 日報酬對產業、題材的橫斷面殘差
            Xr = np.column_stack([np.ones(o.sum()), ri[o], rc[o]]); b, *_ = np.linalg.lstsq(Xr, x[o], rcond=None); rr = pd.Series(x[o] - Xr @ b).rank(pct=True).to_numpy()
            Z = np.column_stack([np.ones(o.sum()), Rk[:, 1] - .5, Rk[:, 2] - .5, rr - .5]); y = F[21][t, U][o]; y = y - y.mean()
            c, *_ = np.linalg.lstsq(Z, y, rcond=None); rec['fm'] = c[1:]
    rows.append(rec)
M = pd.DataFrame(rows).set_index('date'); FM = pd.DataFrame(M.pop('fm').tolist(), index=M.index, columns=['產業', '題材', '個股剩餘'])
AR = pd.DataFrame(ari, columns=['date', 'ARI']).set_index('date').ARI
P = {'2005–15': (M.index.year < 2016), '2005–15 去 08–09': (M.index.year < 2016) & ~M.index.year.isin([2008, 2009]), '2016–24': (M.index.year >= 2016), '急漲月': None}
tx = pd.Series(d.taiex_tr, index=dates); nx = (tx.shift(-21) / tx - 1).reindex(M.index); P['急漲月'] = (nx >= nx.quantile(.9)).to_numpy()
def tab(K, h, names):
    o = []
    for p, msk in P.items():
        X = M.loc[msk]; o.append([p, len(X)] + [f'{X[(K if (K, h, n) in M else MAIN, h, n)].mean():+.2%}（{X[(K if (K, h, n) in M else MAIN, h, n)].mean() / X[(K if (K, h, n) in M else MAIN, h, n)].std() * np.sqrt(len(X)):.1f}）' for n in names])
    return pd.DataFrame(o, columns=['期間', '月數'] + names).to_markdown(index=False)
nm7 = ['總', '產業', '產業內', '題材', '題材內', '產業內∩題材', '產業內剩餘']
out = [f'# 統計題材群（過去 {WIN} 日去大盤報酬 KMeans）vs 產業：動能拆解（奇數評估、每月、產業／題材平均用留一法、≥5 檔）\n']
for h in (21, 50):
    out.append(f'\n## K＝{MAIN}、下 {h} 日（月均前 20%−後 20%，括號 t；50 日每月取樣有重疊、t 偏高）\n' + tab(MAIN, h, nm7))
for K in KS:
    if K != MAIN: out.append(f'\n## 穩健：K＝{K}、下 21 日\n' + tab(K, 21, ['題材', '題材內', '產業內∩題材', '產業內剩餘']))
fo = []
for p, msk in P.items():
    X = FM.loc[msk]; fo.append([p] + [f'{X[c].mean():+.2%}（{X[c].mean() / X[c].std() * np.sqrt(len(X)):.1f}）' for c in FM])
out.append('\n## Fama-MacBeth（K＝40、下 21 日；百分位係數＝第 100 百分位相對第 0 的報酬差）\n' + pd.DataFrame(fo, columns=['期間'] + list(FM)).to_markdown(index=False))
out.append(f"\n題材群與現況產業的相似度（ARI，0＝無關、1＝相同）：2005–15 {AR[:'2015'].mean():.3f}、2016–24 {AR['2016':].mean():.3f}")
for dt, e in ex.items():
    for c0 in ('1815', '5475', '2330', '2603'):
        if c0 in set(e.code):
            g = e[e.cl == e.loc[e.code == c0, 'cl'].iloc[0]]
            out.append(f"\n{dt:%Y-%m} 與 {c0} 同群（{len(g)} 檔，產業前 3：{g.ind.value_counts().head(3).to_dict()}）：{', '.join(g.code.head(25))}")
Y = M.groupby(M.index.year)[[(MAIN, 21, n) for n in nm7]].mean(); Y.columns = nm7; out.append('\n## 逐年（K＝40、21 日）\n' + Y.to_markdown(floatfmt='+.3f'))
txt = '\n'.join(out); print(txt); os.makedirs('out_regime', exist_ok=True); open('out_regime/結果_題材群動能'+TAG+'.md', 'w').write(txt); M.to_pickle('../../cache/theme_mom_M'+TAG+'.pkl')
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
for n, c, ls in (('產業', '#c0392b', '-'), ('題材', '#2a9d8f', '-'), ('產業內', '#257de0', '--'), ('產業內∩題材', '#2a9d8f', ':'), ('產業內剩餘', '#257de0', '-')):
    ax[0].plot(M.index, M[(MAIN, 21, n)].cumsum() * 100, color=c, ls=ls, lw=1.6, label=n)
ax[0].axvspan(pd.Timestamp('2008-01-01'), pd.Timestamp('2009-12-31'), color='#eee', zorder=0); ax[0].axvline(pd.Timestamp('2016-01-01'), color='#aaa', ls=':')
ax[0].legend(frameon=False, fontsize=8); ax[0].set_title('月價差累計（百分點；K＝40、下 21 日、奇數）', loc='left')
pp = ['2005–15 去 08–09', '2016–24', '急漲月']; xx = np.arange(3); w = .18
for k, (n, c) in enumerate((('產業', '#c0392b'), ('題材', '#2a9d8f'), ('產業內∩題材', '#7fc8bf'), ('產業內剩餘', '#257de0'))):
    ax[1].bar(xx + (k - 1.5) * w, [M[(MAIN, 21, n)][P[p]].mean() * 100 for p in pp], w * .92, color=c, label=n)
ax[1].set_xticks(xx, pp); ax[1].axhline(0, color='#666', lw=.8); ax[1].legend(frameon=False, fontsize=8); ax[1].set_title('月均價差（%）', loc='left')
fig.tight_layout(); fig.savefig('out_regime/fig_theme_mom'+TAG+'.png', dpi=140)
