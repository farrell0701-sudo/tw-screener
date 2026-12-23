# 觀察 O-132（奇數）：營收池裡，和波動（ATR%）搭成二維座標最合適的第二個因子。資料沿用 rev_pool_quintile.py。
# 事前定的挑選標準：①和波動相關低；②在低／中／高波動三層、兩段時期共 6 格，高組都勝低組；③左尾變薄而右尾不變薄；④波動固定後的分辨力（z）。
from pathlib import Path
f_ = Path(__file__).resolve().parent / 'rev_pool_quintile.py'; s_ = f_.read_text(encoding='utf-8'); exec(s_[:s_.index("A = D.groupby('G')")].replace('__file__', repr(str(f_))))
D['sp'] = D['EMA12 比 EMA200']; ys = np.arange(2005, 2025); yi = D.yr.to_numpy() - 2005; W = np.array([np.bincount(np.random.default_rng(4).integers(0, 20, (2000, 20))[i], minlength=20) for i in range(2000)])
q3 = lambda s: np.ceil(s.rank(pct=True, method='first') * 3 - 1e-9).clip(1, 3); D['v'] = D.groupby('t')['波動 ATR%'].transform(q3); D['xv'] = D.r - D.groupby(['t', 'v']).r.transform('mean'); base = [n for n in FL if n not in ('波動 ATR%', '20 日高低區間')]; DEF = '價差 ÷ 波動（近似 T_ld 的拆法）'
rho = D.groupby('t').apply(lambda s: s[base].rank().corrwith(s['波動 ATR%'].rank())).mean(); R = []
def dif(c, h, l):
    f = lambda m: (np.bincount(yi[m], D[c].to_numpy(float)[m], 20), np.bincount(yi[m], minlength=20)); (a, na), (b, nb) = f(h), f(l); z = W @ a / np.maximum(W @ na, 1) - W @ b / np.maximum(W @ nb, 1); return a.sum() / na.sum() - b.sum() / nb.sum(), z.std(), np.percentile(z, [2.5, 97.5])
for n in base:
    k = D.groupby(['t', 'v'])[n].transform(q3).to_numpy(); h, l = k == 3, k == 1; e, s, c = dif('xv', h, l); cell = [(D.xv[h & (D.v == v) & p].mean() - D.xv[l & (D.v == v) & p].mean()) * 100 for v in (1, 2, 3) for p in (D.ex, ~D.ex)]
    R.append({'因子': n, '和波動相關': rho[n], '高−低': e * 100, 'z': e / s, '低波動 前': cell[0], '後': cell[1], '中 前': cell[2], '後 ': cell[3], '高波動 前': cell[4], '後  ': cell[5], '正格': sum(x > 0 for x in cell), '最差格': min(cell) if e > 0 else max(cell), '左尾差': (D['lt'][h].mean() - D['lt'][l].mean()) * 100, '右尾差': (D['rt'][h].mean() - D['rt'][l].mean()) * 100})
R = pd.DataFrame(R).sort_values('z', key=np.abs, ascending=False); pd.set_option('display.width', 260); print(f'{len(D):,} 筆'); print(R.round(2).to_string(index=False))
print('\n二、九宮格（列＝波動低→高，欄＝因子低→高）：50 日淨報酬%｜左尾%｜右尾%｜兩期淨報酬')
for n in ('距 52 週高', 'T_ld', 'EMA12 比 EMA200', '年增驚喜', '毛利率創高幅度', '量比 5／60 日', '直線度 R²（60 日）'):
    D['k'] = D.groupby(['t', 'v'])[n].transform(q3); print(n)
    for v, g in D.groupby('v'): print('  ', '低中高'[int(v) - 1], '  '.join(f'{x.r.mean() * 100:+.1f}｜{x["lt"].mean() * 100:.0f}｜{x["rt"].mean() * 100:.0f}（{x.r[x.ex].mean() * 100:+.1f}／{x.r[~x.ex].mean() * 100:+.1f}）' for _, x in g.groupby('k')))
print('\n三、同時放進去誰還有用（每層波動內百分位迴歸，最低→最高的 50 日點）'); KEY = ['距 52 週高', 'T_ld', '年增驚喜', '毛利率創高幅度', '量比 5／60 日', '直線度 R²（60 日）']; Z = pd.concat([D.groupby(['t', 'v'])[n].rank(pct=True) for n in KEY], axis=1).fillna(.5).to_numpy() - .5; yv = D.xv.to_numpy(); XX = np.array([Z[yi == i].T @ Z[yi == i] for i in range(20)]); XY = np.array([Z[yi == i].T @ yv[yi == i] for i in range(20)]); b = np.linalg.solve(XX.sum(0), XY.sum(0)); bs = np.array([np.linalg.solve(np.tensordot(w, XX, 1) + 1e-6 * np.eye(len(KEY)), w @ XY) for w in W]); E_ = range(11); L_ = range(11, 20)
for i, n in enumerate(KEY): p = [np.linalg.solve(XX[list(s)].sum(0), XY[list(s)].sum(0))[i] * 100 for s in (E_, L_)]; print(f'  {n} {b[i] * 100:+.1f} [{np.percentile(bs[:, i], 2.5) * 100:+.1f}, {np.percentile(bs[:, i], 97.5) * 100:+.1f}]（{p[0]:+.1f}／{p[1]:+.1f}）')
print('\n四、已經貼高（離高 ≤5%）後，剩下的因子'); N_ = D[D['距 52 週高'] >= -.05].copy(); N_['v'] = N_.groupby('t')['波動 ATR%'].transform(q3); N_['xv'] = N_.r - N_.groupby(['t', 'v']).r.transform('mean'); D0, D, yi = D, N_.reset_index(drop=True), N_.yr.to_numpy() - 2005; print(len(D), '筆')
for n in ('T_ld', 'EMA12 比 EMA200', '年增驚喜', '毛利率創高幅度', '量比 5／60 日', '直線度 R²（60 日）', '距 52 週高', '投信 20 日買超'):
    k = D.groupby('t')[n].transform(q3).to_numpy(); h, l = k == 3, k == 1; e, s, c = dif('xv', h, l); print(f'  {n} 高−低 {e * 100:+.1f} [{c[0] * 100:+.1f}, {c[1] * 100:+.1f}]（{(D.xv[h & D.ex].mean() - D.xv[l & D.ex].mean()) * 100:+.1f}／{(D.xv[h & ~D.ex].mean() - D.xv[l & ~D.ex].mean()) * 100:+.1f}）左尾差 {(D["lt"][h].mean() - D["lt"][l].mean()) * 100:+.1f} 右尾差 {(D["rt"][h].mean() - D["rt"][l].mean()) * 100:+.1f}')
