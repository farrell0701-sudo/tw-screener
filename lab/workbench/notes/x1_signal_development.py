# 觀察 O-119（奇數）：X1 換股日營收池的貼高比例、大漲股從哪裡來、訊號後續發展、月中才符合者。資料沿用 rev_signal_delay.py。
from pathlib import Path
f_ = Path(__file__).resolve().parent / 'rev_signal_delay.py'; src = f_.read_text(encoding='utf-8'); exec(src[:src.index("print(f'訊號（營收池")].replace('__file__', repr(str(f_))))
END = pd.Timestamp('2024-08-31'); base = {}
def bm(t):
    if t not in base: base[t] = np.nanmean(F50[t, um[t]])
    return base[t]
Q = V & (DH >= -.05) & (WR < 20)                                     # X1 主候選的價格條件（每日）
rows, mid = [], []
for i, t in enumerate(rd[:-1]):
    if not ok[i] or dates[t] > END: continue
    te = rd[i + 1]; js = np.nonzero(SGo[i] & V[t])[0]
    for j in js:
        q = Q[t, j]; st_ = 'X1 可買' if q else '貼高但 W%R 不過' if DH[t, j] >= -.05 else '離高 5–15%' if DH[t, j] >= -.15 else '離高 >15%'
        k = np.nonzero(Q[t + 1:te, j])[0]; fd = k[0] + 1 if len(k) and not q else 0         # 月中第一次符合（第幾個交易日）
        rows.append((i, j, yr[i], st_, F50[t, j] - COST, F50[t, j] - bm(t), fd, atr[t, j]))
        if fd: s = t + fd; mid.append((i, j, yr[i], fd, F50[s, j] - COST, F50[s, j] - bm(s), Q[te, j] and SGo[i + 1, j], atr[s, j], st_))
P = pd.DataFrame(rows, columns=['i', 'j', 'yr', 's', 'r', 'e', 'fd', 'atr']); P = P[np.isfinite(P.r)]; M = pd.DataFrame(mid, columns=['i', 'j', 'yr', 'fd', 'r', 'e', 'nx', 'atr', 's']); M = M[np.isfinite(M.r)]
def ci(T, v, a, b=None, v2=None, T2=None):
    f = lambda X, c, m: (np.bincount(X.yr.to_numpy()[m] - 2005, X[c].to_numpy(float)[m], 20), np.bincount(X.yr.to_numpy()[m] - 2005, minlength=20)); s, c = f(T, v, np.asarray(a)); e = s.sum() / c.sum(); z = WT @ s / np.maximum(WT @ c, 1)
    if b is not None: s, c = f(T2 if T2 is not None else T, v2 or v, np.asarray(b)); e -= s.sum() / c.sum(); z = z - WT @ s / np.maximum(WT @ c, 1)
    return f'{e * 100:+.2f} [{np.percentile(z, 2.5) * 100:+.2f}, {np.percentile(z, 97.5) * 100:+.2f}]'
for T in (P, M): T['lt'], T['rt'] = (T.r <= -.2) * 1., (T.r >= .3) * 1.
al = lambda T: np.ones(len(T), bool); two = lambda T, v, m: '／'.join(f'{T[v][m & k].mean() * 100:+.1f}' for k in ((T.yr <= 2015).to_numpy(), (T.yr > 2015).to_numpy()))
desc = lambda T, m: f'{m.sum()} 筆；淨 {T.r[m].mean() * 100:+.1f}% 中位 {T.r[m].median() * 100:+.1f}%；超額 {ci(T, "e", m)}（{two(T, "e", m)}）；左尾 {T["lt"][m].mean():.1%} 右尾 {T["rt"][m].mean():.1%}；ATR {T.atr[m].median():.2%}'
tot = P.rt.sum(); print('一、換股日營收池的組成，與大漲股（50 日 ≥ +30%）的來源')
for s in ('X1 可買', '貼高但 W%R 不過', '離高 5–15%', '離高 >15%'): m = (P.s == s).to_numpy(); print(f'{s}：占 {m.mean():.0%}（{"／".join(f"{m[k].mean():.0%}" for k in ((P.yr <= 2015).to_numpy(), (P.yr > 2015).to_numpy()))}）；占大漲股 {P.rt[m].sum() / tot:.0%}；{desc(P, m)}')
n1 = (P.s != 'X1 可買').to_numpy(); print(f'換股日不可買者：月中轉為符合 {(P.fd[n1] > 0).mean():.0%}；不可買的大漲股中，月中曾符合 {(P.fd[n1 & (P.rt == 1)] > 0).mean():.0%}（第幾日 中位 {P.fd[n1 & (P.rt == 1) & (P.fd > 0)].median():.0f}）')
g = P.groupby('i'); sh = g.s.apply(lambda x: (x == 'X1 可買').mean()); X_ = P[~n1].copy(); X_['q'] = np.ceil(sh.rank(pct=True) * 3).reindex(X_.i).to_numpy(); print('\n二、換股日「可買比例」分三等分 → X1 名單之後 50 日'); 
for k in (1, 2, 3): m = (X_.q == k).to_numpy(); b = sh[np.ceil(sh.rank(pct=True) * 3) == k]; print(f'比例 {b.min():.0%}～{b.max():.0%}：{desc(X_, m)}')
print('可買比例與下一批右尾率（每月）相關', round(np.corrcoef(sh.reindex(X_.groupby('i').rt.mean().index), X_.groupby('i').rt.mean())[0, 1], 2), '左尾率', round(np.corrcoef(sh.reindex(X_.groupby('i')['lt'].mean().index), X_.groupby('i')['lt'].mean())[0, 1], 2))
print('\n三、X1 買進後第 k 日的狀態 → 從那天隔日開盤起再抱 50 日'); Cf = pd.DataFrame(d.C).ffill(limit=60).to_numpy(np.float32); dev = {}
for k in (5, 10, 20):
    o = []
    for i, t in enumerate(rd[:-1]):
        s = t + k
        if not ok[i] or dates[s] > END: continue
        for j in np.nonzero(SGo[i] & Q[t] & np.isfinite(F50[t]))[0]:
            if not V[s, j] or not np.isfinite(F50[s, j]): continue
            g_ = Cf[s, j] / d.O[t + 1, j] - 1; o.append((i, j, yr[i], '已漲 ≥10%' if g_ >= .10 else '漲 0～10%' if g_ >= 0 else '跌 0～5%' if g_ >= -.05 else '跌 >5%', '貼高' if DH[s, j] >= -.05 else '離高', F50[s, j] - COST, F50[s, j] - bm(s), atr[s, j], F50[t, j] - COST))
    T = pd.DataFrame(o, columns=['i', 'j', 'yr', 'g', 'h', 'r', 'e', 'atr', 'r0']); T['lt'], T['rt'] = (T.r <= -.2) * 1., (T.r >= .3) * 1.; big = T.r0 >= .3; print(f'第 {k} 日（全部 {desc(T, al(T))}）')
    for c, vs in (('g', ('已漲 ≥10%', '漲 0～10%', '跌 0～5%', '跌 >5%')), ('h', ('貼高', '離高'))):
        for v in vs: m = (T[c] == v).to_numpy(); print(f'   {v}：占 {m.mean():.0%}、占最後大漲股 {big[m].sum() / big.sum():.0%}｜{desc(T, m)}')
    a = (T.g == '已漲 ≥10%').to_numpy(); print('   已漲 ≥10% − 其餘：超額', ci(T, 'e', a, ~a), '右尾', ci(T, 'rt', a, ~a), '左尾', ci(T, 'lt', a, ~a))
print('\n四、月中才符合（第一次符合的隔日開盤買、抱 50 日）'); A = P[~n1]; print('X1 換股日買：', desc(A, al(A))); print('月中符合全部：', desc(M, al(M)))
for lo, hi in ((1, 5), (6, 10), (11, 25)): m = ((M.fd >= lo) & (M.fd <= hi)).to_numpy(); print(f'  第 {lo}～{hi} 日：{desc(M, m)}')
for v in (True, False): m = (M.nx == v).to_numpy(); print(f'  到下次換股日{"仍符合（X1 下月會買）" if v else "已不符合（X1 永遠買不到）"}：占 {m.mean():.0%}｜{desc(M, m)}')
print('月中 − X1 換股日：超額', ci(M, 'e', al(M), al(A), 'e', A), '右尾', ci(M, 'rt', al(M), al(A), 'rt', A), '左尾', ci(M, 'lt', al(M), al(A), 'lt', A)); print(f'每月檔數：X1 {len(A) / P.i.nunique():.1f}、月中 {len(M) / P.i.nunique():.1f}')
# 對照：非營收股月中轉為符合；以及月中符合的股票改為等到下次換股日才買
c = []
for i, t in enumerate(rd[:-1]):
    if not ok[i] or dates[t] > END: continue
    te = rd[i + 1]; js = np.nonzero(el[i] & V[t] & ~Q[t] & ~np.any([SGo[max(i - z, 0)] for z in range(7)], 0))[0]; q = Q[t + 1:te][:, js]; h = q.any(0); fd = q.argmax(0) + 1
    for j, k in zip(js[h], fd[h]): c.append((i, j, yr[i], F50[t + k, j] - COST, F50[t + k, j] - bm(t + k), atr[t + k, j]))
Z = pd.DataFrame(c, columns=['i', 'j', 'yr', 'r', 'e', 'atr']); Z = Z[np.isfinite(Z.r)]; Z['lt'], Z['rt'] = (Z.r <= -.2) * 1., (Z.r >= .3) * 1.; print('對照 沒營收訊號、月中轉為符合：', desc(Z, al(Z))); print('月中營收股 − 對照：超額', ci(M, 'e', al(M), al(Z), 'e', Z), '右尾', ci(M, 'rt', al(M), al(Z), 'rt', Z))
print('\n五、月中符合者 × X1 當月是否有閒置現金（奇數名單 <5 檔＝有現金）、× 大盤 200 日線'); cx = A.groupby('i').size().reindex(range(n)).fillna(0).to_numpy(); bt = np.asarray(d.taiex_tr, float); ma = pd.Series(bt).rolling(200).mean().to_numpy(); bear = np.array([bt[t - 1] < ma[t - 1] for t in rd]); ca, be = cx[M.i] < 5, bear[M.i]; ip = P.i.unique(); print(f'有閒置現金的月份 {np.mean(cx[ip] < 5):.0%}（200 日線下 {np.mean(cx[ip][bear[ip]] < 5):.0%}、線上 {np.mean(cx[ip][~bear[ip]] < 5):.0%}）；平均閒置 {np.mean(1 - np.minimum(cx[ip], 5) / 5):.0%}')
for nm, m in (('有現金', ca), ('有現金・線下', ca & be), ('有現金・線上', ca & ~be), ('滿倉', ~ca)): print(f'  {nm}：{desc(M, m)}；最差年 {M[m].groupby("yr").r.mean().min() * 100:+.1f}%（{M[m].groupby("yr").r.mean().idxmin()}）')
m = ca; print('  有現金時月中 − 對照（同樣有現金月份）超額', ci(M, 'e', m, cx[Z.i] < 5, 'e', Z))
# 粗算組合：X1 每月等權 1／max(n,5)；V＝有現金時依月中符合先後補滿到 5 檔，抱到下次換股；成本每筆來回 0.77%
S = {'X1 現行': [], '現金補月中': [], '現金補月中（只在線上）': []}; T_ = []; Q50 = d.Ofill
for i, t in enumerate(rd[:-1]):
    if not ok[i] or dates[t] > END: continue
    e_ = rd[i + 1] + 1; a_ = [j for j in np.nonzero(SGo[i] & Q[t])[0] if not d.LUL[t + 1, j] and np.isfinite(d.O[t + 1, j])]; w = 1 / max(len(a_), 5); r = sum(w * (Q50[e_, j] / d.O[t + 1, j] - 1 - COST) for j in a_ if np.isfinite(Q50[e_, j])); x = 0; free = max(5 - len(a_), 0)
    for z in M[M.i == i].sort_values(['fd', 'atr']).itertuples():
        if free <= 0: break
        s = t + z.fd
        if s + 1 < e_ and np.isfinite(d.O[s + 1, z.j]) and np.isfinite(Q50[e_, z.j]): x += .2 * (Q50[e_, z.j] / d.O[s + 1, z.j] - 1 - COST); free -= 1
    T_.append(yr[i]); S['X1 現行'].append(r); S['現金補月中'].append(r + x); S['現金補月中（只在線上）'].append(r + (0 if bear[i] else x))
T_ = np.array(T_); print('粗算（月頻、每月全部換手計成本，偏保守）')
for k, v in S.items():
    v = np.array(v); o = []
    for q in (T_ <= 2015, T_ > 2015): z = v[q]; cu = np.cumprod(1 + z); y = cu[-1] ** (12 / len(z)) - 1; dd = (cu / np.maximum.accumulate(np.r_[1, cu])[1:] - 1).min(); o.append(f'年化 {y:.1%} 月底回撤 {dd:.1%} 夏普 {z.mean() / z.std() * 12 ** .5:.2f}')
    print(' ', k, '｜'.join(o), '；2008', f'{np.prod(1 + v[T_ == 2008]) - 1:+.1%}')
