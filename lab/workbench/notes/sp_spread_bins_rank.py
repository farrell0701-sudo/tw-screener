# 觀察 O-180（奇數）：SP 近高依價差分段排序 15～20 > 10～15 > 20～30 > 5～10 > 30～50 > >50（最後，且每檔降到 5%）（使用者提出）
# 解讀：<5% 使用者沒列 → 主版本不買；另附「排最後」。同一段內沒有先後 → 隨機（訊號層用期望值、組合層抽 100 次取中位）
# 已知問題：順序來自 O-178 同一批奇數資料的表 → 樣本內必然偏好看；排序層已在 M-498 結案 → 本項只是觀察
# 事前寫定：
#   A 訊號層＝O-165 標準：≥6 檔的月份、前一半 − 整份 50 日：平均 >0、90% 下緣 >0、兩期皆 >0、≥80% 年度贏、大跌率不多 1 點以上
#   B 順序穩不穩：①隨機把股票切兩半 1,000 次，一半排順序、另一半驗收 ②輪流留一年：用其他年排順序、在那一年驗收 ③使用者順序在 720 種順序中的百分位
#   C 組合層（扣成本、逐日）：兩期 Calmar 都 ≥ 整份、全期 ≥ 整份 +0.15；且要勝過「只剔除 <5%、不排序」，否則排序沒有額外價值
#   資料：奇數、訊號 2007～2024-09、排除 2013～2014；名單＝L-311 規則（同 O-178）；偶數、保留集未看
from pathlib import Path
import itertools
src = (Path(__file__).resolve().parent / 'sp_coords.py').read_text(encoding='utf-8'); exec(src[:src.index("Q = pd.concat(o, ignore_index=True)")]); Q = pd.concat(o, ignore_index=True); Q = Q[Q.g == 'SP 近高（L-311）'].reset_index(drop=True); rg = np.random.default_rng(180); P = lambda v, k=1: f'{v * 100:+.{k}f}'
ED, NM = [5, 10, 15, 20, 30, 50], ['<5', '5～10', '10～15', '15～20', '20～30', '30～50', '>50']; Q['b'] = np.digitize(Q.sp, ED); USER = [3, 2, 4, 1, 5, 6, 0]; Q['late'] = Q.y >= 2016
def bs(v, y): z = pd.DataFrame(dict(v=np.asarray(v, float), y=np.asarray(y))).dropna(); M = z.groupby('y').v.agg(['sum', 'size']).to_numpy(); w = np.array([M[ix].sum(0) for ix in rg.integers(0, len(M), (4000, len(M)))]); w = w[:, 0] / w[:, 1]; return z.v.mean(), *np.percentile(w, [5, 95]), z.v[z.y <= 2015].mean(), z.v[z.y > 2015].mean()
fm = lambda b: f'{P(b[0])}（{P(b[1])}～{P(b[2])}；{P(b[3])}／{P(b[4])}）'
def tab(q, mn=6):                                                                            # 每月 × 段：筆數、報酬和、大跌數
    q = q[q.e.notna()]; q = q[q.groupby('t').j.transform('size') >= mn]; ts = np.array(sorted(q.t.unique())); ti = np.searchsorted(ts, q.t); n, s_, l = (np.zeros((len(ts), 7)) for _ in range(3)); np.add.at(n, (ti, q.b), 1); np.add.at(s_, (ti, q.b), q.e); np.add.at(l, (ti, q.b), q.r <= -.2); return ts, n, s_, l
def top(n, s_, od, k):                                                                       # 依段順序取前 k 檔的期望和（邊界段按比例）
    c = np.cumsum(n[:, od], 1); tk = np.clip(k[:, None] - (c - n[:, od]), 0, n[:, od]); return (tk * np.where(n[:, od] > 0, s_[:, od] / np.maximum(n[:, od], 1), 0)).sum(1)
ts, n, S_e, S_l = tab(Q); N = n.sum(1); k = np.ceil(N / 2); yr = dt[ts].year; whole = S_e.sum(1) / N; f = lambda od, n=n, s_=S_e, k=k, N=N: top(n, s_, od, k) / k - s_.sum(1) / N
print('各段（≥6 檔的月份）：' + '、'.join(f'{NM[b]} {P(S_e[:, b].sum() / n[:, b].sum())}（{int(n[:, b].sum())}，誤差 ±{Q.e[Q.b == b].std() / np.sqrt(n[:, b].sum()) * 100:.1f}）' for b in range(7)))
print('\nA 訊號層'); 
for nm_, od in (('使用者順序', USER), ('價差越大越前', [6, 5, 4, 3, 2, 1, 0]), ('只把 <5% 排最後（其餘同分）', None)):
    if od is None: m = np.column_stack([n[:, 0], n[:, 1:].sum(1)]); e2 = np.column_stack([S_e[:, 0], S_e[:, 1:].sum(1)]); l2 = np.column_stack([S_l[:, 0], S_l[:, 1:].sum(1)]); v, tl = top(m, e2, [1, 0], k) / k - whole, top(m, l2, [1, 0], k).sum() / k.sum()
    else: v, tl = f(od), top(n, S_l, od, k).sum() / k.sum()
    g = pd.Series(v).groupby(yr).agg(['mean', 'size']); g = g[g['size'] >= 4]; b = bs(v, yr); w = (g['mean'] > 0).mean(); tm = S_l.sum() / N.sum(); ok = b[0] > 0 and b[1] > 0 and min(b[3:]) > 0 and w >= .8 and tl <= tm + .01; print(f'  {nm_}：{fm(b)}｜贏 {(g["mean"] > 0).sum()}／{len(g)} 年｜大跌 {tl:.1%}（整份 {tm:.1%}）{"  ✓" if ok else "  ✗"}'); print('      ' + '、'.join(f'{y}:{P(x)}' for y, x in g['mean'].items())) if od == USER else None
print('\nB 順序穩不穩'); q0 = Q[Q.e.notna()]; js = np.unique(q0.j); base = f(USER).mean(); mu = lambda q: q.groupby('b').e.mean().reindex(range(7)).fillna(-9).to_numpy(); r1, first, rk_ = [], [], []
for _ in range(1000):
    h = np.zeros(X.N, bool); h[rg.permutation(js)[:len(js) // 2]] = True; a, b = q0[h[q0.j]], q0[~h[q0.j]]; od = list(np.argsort(-mu(a))); t2, n2, s2, _ = tab(b, 4); N2 = n2.sum(1); r1.append(f(od, n2, s2, np.ceil(N2 / 2), N2).mean()); first.append(od[0]); ma, mb = mu(a)[1:], mu(b)[1:]; rk_.append(pd.Series(ma).corr(pd.Series(mb), method='spearman'))
print(f'  ①一半排、另一半驗收：前一半 − 整份 {P(np.mean(r1))}（5～95% {P(np.percentile(r1, 5))}～{P(np.percentile(r1, 95))}）；兩半的段順序相關（≥5% 的 6 段）中位 {np.median(rk_):+.2f}；排第一的段：' + '、'.join(f'{NM[b]} {np.mean(np.array(first) == b):.0%}' for b in np.argsort(-np.bincount(first, minlength=7))[:4]))
lo = np.zeros(len(ts))
for y in sorted(set(yr)): lo[yr == y] = f(list(np.argsort(-mu(q0[q0.y != y]))))[yr == y]
print(f'  ②留一年驗收：{fm(bs(lo, yr))}（使用者順序同口徑 {P(base)}）'); al = np.array([f([*p_, 0]).mean() for p_ in itertools.permutations(range(1, 7))]); print(f'  ③720 種順序（<5% 都排最後）：{P(al.min())}～{P(al.max())}、平均 {P(al.mean())}；使用者順序百分位 {(al < base).mean():.0%}')
print('\nC 組合層（隔日開盤買、下次換股日隔日開盤賣、每邊 0.535%、逐日）'); RD = [A2[i] for i in allm if dt[A2[i]].year >= 2007 and dt[A2[i]].year not in (2013, 2014)]; allR = [A2[i] for i in allm]; Lm = {t: q for t, q in Q.groupby('t')}; Cf_ = np.asarray(X.Cf, float)
def run(rule, dr):
    r, d_, pv = [], [], {}
    for t in RD:
        n_ = next((v for v in allR if v > t), None)
        if n_ is None or n_ + 1 >= LAST: continue
        q = Lm.get(t); w = rule(q, dr) if q is not None else {}; j = np.array(list(w), int); wv = np.array(list(w.values())); c_ = .00535 * (sum(abs(w.get(x, 0) - pv.get(x, 0)) for x in set(w) | set(pv))); o1 = op(t + 1, j) if len(j) else np.zeros(0); V = np.array([1 - wv.sum() + (wv * Cf_[h, j] / o1).sum() for h in range(t + 1, n_ + 1)] + [1 - wv.sum() + (wv * np.nan_to_num(op(n_ + 1, j) / o1, nan=1.)).sum() if len(j) else 1.]); V *= 1 - c_; r += list(V / np.r_[1, V[:-1]] - 1); d_ += [t] * len(V); fin = wv * np.nan_to_num(op(n_ + 1, j) / o1, nan=1.) / V[-1] if len(j) else []; pv = dict(zip(w, fin))
    return np.array(r), dt[np.array(d_)].year
def met(r): v = np.r_[1, np.cumprod(1 + r)]; dd = (v / np.maximum.accumulate(v) - 1).min(); a = v[-1] ** (252 / len(r)) - 1; return a, dd, a / -dd
def rank_rule(od, K, drop, half5, base=None):
    pos = {b: i for i, b in enumerate(od)} if od else {}
    def g(q, dr):
        q = q[q.b > 0] if drop else q
        if not len(q): return {}
        z = q.b.map(pos).to_numpy(float) if od else np.zeros(len(q)); ix = np.argsort(z + dr.random(len(q)) * .5, kind='stable')
        if K: ix = ix[:K]
        jj, bb = q.j.to_numpy()[ix], q.b.to_numpy()[ix]; w0 = 1 / max(len(ix), base or K or 10); return {a: w0 * (.5 if half5 and b == 6 else 1) for a, b in zip(jj, bb)}
    return g
def rep(nm_, rule, m=100):
    Z = [run(rule, np.random.default_rng(i)) for i in range(m)]; y = Z[0][1]; M = {s_: np.median([met(r[g_]) for r, _ in Z], 0) for s_, g_ in (('全', y > 0), ('前', y <= 2015), ('後', y > 2015))}; print(f'  {nm_}：全期 {M["全"][0]:.1%}／{M["全"][1]:.1%}／{M["全"][2]:.2f}｜2007–15 {M["前"][0]:.1%}／{M["前"][1]:.1%}／{M["前"][2]:.2f}｜2016–24 {M["後"][0]:.1%}／{M["後"][1]:.1%}／{M["後"][2]:.2f}'); return M
R = {}
for nm_, ru, m in (('整份名單（L-311）', rank_rule(None, None, False, False, 10), 1), ('只剔除 <5%，不排序、不限檔', rank_rule(None, None, True, False, 10), 1), ('隨機取前 10（不剔除）', rank_rule(None, 10, False, False), 100), ('剔除 <5%＋隨機取前 10', rank_rule(None, 10, True, False), 100), ('★使用者：剔 <5%＋順序前 10＋>50% 降 5%', rank_rule(USER, 10, True, True), 100), ('  同上但 >50% 不降權', rank_rule(USER, 10, True, False), 100), ('  <5% 排最後（不剔除）', rank_rule(USER, 10, False, True), 100), ('價差越大越前 10', rank_rule([6, 5, 4, 3, 2, 1, 0], 10, True, False), 100), ('等比例版：整份（最多 1/5）', rank_rule(None, None, False, False, 5), 1), ('等比例版：剔 <5%＋隨機前 5', rank_rule(None, 5, True, False), 100), ('等比例版：使用者順序前 5', rank_rule(USER, 5, True, True), 100)): R[nm_] = rep(nm_, ru, m)
u, w, d0 = R['★使用者：剔 <5%＋順序前 10＋>50% 降 5%'], R['整份名單（L-311）'], R['只剔除 <5%，不排序、不限檔']; print('  C 判定：兩期 ≥ 整份', all(u[s_][2] >= w[s_][2] for s_ in '前後'), '；全期 +0.15', u['全'][2] - w['全'][2] >= .15, f'（{u["全"][2] - w["全"][2]:+.2f}）；勝過只剔除 <5%', f'{u["全"][2] - d0["全"][2]:+.2f}（{u["前"][2] - d0["前"][2]:+.2f}／{u["後"][2] - d0["後"][2]:+.2f}）')
nq = Q.groupby('t').size(); n5 = Q[Q.b > 0].groupby('t').size().reindex(nq.index).fillna(0); print(f'  名單 >10 檔的月份 {(nq > 10).sum()}／{len(nq)}；剔除 <5% 後 >10 檔 {(n5 > 10).sum()}；>50% 共 {(Q.b == 6).sum()} 筆')
