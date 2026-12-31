# 觀察 O-222：台股「急跌緩漲」，在 SP 反面（營收驚喜低＋貴）也是嗎？（使用者 2027-01-01 提問）
# 【執行前覆盤，寫於看結果之前】
#   反駁：①指數急跌緩漲是「大家一起跌」造成的（相關上升），個股不一定；個股日報酬常是右偏（題材、軋空、漲停）②跌的時候波動本來就大，所以要看「速度」也要和打亂順序的假資料比 ③SP 反面 48% 每月換人，整籃的樣子不等於個股的樣子
#   資料：奇數、名單 2007-01～2024-11（排除 2013～2014）、名單日 +1 起算；整籃＝等權、月中漂移；個股＝進名單後 20 日（日、5 日）與 50 日（波段）
#   對照：加權報酬指數、股池平均、SP近高、X1；SP 反面另做同波動＋同成交額配對（最近 5 檔）
# 量法（事前寫定）
#   整籃：①上漲天數比例 ②平均跌幅 ÷ 平均漲幅（日）③日、5 日、20 日報酬偏態（負＝大跌比大漲極端）④波段：收盤轉向 10%（另 5%）切成漲段與跌段，速度＝每天走幾 %，跌速 ÷ 漲速
#   個股：以進名單前 60 日的日波動 σ 標準化：5 日跌 ≥2σ√5 的比例 − 漲 ≥2σ√5 的比例；同樣再看減大盤後；50 日內先碰 −10% 與 +10% 的比例與天數；10% 波段跌速 ÷ 漲速（只算完整段）
# 標準：整籃「急跌緩漲」＝10% 波段跌速÷漲速 >1、年區塊 90% 下緣 >1、兩期（–2015／2016–）皆 >1；個股「急跌緩漲」＝大跌比例 − 大漲比例 >0 且 90% 不含 0、兩期皆 >0（反之＝急漲緩跌）；「SP 反面不一樣」＝配對差 90% 不含 0
# 事前預期：大盤成立 85%、股池平均 85%、SP 反面整籃成立 80%；SP 反面個股反過來（急漲緩跌）70%；和配對股票有差 35%
from pathlib import Path
SRC = Path(__file__).with_name('weak_stocks_timed.py').read_text(encoding='utf-8'); exec(SRC[:SRC.index("S, A, B, sig = state(); L = legs(W2)")]); rng = np.random.default_rng(222); ATR = f_('atrp', n=20)
def basket(m): rc, ro, ri, nl, ok = legs(m); return np.where(nl, (1 + ro) * (1 + ri) - 1, rc), ok
def skew(x): z = x - x.mean(); return (z ** 3).mean() / z.std() ** 3
def zig(p, th):      # 收盤轉向 th 切段：回傳 (起, 迄, 方向)；只留完整段
    o = []; hi = lo = 0; d = 0
    for i in range(1, len(p)):
        if d >= 0 and p[i] > p[hi]: hi = i
        if d <= 0 and p[i] < p[lo]: lo = i
        if d >= 0 and p[i] <= p[hi] * (1 - th):
            if d > 0: o.append((lo, hi, 1))
            d = -1; lo = i; st_ = hi
        elif d <= 0 and p[i] >= p[lo] * (1 + th):
            if d < 0: o.append((hi, lo, -1))
            d = 1; hi = i
    return o
def segs(r, ok):     # 連續持有區間
    i = np.nonzero(ok)[0]; c = np.nonzero(np.diff(i) > 1)[0] + 1; return [r[k[0]:k[-1] + 1] for k in np.split(i, c)], [k[0] for k in np.split(i, c)]
def legtab(r, ok, th):
    R_, s_ = segs(r, ok); o = []
    for x, s in zip(R_, s_):
        p = np.r_[1, np.cumprod(1 + x)]
        for a, b, d in zig(p, th):
            if b > a: o.append((days[min(s + b - 1, T - 1)].year, d, abs(np.log(p[b] / p[a])) * 100, b - a))
    return pd.DataFrame(o, columns=['y', 'd', 'mv', 'n'])
def ratio(q): u, v = q[q.d > 0], q[q.d < 0]; return (v.mv.sum() / v.n.sum()) / (u.mv.sum() / u.n.sum()) if len(u) and len(v) else np.nan
def rci(q): ys = q.y.unique(); g = {y: q[q.y == y] for y in ys}; b = [ratio(pd.concat([g[y] for y in rng.choice(ys, len(ys))])) for _ in range(1000)]; return np.nanpercentile(b, [5, 95])
GR = {'加權報酬指數': None, '股池平均': Q.al, 'SP 反面': Q.G3, 'SP 反面（成交額前 1/3）': W2, 'SP近高': Q.SPn, 'X1': Q.X1}; _, ok0 = basket(Q.G3); ok0 &= days <= '2024-11-22'
print('一、整籃（同一批日子）\n組｜上漲天數｜平均跌幅÷平均漲幅｜偏態 1／5／20 日｜10% 波段：漲段 天數・每天%｜跌段 天數・每天%｜跌速÷漲速（90%；–2015／2016–）｜打亂順序的假資料 5～95%｜5% 波段 跌速÷漲速')
for n, m in GR.items():
    r = mkd if m is None else basket(m)[0]; x = r[ok0]; s5, s20 = (np.concatenate([pd.Series(z).add(1).rolling(k).apply(np.prod, raw=True).dropna().to_numpy() - 1 for z in segs(r, ok0)[0]]) for k in (5, 20)); q = legtab(r, ok0, .1); q5 = legtab(r, ok0, .05); c = rci(q); u, v = q[q.d > 0], q[q.d < 0]; N_ = []
    for _ in range(300): rr = r.copy(); rr[ok0] = rng.permutation(x); N_.append(ratio(legtab(rr, ok0, .1)))
    print(f'{n}｜{(x > 0).mean():.0%}｜{-x[x < 0].mean() / x[x > 0].mean():.2f}｜{skew(x):+.2f}／{skew(s5):+.2f}／{skew(s20):+.2f}｜{len(u)} 段、{u.n.mean():.0f} 天・{u.mv.sum() / u.n.sum():.2f}｜{len(v)} 段、{v.n.mean():.0f} 天・{v.mv.sum() / v.n.sum():.2f}｜{ratio(q):.2f}（{c[0]:.2f}～{c[1]:.2f}；{ratio(q[q.y <= 2015]):.2f}／{ratio(q[q.y > 2015]):.2f}）｜{np.nanpercentile(N_, 5):.2f}～{np.nanpercentile(N_, 95):.2f}｜{ratio(q5):.2f}')
# 二、個股
rt = np.full_like(C_, np.nan); rt[1:] = C_[1:] / C_[:-1] - 1; sd = pd.DataFrame(rt).rolling(60, min_periods=40).std().to_numpy(); O = []
for t, q in Q.groupby('t'):
    j = q.j.to_numpy(); s = sd[t, j]; P = C_[t + 1:t + 52, j] / OA_[t + 1, j]; P = np.vstack([np.ones(len(j)), P]); M = np.r_[1, TR[t + 1:t + 52] / TR[t]]; r1 = P[1:21] / P[:20] - 1; m1 = (M[1:21] / M[:20] - 1)[:, None]; k5 = np.arange(0, 20, 5); r5 = P[k5 + 5] / P[k5] - 1; m5 = (M[k5 + 5] / M[k5] - 1)[:, None]; h = 2 * s * 5 ** .5; dn, up = P <= .9, P >= 1.1; fd = np.where(dn.any(0), dn.argmax(0), 999); fu = np.where(up.any(0), up.argmax(0), 999)
    zc = [zig(P[:, i], .1) if np.isfinite(P[:, i]).all() else [] for i in range(len(j))]; sm = np.array([[sum(abs(np.log(P[b, i] / P[a, i])) for a, b, d in z if d == s_) for s_ in (1, -1)] + [sum(b - a for a, b, d in z if d == s_) for s_ in (1, -1)] for i, z in enumerate(zc)])
    O.append(pd.DataFrame(dict(i=q.index, t=t, upd=np.nanmean(np.where(np.isfinite(r1), r1 > 0, np.nan), 0), ds=np.nansum(np.where(r1 < 0, -r1, 0), 0), dn_=(r1 < 0).sum(0), us=np.nansum(np.where(r1 > 0, r1, 0), 0), un_=(r1 > 0).sum(0), bd=np.nanmean(r5 <= -h, 0), bu=np.nanmean(r5 >= h, 0), xd=np.nanmean(r5 - m5 <= -h, 0), xu=np.nanmean(r5 - m5 >= h, 0), fd=fd, fu=fu, zu=sm[:, 0], zd=sm[:, 1], nu=sm[:, 2], nd=sm[:, 3], sk=[skew(v[np.isfinite(v)]) if np.isfinite(v).sum() > 10 and np.nanstd(v) > 0 else np.nan for v in r1.T], s=s)))
O = pd.concat(O).set_index('i'); D = Q.join(O.drop(columns='t')); D = D[np.isfinite(D.s) & (D.s > 0)]; D['big'] = D.bd - D.bu; D['bigx'] = D.xd - D.xu
def bs(v): z = pd.DataFrame(dict(v=v.to_numpy(float), y=dt[v.index].year)).dropna(); M = z.groupby('y').v.agg(['sum', 'size']).to_numpy(); w = np.array([M[x].sum(0) for x in rng.integers(0, len(M), (3000, len(M)))]); w = w[:, 0] / w[:, 1]; return z.v.mean() * 100, *(np.percentile(w, [5, 95]) * 100), z.v[z.y <= 2015].mean() * 100, z.v[z.y > 2015].mean() * 100
fm = lambda b: f'{b[0]:+.2f}（{b[1]:+.2f}～{b[2]:+.2f}；{b[3]:+.2f}／{b[4]:+.2f}）'
print('\n二、個股（進名單後）\n組｜上漲天數｜平均跌幅÷漲幅（日）｜日偏態中位｜5 日大跌／大漲比例｜大跌 − 大漲（點）｜減大盤後 大跌 − 大漲（點）｜50 日內先碰 −10%／+10%｜碰到天數中位 −10%／+10%｜10% 波段跌速÷漲速')
for n, c in (('股池', 'al'), ('SP 反面', 'G3'), ('SP 反面＋離高遠', 'G4'), ('SP近高', 'SPn'), ('X1', 'X1')):
    q = D[D[c]]; f1, f2 = q.fd < q.fu, q.fu < q.fd; print(f'{n}｜{q.upd.mean():.0%}｜{(q.ds.sum() / q.dn_.sum()) / (q.us.sum() / q.un_.sum()):.2f}｜{q.sk.median():+.2f}｜{q.bd.mean():.1%}／{q.bu.mean():.1%}｜{fm(bs(q.groupby("t").big.mean()))}｜{fm(bs(q.groupby("t").bigx.mean()))}｜{f1.mean():.0%}／{f2.mean():.0%}｜{q.fd[f1].median():.0f}／{q.fu[f2].median():.0f}｜{(q.zd.sum() / q.nd.sum()) / (q.zu.sum() / q.nu.sum()):.2f}')
o = {}
for t, q in D.groupby('t'):
    A_, B_ = rk(ATR[t, q.j]), q.am.to_numpy(); g = q.G3.to_numpy(); c, u = np.nonzero(~g & np.isfinite(A_))[0], np.nonzero(g & np.isfinite(A_))[0]; ix = c[np.argsort(np.abs(A_[u][:, None] - A_[c]) + np.abs(B_[u][:, None] - B_[c]), 1)[:, :5]]; o[t] = {k: (q[k].to_numpy()[u] - q[k].to_numpy()[ix].mean(1)).mean() for k in ('bd', 'bu', 'big', 'xd', 'xu', 'bigx')}
o = pd.DataFrame(o).T; print('\n三、SP 反面 − 同波動同成交額配對（點）：' + '｜'.join(f'{n} {fm(bs(o[k]))}' for k, n in (('bd', '5 日大跌'), ('bu', '5 日大漲'), ('big', '大跌−大漲'), ('xd', '減大盤 大跌'), ('xu', '減大盤 大漲'), ('bigx', '減大盤 大跌−大漲'))))
# 四、對放空的意義：空單的錢集中在幾天
r, _ = basket(Q.G3); x = -r[ok0]; e = x - 0; z = np.sort(x)[::-1]; k = int(len(x) * .01); print(f'\n四、空 SP 反面（整籃、未扣成本）：全部 {len(x)} 天平均 {x.mean() * 1e4:+.1f} 基點；最好 1%（{k} 天）合計 {z[:k].sum() * 100:+.0f}%、最差 1% 合計 {z[-k:].sum() * 100:+.0f}%；拿掉最好 1% 後每年 {(x.sum() - z[:k].sum()) / len(x) * 24400:+.0f}%'); b = days[ok0][np.argsort(-x)[:k]]; print('   最好 1% 的年份：' + '、'.join(f'{y}:{n}' for y, n in pd.Series(b.year).value_counts().sort_index().items()))
