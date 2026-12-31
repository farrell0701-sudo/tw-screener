# 觀察 O-220 第二段：SP 反面（驚喜低＋貴）的查核與「放空那一邊」的實際價值。寫於看第一段結果之後、看本段任何結果之前
# ①抽 4 筆用原始未還原價手算 ②同波動同成交額配對（最近 5 檔）③對大盤敏感度（beta）④每月換掉幾成
# ⑤每日帳：名單 a+1 開盤進、下一個名單日 +1 開盤出（連續持有）；空弱股等權；成本 股票期貨每邊 0.15%（壞情況 0.30%）、每月全部換倉（轉倉）；台指期每邊 0.02%；大盤用報酬指數（期貨逆價差未計，兩種空法同樣忽略）
#   籃子：W1 SP 反面全部、W2 成交額前 1/3、W3 有股票期貨（近 20 日量中位 ≥50 口，且 ≥3 檔才做；檔數少）、W4 SP 反面＋離高遠
#   A（獨立）＝多大盤 1＋空弱股 1：淨夏普 >1.5、和 X1＋SP 週相關 <0.40、X1＋SP 最差 10% 週平均為正（使用者 2026-12-28 標準）
#   B（搭配）＝主策略 100＋期貨帳戶現金 20，空弱股名目 0.5 倍主策略。對照：放現金、改空同樣名目的台指期
#     「有用」＝W2、W3 都要：夏普比放現金高且比空台指期高 ≥0.10（兩期都要 >0）、最大回撤比放現金淺 ≥3 點
# 事前預期：A 過 5%；B 過 35%（W3 檔數少會拖累）；配對後仍為負 80%
from pathlib import Path
s = Path(__file__).with_name('weak_stocks_short.py').read_text(encoding='utf-8'); exec(s[:s.index('rows = []; LDk')].replace("s0 = Path", "s0_ = Path")); CA = Path(__file__).resolve().parents[2] / 'cache'; Q = pd.read_pickle(CA / 'weak_short.pkl'); rng = np.random.default_rng(2201)
def bs2(v): z = pd.DataFrame(dict(v=v.to_numpy(float), y=dt[v.index].year)).dropna(); M = z.groupby('y').v.agg(['sum', 'size']).to_numpy(); w = np.array([M[ix].sum(0) for ix in rng.integers(0, len(M), (4000, len(M)))]); w = w[:, 0] / w[:, 1]; return z.v.mean() * 100, np.percentile(w, 2.5) * 100, np.percentile(w, 97.5) * 100, z.v[z.y <= 2015].mean() * 100, z.v[z.y > 2015].mean() * 100
FM = lambda b: f'{b[0]:+.2f}（{b[1]:+.2f}～{b[2]:+.2f}；{b[3]:+.2f}／{b[4]:+.2f}）'
RP = np.asarray(wb.f('price_raw').a, float); G = Q[Q.G3]
print('① 抽查（代碼、名單日、還原 20 日報酬；未還原收盤 a+1 → a+21 對照）')
for r in G.sample(4, random_state=7).itertuples(): print(f'  {sid[r.j]} {str(dt[r.t])[:10]} 還原開盤算 {r.r20 * 100:+.1f}%｜未還原收盤 {(RP[r.t + 21, r.j] / RP[r.t + 1, r.j] - 1) * 100:+.1f}%｜驚喜 {S_[[i for i in allm if (mi[i] + 1) == pd.Period(dt[r.t], "M")][0], r.j]:+.2f}、離高 {DH[r.t, r.j] * 100:.0f}%')
ATR = f_('atrp', n=20); o, bal = [], []
for t, q in Q.groupby('t'):
    A_, B_ = rk(ATR[t, q.j]), q.am.to_numpy(); z = {h: q[f'r{h}'].to_numpy() for h in (20, 50)}; g = q.G3.to_numpy(); c = np.nonzero(~g & np.isfinite(z[50]) & np.isfinite(A_))[0]; u = np.nonzero(g & np.isfinite(z[50]) & np.isfinite(A_))[0]; D_ = np.abs(A_[u][:, None] - A_[c]) + np.abs(B_[u][:, None] - B_[c]); ix = c[np.argsort(D_, 1)[:, :5]]; o.append((t, *[(z[h][u] - z[h][ix].mean(1)).mean() for h in (20, 50)])); bal.append((A_[u].mean(), A_[ix].mean(), B_[u].mean(), B_[ix].mean()))
o = pd.DataFrame(o).set_index(0); b_ = np.mean(bal, 0); print(f'② 同波動、同成交額配對：20 日 {FM(bs2(o[1]))}、50 日 {FM(bs2(o[2]))}｜平衡 波動 {b_[0]:.2f}／{b_[1]:.2f}、成交額 {b_[2]:.2f}／{b_[3]:.2f}')
g20 = G.groupby('t').r20.mean(); mk = pd.Series({t: TR[t + 20] / TR[t] - 1 for t in g20.index}); be = np.polyfit(mk, g20, 1); up = mk > 0; print(f'③ 對大盤 beta {be[0]:.2f}、扣掉後每 20 日 {be[1] * 100:+.2f}%；大盤漲的月 弱股−大盤 {(g20 - mk)[up].mean() * 100:+.2f}、跌的月 {(g20 - mk)[~up].mean() * 100:+.2f}')
ts = sorted(Q.t.unique()); L = {t: set(q.j) for t, q in G.groupby('t')}; print(f'④ 每月換掉 {np.mean([1 - len(L[a] & L[b]) / len(L[a]) for a, b in zip(ts[:-1], ts[1:]) if b - a < 30]):.0%}')
ind = np.asarray(d.industry).astype(str); vc = pd.Series(ind[G.j]).value_counts(normalize=True)[:6]; va = pd.Series(ind[Q.j]).value_counts(normalize=True); print('   產業（現況分類）占比／股池占比：' + '、'.join(f'{k} {v:.0%}／{va[k]:.0%}' for k, v in vc.items()))
g_ = lambda D: (lambda v: v.groupby(dt[v.index].year).mean() * 100)(D.groupby('t').m20.mean()); print('   分年 20 日減大盤：' + '、'.join(f'{y}:{v:+.1f}' for y, v in g_(G).items()))
OA_, C_ = np.asarray(X.OA, float), np.asarray(X.Cf, float); OA_ = np.where(OA_ > 0, OA_, C_)
def book(msk, mn=3):   # 每日報酬（等權買進後漂移），未持有＝0
    r = np.zeros(T); on = np.zeros(T, bool); nn = []
    for a, b in zip(ts, ts[1:] + [None]):
        b = b if b is not None and b - a < 30 else a + 21; j = Q.j[(Q.t == a) & msk].to_numpy(); j = j[C_[a + 1, j] > 0]; b = min(b, T - 2)
        if len(j) < mn: continue
        nn.append(len(j)); P_ = np.vstack([OA_[a + 1, j], C_[a + 1:b + 1, j], OA_[b + 1, j]]); P_ = pd.DataFrame(P_).ffill().to_numpy(); v = (P_ / P_[0]).mean(1); x = v[1:] / v[:-1] - 1; r[a + 1:b + 1] += x[:-1]; r[b + 1] += x[-1]; on[a + 1:b + 1] = True; cost[id(msk)][a + 1] += 1
    return r, on, np.mean(nn), len(nn)
cost = {}; xs = pd.read_pickle(CA / 'x1sp_daily.pkl')['組合'].reindex(pd.DatetimeIndex(dt[:T])); mkd = np.r_[0, TR[1:T] / TR[:T - 1] - 1]; days = pd.DatetimeIndex(dt[:T]); sh = lambda x: x.mean() / x.std() * 244 ** .5; md = lambda x: ((lambda e: (e / np.maximum.accumulate(e) - 1).min())(np.r_[1, np.cumprod(1 + x)])) * 100; an = lambda x: (np.prod(1 + x) ** (244 / len(x)) - 1) * 100
print('\n⑤ 每日帳'); wk = days.to_period('W')
for nm, m in (('W1 SP 反面全部', Q.G3), ('W2 成交額前 1/3', Q.G3 & (Q.am > 2 / 3)), ('W3 有股票期貨', Q.G3 & Q.fut), ('W4 SP 反面＋離高遠', Q.G4)):
    cost[id(m)] = np.zeros(T); r, on, n1, n2 = book(m); en_ = cost[id(m)]; ok = on & xs.notna().to_numpy() & (days >= '2007-01-01'); first = np.argmax(ok); per = {'全': ok, '07–15': ok & (days.year <= 2015), '16–24': ok & (days.year > 2015)}; print(f'{nm}：每月 {n1:.0f} 檔、{n2} 個月、{str(days[first])[:7]} 起、持有 {ok.sum()} 天')
    for c in (0, .0015, .003):
        w_ = lambda k: (mkd - r - en_ * 2 * (c + (.0002 if c else 0)))[per[k]]; q = pd.DataFrame(dict(a=mkd - r - en_ * 2 * (c + (.0002 if c else 0)), b=xs.to_numpy(), w=wk))[ok].groupby('w')[['a', 'b']].sum(); lo = q.b <= q.b.quantile(.1); print(f'  A 多大盤空弱股 成本每邊 {c:.2%}：夏普 {sh(w_("全")):.2f}（{sh(w_("07–15")) if per["07–15"].sum() > 200 else np.nan:.2f}／{sh(w_("16–24")):.2f}）、年化 {an(w_("全")):+.1f}%、回撤 {md(w_("全")):.1f}%、和 X1＋SP 週相關 {q.a.corr(q.b):+.2f}、X1＋SP 最差 10% 週 {q.a[lo].mean() * 100:+.2f}%')
    base = xs.to_numpy()
    for k in ('全', '07–15', '16–24'):
        p_ = per[k]
        if p_.sum() < 200: continue
        out = []
        for tag, h in (('放現金', 0 * r), ('空台指期', -mkd - en_ * 2 * .0002), ('空弱股', -r - en_ * 2 * .0015), ('空弱股（成本 0.30%）', -r - en_ * 2 * .003)): x = ((base + .5 * h) / 1.2)[p_]; out.append(f'{tag} {sh(x):.2f}／{md(x):.1f}%／{an(x):+.1f}%')
        print(f'  B {k}（夏普／回撤／年化）：' + '｜'.join(out))
    x1, x2 = ((base + .5 * (-r - en_ * .003)) / 1.2)[ok], ((base + .5 * (-mkd - en_ * .0004)) / 1.2)[ok]; x0 = (base / 1.2)[ok]; n = len(x1); bb = [(sh(x1[i]) - sh(x2[i]), sh(x1[i]) - sh(x0[i])) for i in ((np.add.outer(rng.integers(0, n, n // 60 + 1), np.arange(60)) % n).ravel()[:n] for _ in range(1000))]; bb = np.array(bb); print(f'  夏普差 90%：空弱股 − 空台指期 {np.percentile(bb[:, 0], 5):+.2f}～{np.percentile(bb[:, 0], 95):+.2f}；空弱股 − 放現金 {np.percentile(bb[:, 1], 5):+.2f}～{np.percentile(bb[:, 1], 95):+.2f}')
