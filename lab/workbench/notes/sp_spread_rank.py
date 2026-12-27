# 觀察 O-179（奇數）：①價差能不能當 SP 近高名單的排序（使用者提出）②保留集能不能確認「價差 <5% 較弱」；早期是不是雜訊較多（使用者看法）
# 事前寫定：
#   排序＝與 O-165 完全同法、同標準：近高名單 ≥6 檔的月份，前一半（無條件進位）− 整份，a+1 開盤買、50 日；過關＝平均 >0、90% 下緣 >0、兩期皆 >0、≥80% 年度贏、大跌率不比整份多 1 點以上
#   兩種寫法：原值（越大越前）；封頂 20%（20% 以上視為同分，同分隨機 200 次平均——因 O-178 看到 20% 以上不再變好）。對照 O-165 的 T_ld、離高、主排序、隨機一半
#   組合用法：名單 >10 檔時取前 10（≤10 檔照舊，1/max(n,10)），抱到下次換股、扣 1.07%，兩期都要 ≥ 整份才算有用
#   保留集能力：用 2016–24 奇數連續 21 個月的窗格，估「價差 <5% − 其他」的離散；全部代碼的筆數約兩倍 → 標準差 ÷ √2；算真實差 −4.8、減半、0 時，看到負值與看到顯著的機率（不看保留集任何資料）
#   「早期雜訊較多」＝2007–15 名單內個股離散（去月平均後的標準差）大於 2016–24
#   資料：奇數、2007～2024-11-24、排除 2013～2014；排序層已在 M-498 結案（不換因子重測）→ 本項只是觀察，過了也不能直接用
from pathlib import Path
s1 = Path(__file__).with_name('sp_near_ranking.py').read_text(encoding='utf-8'); exec(s1[:s1.index("keep = {}")])
C_ = pd.DataFrame(np.asarray(wb._d().C, float)); e12, e200 = (C_.ewm(span=k, adjust=False).mean().to_numpy() for k in (12, 200)); SPR = np.where(C_.expanding().count().to_numpy() >= 200, (e12 - e200) / e200 * 100, np.nan); D['spr'] = SPR[D.t.to_numpy(), D.j.to_numpy()]; rng = np.random.default_rng(179); print('缺價差', D.spr.isna().sum()); D['spr'] = D.spr.fillna(0); D['cap'] = D.spr.clip(upper=20)
def show(n, v, A, extra=''): b = bs(v, yo(v)); g = yrs(v); wr_ = (g['mean'] > 0).mean(); tl, tm = A.tl.sum() / A.n.sum(), A.tm.sum() / A.N.sum(); ok_ = b[0] > 0 and b[1] > 0 and min(b[3:5]) > 0 and wr_ >= .8 and tl <= tm + .01; print(f'  {n}：{fm(b)}｜贏 {(g["mean"] > 0).sum()}／{len(g)} 年｜大跌 {tl:.1%}（整份 {tm:.1%}）、大漲 {A.ra.sum() / A.n.sum():.1%}（{A.rm.sum() / A.N.sum():.1%}）{extra}{"  ✓過關" if ok_ else "  ✗"}'); return g
print('\n一、前一半 − 整份，50 日')
KP = {}
for c, n in (('spr', '價差 原值'), ('tl', '對照 T_ld'), ('dh', '對照 離高'), ('c2', '對照 年增＋毛利率（M-498 偶數不過）')): A = half(c, 50); B = half(c, 250); w = B.a - B.m; g = show(n, A.a - A.m, A, f'｜250 日 {fm(bs(w, yo(w)))}'); KP[c] = A.a - A.m; print('      各年 ' + '、'.join(f'{y}:{P(v)}' for y, v in g['mean'].items())) if c == 'spr' else None
acc = []
for _ in range(200): D['cr'] = D.cap + rng.random(len(D)) * 1e-6; acc.append(half('cr', 50))
A = sum(a for a in acc) / 200; g = show('價差 封頂 20%', A.a - A.m, A); print('      各年 ' + '、'.join(f'{y}:{P(v)}' for y, v in g['mean'].items())); KP['cap'] = A.a - A.m
E_ = [(dt[t].year, q.e50.dropna().to_numpy()) for t, q in D.groupby('t') if q.e50.notna().sum() >= 6]; Z = np.array([e[np.argsort(rng.random((4000, len(e))), 1)[:, :-(-len(e) // 2)]].mean(1) - e.mean() for _, e in E_]); mz = Z.mean(0); print(f'  隨機一半：5～95% {P(np.percentile(mz, 5))}～{P(np.percentile(mz, 95))}；價差原值百分位 {(mz < KP["spr"].mean()).mean():.0%}、封頂 {(mz < KP["cap"].mean()).mean():.0%}')
print('  等級相關（名單內）：價差–T_ld', round(p_(D, 'spr').corr(p_(D, 'tl')), 2), '、價差–年增＋毛利率', round(p_(D, 'spr').corr(p_(D, 'c2')), 2))
print('  前一半裡價差 ≥20% 的占比', f'{pd.concat([q.nlargest(-(-len(q) // 2), "spr") for _, q in D.groupby("t")]).spr.ge(20).mean():.0%}', '；分四等分（減整份）', '、'.join(P((q_ := D[(p_(D, 'spr') > a) & (p_(D, 'spr') <= a + .25)]).groupby('t').e50.mean().sub(D.groupby('t').e50.mean()).mean()) + f'（大跌 {(q_.r50 <= -.2).mean():.1%}）' for a in (0, .25, .5, .75)))
print('\n二、組合用法（抱到下次換股、扣 1.07%；奇數名單，>10 檔取前 10）'); D2 = prep(Q[Q.near]); D2['spr'] = np.nan_to_num(SPR[D2.t.to_numpy(), D2.j.to_numpy()]); ds_ = sorted(A2[i] for i in allm); r_ = np.full(len(D2), np.nan)
for t, ix in D2.groupby('t').indices.items():
    n_ = next((v for v in ds_ if v > t), None)
    if n_ and n_ + 1 < T: j = D2.j.to_numpy()[ix]; r_[ix] = op(n_ + 1, j) / op(t + 1, j) - 1
D2['m'] = r_ - .0107; D2['cap'] = D2.spr.clip(upper=20); D2 = D2[D2.m.notna()]; nn = D2.groupby('t').size(); yq = dt[nn.index].year; ann = lambda v: np.prod(1 + v) ** (12 / len(v)) - 1; mdd = lambda v: ((1 + v).cumprod() / np.maximum.accumulate(np.maximum((1 + v).cumprod(), 1)) - 1).min(); R = {'整份': D2.groupby('t').m.sum() / np.maximum(nn, 10)}
for c, n in (('spr', '價差原值 前 10'), ('tl', 'T_ld 前 10')): R[n] = D2.sort_values(c, ascending=False, kind='stable').groupby('t').head(10).groupby('t').m.sum() / 10
R['價差封頂 20% 前 10'] = sum(D2.assign(z=D2.cap + rng.random(len(D2)) * 1e-6).sort_values('z', ascending=False).groupby('t').head(10).groupby('t').m.sum() / 10 for _ in range(100)) / 100; R['隨機 10 檔'] = sum(D2.assign(z=rng.random(len(D2))).sort_values('z').groupby('t').head(10).groupby('t').m.sum() / 10 for _ in range(100)) / 100
print(f'  >10 檔的月份 {(nn > 10).sum()}／{len(nn)}'); [print(f'  {n}：年化 {ann(v.to_numpy()):.1%}（{ann(v[yq <= 2015].to_numpy()):.1%}／{ann(v[yq > 2015].to_numpy()):.1%}）、月頻回撤 {mdd(v.to_numpy()):.1%}（{mdd(v[yq <= 2015].to_numpy()):.1%}／{mdd(v[yq > 2015].to_numpy()):.1%}）') for n, v in R.items()]
print('\n三、早期雜訊與保留集能力'); W = Q[Q.near].copy(); W['spr'] = SPR[W.t.to_numpy(), W.j.to_numpy()]; W = W[W.e50.notna() & W.spr.notna()]; W['lo'] = (W.spr < 5) * 1.; W['d'] = W.e50 - W.groupby('t').e50.transform('mean'); W['z'] = W.lo - W.groupby('t').lo.transform('mean'); L = W.y > 2015
print(f'  名單內個股離散（去月平均）2007–15 {W.d[~L].std():.1%}（{(~L).sum()} 筆）、2016–24 {W.d[L].std():.1%}（{L.sum()} 筆）；價差 <5% 2007–15 {int(W.lo[~L].sum())} 筆、2016–24 {int(W.lo[L].sum())} 筆'); f = lambda q: (q.z * q.d).sum() / (q.z ** 2).sum(); print(f'  <5% − 其他：2007–15 {P(f(W[~L]))}、2016–24 {P(f(W[L]))}'); se = lambda q: W.d[L].std() / np.sqrt((q.z ** 2).sum()); print(f'  估計誤差（標準差）2007–15 {se(W[~L]):.1%}、2016–24 {se(W[L]):.1%}')
ms = sorted(W.t[L].unique()); v = np.array([f(W[W.t.isin(ms[i:i + 21])]) for i in range(len(ms) - 20)]); nl = np.array([W.lo[W.t.isin(ms[i:i + 21])].sum() for i in range(len(ms) - 20)]); m0 = f(W[L]); sd = v.std() / 2 ** .5; from statistics import NormalDist as N_; print(f'  連續 21 個月窗格 {len(v)} 個：差 {P(v.min())}～{P(v.max())}、標準差 {v.std():.1%}、每窗 <5% 筆數中位 {np.median(nl):.0f}；負值占 {(v < 0).mean():.0%} → 全部代碼估計誤差約 {sd:.1%}')
sd2 = max(sd, W.d[L].std() / np.sqrt(2 * np.median([(W.z[W.t.isin(ms[i:i + 21])] ** 2).sum() for i in range(len(ms) - 20)]))); print(f'  採較保守者 {sd2:.1%}：' + '；'.join(f'真實差 {P(e)} → 看到負值 {N_(e, sd2).cdf(0):.0%}、看到顯著（95%）{N_(e, sd2).cdf(-1.645 * sd2):.0%}' for e in (m0, m0 / 2, 0)))
