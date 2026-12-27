# 觀察 O-164：SP 股的排序層——月營收成長、毛利率成長、近 4 季獲利為正、月線威廉 > −50（使用者提出）
# 事前寫定：
#   選股層＝SP 股（同 M-497：驚喜、營收＋毛利÷市值 各前 1/3），主看 SP 全部；另看 SP＋離高 ≤5%。每月 a 日收盤排序、a+1 開盤買，50／250 日；同月相減、跨月平均；年區塊 90%；兩期 2007–15／2016–24
#   F1 單月營收年增（另 近 3 月）；F2 最近已公布單季毛利率 − 去年同季（另 近 4 季版）；F3 近 4 季歸屬淨利合計 >0；F4 月線威廉 14 個月（含當月未完成月 K，還原高低）> −50（連續版＝數值越高越好）
#   連續因子＝SP 內高 1/3 − 低 1/3（缺值不入）；二元＝是 − 否（兩邊各 ≥5 檔的月份）
#   合成分＝F1 ≥ SP 中位、F2 >0、F3、F4 各 1 分（缺值 0 分）；合成名次＝F1、F2、F4 百分位平均，F3 不符扣 1
#   前 10 名 vs 隨機 10 檔（1,000 次）；對照排序：驚喜、便宜、離高、T_ld、兩者平均
#   「有排序價值」＝50 日 >0、90% 下緣 >0、兩期皆 >0，且 250 日 >0、兩期皆 >0；尾部另報
#   資料：奇數、2007～2024-11-24、排除 2013～2014 訊號月。選股層另條件「離高」已過偶數（M-497），本項仍是探索
from pathlib import Path
s = Path(__file__).with_name('rev_sp_decompose.py').read_text(encoding='utf-8'); exec(s[:s.index('def res(a, b)')]); from collections import defaultdict
W0 = wb._d(); cal = pd.PeriodIndex(dt, freq='M'); first = pd.Series(np.arange(len(dt)), index=cal).groupby(level=0).min(); HI, LO, CL = (np.asarray(getattr(W0, c), float) for c in 'HLC'); S_ = FT['年增驚喜']; TL = f_('tld'); rng = np.random.default_rng(164); RVq = Qn('Revenue'); GMq = GPq / np.where(RVq > 0, RVq, np.nan); GM4 = GP / np.where(RT > 0, RT, np.nan)
print('還原高低檢查：', *(f'{x[np.isfinite(CL) & np.isfinite(HI)].mean():.4f}' for x in (HI >= CL * .999, LO <= CL * 1.001))); o = []
for i in allm:
    a = A2[i]; yr = dt[a].year
    if yr < 2007 or yr in (2013, 2014) or a + 51 >= T: continue
    j = np.nonzero(U[a] & odd & np.isfinite(y1[i]))[0]; k = max([x for x in range(len(qi)) if dls[x] <= dt[a]], default=-1); mv = S12[i, j] / np.exp(LS[i, j]); gp = rk(GP[k, j] / mv) if k >= 0 else np.full(len(j), np.nan); val = rk(rk(LS[i, j]) + gp); su = rk(S_[i, j]); b = X.V[a + 1, j] & (X.OA[a + 1, j] > 0) & ~X.LU[a + 1, j] & ~X.OS[a + 1, j]
    f0 = int(first.get(cal[a] - 13, 0)); hh, ll = np.nanmax(HI[f0:a + 1, j], 0), np.nanmin(LO[f0:a + 1, j], 0); wr = -100 * (hh - CL[a, j]) / np.where(hh > ll, hh - ll, np.nan); nn = np.full(len(j), np.nan)
    D = dict(t=a, y=yr, j=j, sp=(val > .67) & (su > .67), near=DH[a, j] >= -.05, F1=y1[i, j], F1b=y3[i, j], F2=GMq[k, j] - GMq[k - 4, j] if k >= 4 else nn, F2b=GM4[k, j] - GM4[k - 4, j] if k >= 4 else nn, F3=np.where(np.isfinite(NT[k, j]), (NT[k, j] > 0) * 1., np.nan) if k >= 0 else nn, F4=wr, su=su, val=val, dh=DH[a, j], tl=TL[a, j], b=b)
    for h in (50, 250): z = op(a + 1 + h, j) / op(a + 1, j) - 1 if a + 1 + h < T else nn; z = np.where(b, z, np.nan); D[f'r{h}'] = z; D[f'e{h}'] = z - np.nanmean(z) if np.isfinite(z).any() else z
    o.append(pd.DataFrame(D)[lambda z: z.b & z.sp])
Q = pd.concat(o, ignore_index=True); Q['pr'] = Q.val + Q.su; p_ = lambda D, c: D.groupby('t')[c].rank(pct=True)
def prep(D): D = D.copy(); D['s1'] = D.F1 >= D.groupby('t').F1.transform('median'); D['s2'], D['s3'], D['s4'] = D.F2 > 0, D.F3 == 1, D.F4 > -50; D['score'] = D[['s1', 's2', 's3', 's4']].sum(axis=1); D['comb'] = (p_(D, 'F1').fillna(.5) + p_(D, 'F2').fillna(.5) + p_(D, 'F4').fillna(.5)) / 3 - (D.F3 == 0); D['fund'] = (p_(D, 'F1').fillna(.5) + p_(D, 'F2').fillna(.5)) / 2 - (D.F3 == 0); return D
def bs(v, y): z = pd.DataFrame(dict(v=np.asarray(v, float), y=np.asarray(y))).dropna(); M = z.groupby('y').v.agg(['sum', 'size']).to_numpy(); w = np.array([M[ix].sum(0) for ix in rng.integers(0, len(M), (4000, len(M)))]); w = w[:, 0] / w[:, 1]; return z.v.mean(), *np.percentile(w, [5, 95]), z.v[z.y <= 2015].mean(), z.v[z.y > 2015].mean(), len(z)
P = lambda v: f'{v * 100:+.1f}'; fm = lambda b: f'{P(b[0])}（{P(b[1])}～{P(b[2])}；{P(b[3])}／{P(b[4])}）'; yo = lambda v: dt[v.index].year
def dif(D, a, b, c, mn=5): g = lambda m: D[m].dropna(subset=[c]).groupby('t')[c].agg(['mean', 'size']); x, y = g(a), g(b); v = (x['mean'][x['size'] >= mn] - y['mean'][y['size'] >= mn]).dropna(); return bs(v, yo(v))
tl_ = lambda D, m, h: (D[f'r{h}'][m] <= (-.2 if h == 50 else -.3)).sum() / max(D[f'r{h}'][m].notna().sum(), 1); ok = lambda a, b: a[0] > 0 and a[1] > 0 and min(a[3:5]) > 0 and b[0] > 0 and min(b[3:5]) > 0
for nm, D in (('SP 全部', prep(Q)), ('SP＋離高 ≤5%', prep(Q[Q.near]))):
    mn = 5 if nm == 'SP 全部' else 3; print(f'\n═══ {nm}：{len(D)} 筆、每月 {len(D) / D.t.nunique():.0f} 檔；贏股池 50 日 {fm(bs((v := D.groupby("t").e50.mean()), yo(v)))}、250 日 {fm(bs((v := D.groupby("t").e250.mean().dropna()), yo(v)))}'); print('  涵蓋率', '、'.join(f'{c} {D[c].notna().mean():.0%}' for c in ('F1', 'F2', 'F3', 'F4')), '；符合比例', '、'.join(f'{n} {D[c].mean():.0%}' for c, n in (('s2', '毛利率升'), ('s3', '獲利為正'), ('s4', '威廉 > −50'))))
    print('  一、二元條件（是 − 否）')
    for c, n in (('s2', '毛利率年增 >0'), ('s3', '近 4 季獲利 >0'), ('s4', '月線威廉 > −50')): bad = D[{'s2': 'F2', 's3': 'F3', 's4': 'F4'}[c]].notna(); a, b = D[c] & bad, ~D[c] & bad; u, v = dif(D, a, b, 'e50', mn), dif(D, a, b, 'e250', mn); print(f'    {n}：50 日 {fm(u)}、250 日 {fm(v)}［{u[5]} 月］｜50 日大跌 {tl_(D, a, 50):.1%} vs {tl_(D, b, 50):.1%}、250 日 {tl_(D, a, 250):.1%} vs {tl_(D, b, 250):.1%}{"  ★" if ok(u, v) else ""}')
    print('  二、連續排序（高 1/3 − 低 1/3）')
    for c, n in (('F1', '單月年增'), ('F1b', '近 3 月年增'), ('F2', '單季毛利率增幅'), ('F2b', '近 4 季毛利率增幅'), ('F4', '月線威廉數值'), ('fund', '基本面三項合成'), ('comb', '四項合成名次'), ('su', '對照 驚喜強度'), ('val', '對照 便宜程度'), ('pr', '對照 驚喜＋便宜'), ('dh', '對照 離高'), ('tl', '對照 T_ld')): r = p_(D, c); u, v = dif(D, r > 2 / 3, r <= 1 / 3, 'e50', mn), dif(D, r > 2 / 3, r <= 1 / 3, 'e250', mn); print(f'    {n}：50 日 {fm(u)}、250 日 {fm(v)}｜50 日大跌 {tl_(D, r > 2 / 3, 50):.1%} vs {tl_(D, r <= 1 / 3, 50):.1%}、250 日 {tl_(D, r > 2 / 3, 250):.1%} vs {tl_(D, r <= 1 / 3, 250):.1%}{"  ★" if ok(u, v) else ""}')
    print('  三、合成 0～4 分'); [print(f'    {s_} 分：{len(q)} 筆（{len(q) / len(D):.0%}）50 日 {P(q.groupby("t").e50.mean().mean())}、250 日 {P(q.groupby("t").e250.mean().mean())}｜大跌 {tl_(D, D.score == s_, 50):.1%}、{tl_(D, D.score == s_, 250):.1%}') for s_, q in D.groupby('score')]
    print('  四、每月前 10 名（贏股池；百分位＝和隨機 10 檔 1,000 次比）'); rd_ = {}; G_ = [q for _, q in D.groupby('t') if len(q) > 12]
    for h in (50, 250): E_ = [q[f'e{h}'].dropna().to_numpy() for q in G_]; E_ = [e for e in E_ if len(e) > 12]; rd_[h] = np.mean([e[np.argsort(rng.random((1000, len(e))), 1)[:, :10]].mean(1) for e in E_], 0)
    print(f'    隨機 10 檔：50 日 {P(rd_[50].mean())}（5～95% {P(np.percentile(rd_[50], 5))}～{P(np.percentile(rd_[50], 95))}）、250 日 {P(rd_[250].mean())}（{P(np.percentile(rd_[250], 5))}～{P(np.percentile(rd_[250], 95))}）；{len(G_)} 月')
    for c, n in (('F1', '單月年增'), ('F2', '單季毛利率增幅'), ('F4', '月線威廉數值'), ('fund', '基本面三項合成'), ('comb', '四項合成名次'), ('su', '對照 驚喜強度'), ('val', '對照 便宜程度'), ('pr', '對照 驚喜＋便宜'), ('dh', '對照 離高'), ('tl', '對照 T_ld')):
        z = {h: pd.Series({q.t.iloc[0]: q.dropna(subset=[f'e{h}']).nlargest(10, c)[f'e{h}'].mean() for q in G_ if q[f'e{h}'].notna().sum() > 12}) for h in (50, 250)}; print(f'    {n}：50 日 {fm(bs(z[50], yo(z[50])))} 百分位 {(rd_[50] < z[50].mean()).mean():.0%}、250 日 {fm(bs(z[250], yo(z[250])))} 百分位 {(rd_[250] < z[250].mean()).mean():.0%}')
D = prep(Q); print('\n五、因子間相關（同月排名）'); C_ = pd.DataFrame({n: p_(D, c) for c, n in (('F1', '年增'), ('F2', '毛利率增'), ('F3', '獲利'), ('F4', '威廉'), ('su', '驚喜'), ('val', '便宜'), ('dh', '離高'), ('tl', 'T_ld'))}); print(C_.corr().round(2).to_string()); a = D.s4 & D.near; print('  威廉 > −50 之內，離高 ≤5% − 其他：50 日', fm(dif(D, D.s4 & D.near, D.s4 & ~D.near, 'e50')), '、250 日', fm(dif(D, D.s4 & D.near, D.s4 & ~D.near, 'e250')), '｜離高 >5% 之內，威廉 > −50 − 其他：50 日', fm(dif(D, ~D.near & D.s4, ~D.near & ~D.s4, 'e50')), '、250 日', fm(dif(D, ~D.near & D.s4, ~D.near & ~D.s4, 'e250')))
