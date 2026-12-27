# 觀察 O-165：在「SP＋離高 ≤5%」名單內再排序（使用者澄清：排序是在近高名單裡做，不是在全部 SP 股裡做）
# 事前寫定（只看奇數；2007～2024-11-24、排除 2013～2014 訊號月）：
#   名單＝SP 且離 250 日收盤高 ≤5%；當月 ≥6 檔才算（少於 6 檔不必挑）。a+1 開盤買、抱 50 日（附 250 日）
#   主比較＝排序前一半（檔數無條件進位）− 整份名單等權（＝組合層真正的替代做法：全買）。附 前一半 − 後一半
#   主排序＝單月年增＋毛利率增幅 兩項百分位平均（威廉在名單內 99% 過關、近 4 季獲利 91% 為正，都沒得分；此選擇已看過 O-164 第二段，非全盲）
#   並列：使用者原四項、三項、各單項、只剔獲利為負；對照：驚喜、便宜、離高、T_ld、隨機前一半
#   過關＝50 日平均 >0、90% 下緣 >0、兩期皆 >0、≥80% 年度贏（該年至少 4 個有效月才算一年）；50 日大跌率不比整份名單多 1 點以上
from pathlib import Path
s0 = Path(__file__).with_name('sp_ranking.py').read_text(encoding='utf-8'); exec(s0[:s0.index("for nm, D in (('SP 全部'")]); D = prep(Q[Q.near]); D = D[D.groupby('t').j.transform('size') >= 6].copy()
pc = lambda c: p_(D, c).fillna(.5); D['c2'] = (pc('F1') + pc('F2')) / 2; D['c3'] = (pc('F1') + pc('F2') + pc('F4')) / 3; D['c4'] = D.c3 - (D.F3 == 0); D['c2b'] = (pc('F1b') + pc('F2b')) / 2; D['c2s'] = (pc('F1') + pc('F2') + pc('su')) / 3
sz = D.groupby('t').size(); print(f'名單 ≥6 檔：{len(sz)} 個月、每月 {sz.mean():.1f} 檔（中位 {sz.median():.0f}）；各年月數 ' + '、'.join(f'{y}:{n}' for y, n in sz.groupby(dt[sz.index].year).size().items()))
def half(c, h, side=1):
    out = {}
    for t, q in D.groupby('t'):
        q = q.dropna(subset=[f'e{h}'])
        if len(q) < 6: continue
        n = -(-len(q) // 2); o_ = q.sort_values(c, ascending=False, kind='stable'); out[t] = (o_[f'e{h}'].iloc[:n].mean(), o_[f'e{h}'].mean(), o_[f'e{h}'].iloc[n:].mean(), (o_[f'r{h}'].iloc[:n] <= (-.2 if h == 50 else -.3)).sum(), n, (o_[f'r{h}'] <= (-.2 if h == 50 else -.3)).sum(), len(o_), (o_[f'r{h}'].iloc[:n] >= (.2 if h == 50 else .5)).sum(), (o_[f'r{h}'] >= (.2 if h == 50 else .5)).sum())
    return pd.DataFrame(out, index=['a', 'm', 'b', 'tl', 'n', 'tm', 'N', 'ra', 'rm']).T
def yrs(v): g = v.groupby(yo(v)).agg(['mean', 'size']); g = g[g['size'] >= 4]; return g
base = {h: half('c2', h) for h in (50, 250)}
for h in (50, 250): m = base[h].m; print(f'整份名單 贏股池 {h} 日：{fm(bs(m, yo(m)))}；大跌 {base[h].tm.sum() / base[h].N.sum():.1%}、大漲 {base[h].rm.sum() / base[h].N.sum():.1%}')
print('\n排序｜前一半 − 整份名單 50 日｜贏的年度｜前一半 − 後一半 50 日｜大跌、大漲（前一半）｜250 日 前一半 − 整份')
keep = {}
for c, n in (('c2', '★主：年增＋毛利率'), ('c4', '使用者原四項'), ('c3', '三項（去獲利）'), ('F1', '單月年增'), ('F1b', '近 3 月年增'), ('F2', '單季毛利率增幅'), ('F2b', '近 4 季毛利率增幅'), ('c2b', '近 3 月年增＋近 4 季毛利率'), ('F4', '月線威廉數值'), ('su', '對照 驚喜'), ('val', '對照 便宜'), ('dh', '對照 離高'), ('tl', '對照 T_ld'), ('c2s', '附 年增＋毛利率＋驚喜')):
    A, B = half(c, 50), half(c, 250); v = A.a - A.m; w = B.a - B.m; b = bs(v, yo(v)); g = yrs(v); wr_ = (g['mean'] > 0).mean(); tla, tlm = A.tl.sum() / A.n.sum(), A.tm.sum() / A.N.sum(); ok_ = b[0] > 0 and b[1] > 0 and min(b[3:5]) > 0 and wr_ >= .8 and tla <= tlm + .01; keep[c] = v
    print(f'{n}｜{fm(b)}｜{(g["mean"] > 0).sum()}／{len(g)}（{wr_:.0%}）｜{fm(bs(A.a - A.b, yo(v)))}｜{tla:.1%}、{A.ra.sum() / A.n.sum():.1%}｜{fm(bs(w, yo(w)))}{"  ✓過關" if ok_ else ""}')
v = keep['c2']; print('\n主排序 各年 50 日（前一半 − 整份）：' + '、'.join(f'{y}:{P(x)}({k}月)' for y, x, k in v.groupby(yo(v)).agg(['mean', 'size']).itertuples()))
E_ = [(dt[t].year, q.e50.dropna().to_numpy()) for t, q in D.groupby('t') if q.e50.notna().sum() >= 6]; Z = np.array([e[np.argsort(rng.random((4000, len(e))), 1)[:, :-(-len(e) // 2)]].mean(1) - e.mean() for _, e in E_]); Y = np.array([y for y, _ in E_]); ys = [y for y in sorted(set(Y)) if (Y == y).sum() >= 4]; W_ = np.mean([Z[Y == y].mean(0) > 0 for y in ys], 0); mz = Z.mean(0); print(f'隨機前一半：平均 5～95% {P(np.percentile(mz, 5))}～{P(np.percentile(mz, 95))}；達到 80% 年度的機率 {(W_ >= .8).mean():.1%}；主排序平均在隨機中的百分位 {(mz < v.mean()).mean():.1%}')
for mu in (v.mean(), v.mean() / 2): m = np.array([v[yo(v) == y].mean() for y in ys]); m = m - m.mean() + mu; s = rng.choice(m, (5000, len(ys))); print(f'若真實優勢 {P(mu)}：偶數達到 80% 年度的機率約 {((s > 0).mean(1) >= .8).mean():.0%}')
print('\n補：年增 × 毛利率（名單內，減同月名單平均，50 日｜250 日）'); u, m2 = D.F1 >= D.groupby('t').F1.transform('median'), D.F2 > 0
for a, n in ((u & m2, '年增高＋毛利率升'), (u & ~m2, '年增高＋毛利率降'), (~u & m2, '年增低＋毛利率升'), (~u & ~m2, '年增低＋毛利率降')): r = []; [r.append((D[a].groupby('t')[f'e{h}'].mean() - D.groupby('t')[f'e{h}'].mean()).dropna()) for h in (50, 250)]; print(f'  {n}（{a.mean():.0%}）：{fm(bs(r[0], yo(r[0])))}｜{fm(bs(r[1], yo(r[1])))}｜大跌 {tl_(D, a, 50):.1%}')
print('因子相關（名單內）：年增–毛利率', round(p_(D, 'F1').corr(p_(D, 'F2')), 2), '、年增–驚喜', round(p_(D, 'F1').corr(p_(D, 'su')), 2))
