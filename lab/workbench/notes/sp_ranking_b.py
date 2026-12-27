# 觀察 O-164 補充（看過 sp_ranking.py 結果後才設計，屬事後追問，不列判定）
# 1 威廉 > −50 之內基本面還有沒有增量；2 前 10 名成對比較：四項合成 vs 威廉、vs 離高、vs SP＋離高 ≤5% 整組；3 虧損股拆「本季已轉盈」與否；4 五等分曲線形狀；5 鄰近門檻（威廉 6／12／14／20／24 個月、−60～−30）
from pathlib import Path
s0 = Path(__file__).with_name('sp_ranking.py').read_text(encoding='utf-8'); exec(s0[:s0.index("for nm, D in (('SP 全部'")]); D = prep(Q); n0 = lambda c: p_(D, c); W = D.s4
print('一、威廉 > −50 之內的基本面增量（50 日｜250 日）')
for c, n in (('F1', '單月年增 高1/3−低1/3'), ('F2', '毛利率增幅 高1/3−低1/3'), ('fund', '基本面合成 高1/3−低1/3'), ('su', '對照 驚喜')):
    for nm, m in (('威廉 > −50', D.s4), ('威廉 ≤ −50', ~D.s4)): r = D[m].groupby('t')[c].rank(pct=True).reindex(D.index); print(f'  {nm}｜{n}：{fm(dif(D, r > 2 / 3, r <= 1 / 3, "e50"))}｜{fm(dif(D, r > 2 / 3, r <= 1 / 3, "e250"))}')
print(f'  威廉 > −50 之內 毛利率升 − 降：{fm(dif(D, W & D.s2, W & ~D.s2, "e50"))}｜{fm(dif(D, W & D.s2, W & ~D.s2, "e250"))}；獲利 − 虧損：{fm(dif(D, W & D.s3, W & (D.F3 == 0), "e50", 3))}｜{fm(dif(D, W & D.s3, W & (D.F3 == 0), "e250", 3))}')
D['wm'] = (p_(D, 'F4') + p_(D, 'F2').fillna(.5)) / 2; D['wmy'] = (p_(D, 'F4') + p_(D, 'F2').fillna(.5) + p_(D, 'F1')) / 3; D['ws'] = (p_(D, 'F4') + p_(D, 'su')) / 2; D['wsm'] = (p_(D, 'F4') + p_(D, 'su') + p_(D, 'F2').fillna(.5)) / 3
top = {c: {h: pd.Series({t: q.dropna(subset=[f'e{h}']).nlargest(10, c)[f'e{h}'].mean() for t, q in D.groupby('t') if q[f'e{h}'].notna().sum() > 12}) for h in (50, 250)} for c in ('F4', 'dh', 'tl', 'su', 'F2', 'fund', 'comb', 'wm', 'wmy', 'ws', 'wsm')}; nr = {h: D[D.near].dropna(subset=[f'e{h}']).groupby('t')[f'e{h}'].agg(['mean', 'size']).query('size>=3')['mean'] for h in (50, 250)}
idx = {c: {t: set(q.nlargest(10, c).j) for t, q in D.groupby('t')} for c in top}; ov = lambda a, b: np.mean([len(idx[a][t] & idx[b][t]) / 10 for t in idx[a]]); print('二、每月前 10 名成對差（50 日｜250 日）')
for a, b, n in (('comb', 'F4', '四項合成 − 威廉'), ('comb', 'dh', '四項合成 − 離高'), ('comb', 'su', '四項合成 − 驚喜'), ('comb', 'tl', '四項合成 − T_ld'), ('wm', 'F4', '威廉＋毛利率 − 威廉'), ('ws', 'F4', '威廉＋驚喜 − 威廉'), ('wsm', 'F4', '威廉＋驚喜＋毛利率 − 威廉'), ('comb', 'wmy', '四項 − 去掉獲利那項')): r = [(top[a][h] - top[b][h]).dropna() for h in (50, 250)]; print(f'  {n}：{fm(bs(r[0], yo(r[0])))}｜{fm(bs(r[1], yo(r[1])))}；重疊 {ov(a, b):.0%}')
for c, n in (('comb', '四項合成前 10'), ('F4', '威廉前 10'), ('wsm', '威廉＋驚喜＋毛利率前 10')): r = [(top[c][h] - nr[h]).dropna() for h in (50, 250)]; q = pd.concat([x.nlargest(10, c) for _, x in D.groupby('t')]); print(f'  {n} − SP＋離高 ≤5% 整組：{fm(bs(r[0], yo(r[0])))}｜{fm(bs(r[1], yo(r[1])))}；其中離高 ≤5% 占 {q.near.mean():.0%}、離高 ≤5% 缺席不足 10 檔月份 {(D[D.near].groupby("t").size().reindex(D.t.unique()).fillna(0) < 10).mean():.0%}')
print('三、近 4 季虧損的股票'); i_ = {a: i for i, a in A2.items()}; NIq = NI; D['nq'] = np.concatenate([NIq[max([x for x in range(len(qi)) if dls[x] <= dt[t]]), q.j.to_numpy()] for t, q in D.groupby('t', sort=False)]) if D.t.is_monotonic_increasing else np.nan; L = D.F3 == 0
for n, m in (('近 4 季獲利', D.F3 == 1), ('近 4 季虧損、最近一季已轉盈', L & (D.nq > 0)), ('近 4 季虧損、最近一季仍虧', L & (D.nq <= 0))):
    q = D[m]; g = [q.dropna(subset=[f'e{h}']).groupby('t')[f'e{h}'].agg(['mean', 'size']).query('size>=3')['mean'] for h in (50, 250)]; print(f'  {n}（{m.mean():.0%}）：50 日 {fm(bs(g[0], yo(g[0])))}、250 日 {fm(bs(g[1], yo(g[1])))}｜大跌 {tl_(D, m, 50):.1%}、{tl_(D, m, 250):.1%}；大漲（250 日 ≥ +50%）{(D.r250[m] >= .5).sum() / D.r250[m].notna().sum():.1%}')
print('四、五等分（低→高；50 日｜250 日，贏股池）')
for c, n in (('F4', '月線威廉'), ('F1', '單月年增'), ('F2', '毛利率增幅'), ('comb', '四項合成'), ('su', '驚喜')): r = np.ceil(p_(D, c) * 5); print(f'  {n}：' + '、'.join(P(D[r == k].groupby('t').e50.mean().mean()) for k in range(1, 6)) + ' ｜ ' + '、'.join(P(D[r == k].groupby('t').e250.mean().mean()) for k in range(1, 6)))
print('五、月線威廉：根數 × 門檻（是 − 否；50 日 點估計／90% 下緣／兩期最小，250 日 點估計／兩期最小）')
for N in (6, 10, 14, 20, 24):
    v = np.full(len(D), np.nan)
    for t, ix in D.groupby('t').indices.items(): f0 = int(first.get(cal[t] - (N - 1), 0)); jj = D.j.to_numpy()[ix]; hh, ll = np.nanmax(HI[f0:t + 1, jj], 0), np.nanmin(LO[f0:t + 1, jj], 0); v[ix] = -100 * (hh - CL[t, jj]) / np.where(hh > ll, hh - ll, np.nan)
    print(f'  {N} 個月：' + '；'.join((lambda u, w: f'>{th} {P(u[0])}/{P(u[1])}/{P(min(u[3:5]))}，{P(w[0])}/{P(min(w[3:5]))}')(dif(D, pd.Series(v > th, D.index), pd.Series(v <= th, D.index), 'e50'), dif(D, pd.Series(v > th, D.index), pd.Series(v <= th, D.index), 'e250')) for th in (-70, -50, -30, -20)))
z = D[D.F4 > -50].groupby('t'); print(f'六、威廉 > −50 每月 {z.size().mean():.0f} 檔，贏股池 50 日 {fm(bs((v := z.e50.mean()), yo(v)))}、250 日 {fm(bs((v := z.e250.mean().dropna()), yo(v)))}；年度前 10 四項合成 − SP 平均（50 日）：' + '、'.join(f'{y}:{P(g.mean())}' for y, g in (lambda v: v.groupby(yo(v)))((top["comb"][50] - D.groupby("t").e50.mean()).dropna())))
