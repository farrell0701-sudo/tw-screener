# O-180 第二輪（看過第一輪後的查證，非事前標準）：等比例版（奇數取前 5、每檔 20%，相當於全部代碼取前 10）使用者順序 1.78 vs 整份 1.52——是順序有用，還是順序抄自同一批資料？
#   ①留一年：每年用其他年排的順序取前 5 ②隨機順序 150 種（<5% 都不買）使用者順序在哪個百分位 ③順序由 2016–24 排、用在 2007–15，反之亦然 ④拿掉最好幾檔股票 ⑤改善集中在哪幾年
from pathlib import Path
SRC_ = (Path(__file__).resolve().parent / 'sp_spread_bins_rank.py').read_text(encoding='utf-8'); exec(SRC_[:SRC_.index("print('各段（≥6 檔的月份）")]); exec(SRC_[SRC_.index("RD = [A2[i] for i in allm if"):SRC_.index("R = {}\nfor nm_, ru, m in")]); q0 = Q[Q.e.notna()]; mu = lambda q: q.groupby('b').e.mean().reindex(range(7)).fillna(-9).to_numpy(); od_ = lambda q: [b for b in np.argsort(-mu(q)) if b > 0] + [0]
print('整份與使用者（前 5）'); W = rep('整份（最多 1/5）', rank_rule(None, None, False, False, 5), 1); D0 = rep('剔 <5%、不限檔（最多 1/5）', rank_rule(None, None, True, False, 5), 1); U5 = rep('使用者順序前 5', rank_rule(USER, 5, True, True), 100); rep('價差越大越前 5', rank_rule([6, 5, 4, 3, 2, 1, 0], 5, True, False), 100)
def by_year(odmap, half5=True): rs = {y: rank_rule(o, 5, True, half5) for y, o in odmap.items()}; return lambda q, dr: rs[int(q.y.iloc[0])](q, dr)
ys = sorted(q0.y.unique()); om = {y: od_(q0[q0.y != y]) for y in ys}; print('① 留一年排的順序，前三名：', pd.Series(['>'.join(NM[b] for b in o[:3]) for o in om.values()]).value_counts().to_dict()); rep('① 留一年順序前 5', by_year(om, False), 100)
oe, ol = od_(q0[~q0.late]), od_(q0[q0.late]); print('③ 2007–15 排出：' + ' > '.join(NM[b] for b in oe[:6]) + '；2016–24 排出：' + ' > '.join(NM[b] for b in ol[:6])); rep('③ 兩期交換順序前 5', by_year({y: (ol if y <= 2015 else oe) for y in ys}, False), 100)
C5 = []
for i in range(150): od = list(rg.permutation(range(1, 7))) + [0]; Z = [run(rank_rule(od, 5, True, False), np.random.default_rng(s_)) for s_ in range(10)]; y = Z[0][1]; C5.append([np.median([met(r[g_])[2] for r, _ in Z]) for g_ in (y > 0, y <= 2015, y > 2015)])
C5 = np.array(C5); Zu = [run(rank_rule(USER, 5, True, True), np.random.default_rng(s_)) for s_ in range(100)]; y = Zu[0][1]; print('② 隨機順序前 5 的 Calmar 全期／兩期：中位 ' + '／'.join(f'{v:.2f}' for v in np.median(C5, 0)) + '、5～95% ' + '；'.join(f'{a:.2f}～{b:.2f}' for a, b in zip(*np.percentile(C5, [5, 95], 0))) + '；使用者百分位 ' + '／'.join(f'{(C5[:, i] < v).mean():.0%}' for i, v in enumerate((U5['全'][2], U5['前'][2], U5['後'][2]))))
w0, yw = run(rank_rule(None, None, False, False, 5), np.random.default_rng(0)); d_ = {a: np.median([np.prod(1 + r[y == a]) for r, _ in Zu]) - np.prod(1 + w0[yw == a]) for a in sorted(set(yw))}; print('⑤ 各年（使用者前 5 − 整份，點）：' + '、'.join(f'{a}:{v * 100:+.0f}' for a, v in d_.items()) + f' → 較好 {sum(v > 0 for v in d_.values())}／{len(d_)} 年')
c = (q0.e * 1).groupby(q0.j).sum().nlargest(10).index
for k_ in (3, 10):
    Lm0 = dict(Lm); Lm.update({t: q[~q.j.isin(c[:k_])] for t, q in Lm0.items()}); print(f'④ 拿掉貢獻最大 {k_} 檔'); rep('整份（最多 1/5）', rank_rule(None, None, False, False, 5), 1); rep('使用者順序前 5', rank_rule(USER, 5, True, True), 60); Lm.update(Lm0)
