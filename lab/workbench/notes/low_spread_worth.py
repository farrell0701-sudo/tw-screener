# 觀察 O-178（奇數）：「價差 <5% 的近高股較弱」夠不夠格對 X1、SP 展開觀察（使用者提問）
# 事前寫定（SP 近高、X1 主候選各自判）：
#   ①不是運氣：同月內打亂報酬 5,000 次，每次都從同樣一組切法（價差 6 個切點、ATR 4 個切點、O-177 三型，共 13 種二分）挑最極端的 |t|；實際價差 <5% 的 |t| 超過 95% 才算
#   ②不是剛好切在 5%：切點 2～10%（每 1%）同月加權差全部同號，且 3～8% 都至少有 5% 切點的一半大
#   ③有用：剔除後（留下的依 1/max(n,5) 分配，不足留現金；抱到下次換股、每檔扣 1.07%）每年多賺 ≥1 點，且兩期都不變差
#   三項皆過＝值得展開觀察；①②過、③不過＝記著、不展開；①不過＝當雜訊
#   另報：和「近一年漲幅」（M-459 已在 X1 名單內測過、結案）是不是同一件事；各年；左右尾
#   資料：奇數、2007-01～2024-09、排除 2013～2014；保留集、偶數未看
from pathlib import Path
src = (Path(__file__).resolve().parent / 'sp_near_types.py').read_text(encoding='utf-8'); exec(src[:src.index("days_ = sorted(set(t_))")])
Q = Q[Q.g != '股池近高'].reset_index(drop=True); Cf_ = Cc.ffill(); LO250 = Cf_.rolling(250, min_periods=200).min().to_numpy(); Cn = Cf_.to_numpy(); t_, j_ = Q.t.to_numpy(), Q.j.to_numpy(); Q['run'] = Cn[t_, j_] / LO250[t_, j_] - 1; Q['r250'] = Cn[t_, j_] / Cn[np.maximum(t_ - 250, 0), j_] - 1
allA = {'SP 近高（L-311）': [A2[i] for i in allm], 'X1 主候選': list(xd.rd)}; raw = np.full(len(Q), np.nan)
for (g, t), ix in Q.groupby(['g', 't']).groups.items():
    n_ = next((v for v in allA[g] if v > t), None)
    if n_ and n_ + 1 < LAST: raw[np.asarray(ix)] = op(n_ + 1, Q.j.to_numpy()[ix]) / op(t + 1, Q.j.to_numpy()[ix]) - 1
Q['raw'] = raw; P = lambda v, k=1: f'{v * 100:+.{k}f}'; rg = np.random.default_rng(178)
def prep(d, m, c='e'): d = pd.DataFrame(dict(t=d.t, y=d.y, m=np.asarray(m, float), v=d[c])).dropna(); g = d.groupby('t'); d['a'] = d.m - g.m.transform('mean'); d['b'] = d.v - g.v.transform('mean'); return d
def fe(d, m, c='e'):
    d = prep(d, m, c); z = pd.DataFrame(dict(y=d.y, n=d.a * d.b, s=d.a ** 2)).groupby('y').sum(); f = lambda z: z.n.sum() / z.s.sum() if z.s.sum() else np.nan; M = z.to_numpy(); w = np.array([M[i].sum(0) for i in rg.integers(0, len(M), (4000, len(M)))]); w = w[:, 0] / w[:, 1]; return f(z), *np.nanpercentile(w, [5, 95]), f(z[z.index <= 2015]), f(z[z.index > 2015])
fm = lambda b: f'{P(b[0])}（{P(b[1])}～{P(b[2])}；{P(b[3])}／{P(b[4])}）'; ok = {}
for g in ('SP 近高（L-311）', 'X1 主候選'):
    q = Q[(Q.g == g) & Q.e.notna()].reset_index(drop=True); lo = q.sp < 5; print(f'\n═══ {g}：價差 <5% {lo.sum()} 筆／{len(q)}（{lo.mean():.0%}；2007–15 {lo[~q.late].sum()}、2016–24 {lo[q.late].sum()}），有這種股票的月份 {q.t[lo].nunique()}／{q.t.nunique()}')
    cuts = [('sp', c) for c in (0, 5, 10, 20, 30, 50)] + [('at', c) for c in ABd]; MM = [np.asarray(q[a] < c, float) for a, c in cuts] + [np.asarray(q.ty == n, float) for n in nm]; Z = []
    for m in MM: z = m - pd.Series(m).groupby(q.t).transform('mean').to_numpy(); s_ = (z ** 2).sum(); Z.append(z / np.sqrt(s_) if s_ > 5 else z * 0)
    Z = np.array(Z); y0 = (q.e - q.e.groupby(q.t).transform('mean')).to_numpy(); sd = y0.std(); T0 = Z @ y0 / sd; gi = [np.asarray(v) for v in q.groupby('t').indices.values()]; mx = np.empty(5000)
    for b in range(5000):
        y_ = np.empty(len(y0))
        for ix in gi: y_[ix] = y0[ix[rg.permutation(len(ix))]] if len(ix) > 1 else 0
        mx[b] = np.abs(Z @ y_ / sd).max()
    p = (mx >= abs(T0[1])).mean(); c1 = p < .05; print(f'  ①價差 <5% 的 t {T0[1]:+.1f}；隨機挑最極端者超過它的機率 {p:.1%}（單看它自己不修正 {2 * (1 - __import__("statistics").NormalDist().cdf(abs(T0[1]))):.2%}）{"✓" if c1 else "✗"}；13 種切法中最極端：{(["價差<" + str(c) if a == "sp" else "ATR<" + str(c) for a, c in cuts] + nm)[int(np.abs(T0).argmax())]} {T0[np.abs(T0).argmax()]:+.1f}')
    dv = {c: fe(q, q.sp < c) for c in range(2, 11)}; c2 = len({np.sign(v[0]) for v in dv.values()}) == 1 and all(abs(dv[c][0]) >= abs(dv[5][0]) / 2 for c in range(3, 9)); print('  ②切點 2～10%（低於 − 高於，50 日）：' + '、'.join(f'{c}% {P(v[0])}' for c, v in dv.items()) + f' {"✓" if c2 else "✗"}；5% 切點 {fm(dv[5])}')
    bn = pd.cut(q.sp, [-99, 2.5, 5, 7.5, 10, 15, 20, 30, 50, 999], labels=['<2.5', '2.5～5', '5～7.5', '7.5～10', '10～15', '15～20', '20～30', '30～50', '50+']); print('    各段 50 日（筆數｜左尾｜右尾）：' + '、'.join(f'{k} {P(v.e.mean())}（{len(v)}｜{(v.r <= -.2).mean():.0%}｜{(v.r >= .3).mean():.0%}）' for k, v in q.groupby(bn, observed=True)))
    w = Q[(Q.g == g) & Q.raw.notna()]; R = {}
    for k, u in (('原版', w), ('剔除 <5%', w[w.sp >= 5]), ('剔除 <3%', w[w.sp >= 3]), ('剔除 <8%', w[w.sp >= 8])): v = u.groupby('t').raw.agg(['sum', 'size']); R[k] = ((v['sum'] - .0107 * v['size']) / np.maximum(v['size'], 5)).reindex(sorted(w.t.unique())).fillna(0)
    yr = dt[R['原版'].index].year; f = lambda v: (np.prod(1 + v) ** (12 / len(v)) - 1, ((1 + v).cumprod() / (1 + v).cumprod().cummax().clip(lower=1) - 1).min()); base = {s_: f(R['原版'][m]) for s_, m in (('全', yr > 0), ('前', yr <= 2015), ('後', yr > 2015))}
    for k, v in R.items(): a = {s_: f(v[m]) for s_, m in (('全', yr > 0), ('前', yr <= 2015), ('後', yr > 2015))}; print(f'  ③{k}：年化 {a["全"][0]:.1%}（{a["前"][0]:.1%}／{a["後"][0]:.1%}）、月頻最大回撤 {a["全"][1]:.1%}（{a["前"][1]:.1%}／{a["後"][1]:.1%}）；比原版 {P(a["全"][0] - base["全"][0])}（{P(a["前"][0] - base["前"][0])}／{P(a["後"][0] - base["後"][0])}）點／年')
    dl = {s_: f(R['剔除 <5%'][m])[0] - base[s_][0] for s_, m in (('全', yr > 0), ('前', yr <= 2015), ('後', yr > 2015))}; c3 = dl['全'] >= .01 and min(dl['前'], dl['後']) >= 0; print(f'    ③ {"✓" if c3 else "✗"}'); ok[g] = (c1, c2, c3)
    q['L250'] = np.log1p(q.run); q['pr'] = q.groupby('t').run.rank(pct=True); print(f'  同一件事？價差與近一年低點起漲幅的名單內等級相關 {q.groupby("t").sp.rank(pct=True).corr(q.pr):.2f}；價差 <5% 者該漲幅中位 {q.run[lo].median():.0%}（其他 {q.run[~lo].median():.0%}）、近 250 日漲幅 {q.r250[lo].median():.0%}（{q.r250[~lo].median():.0%}）')
    lr = q.pr <= 1 / 3; X_ = np.column_stack([prep(q, lo).a, prep(q, lr).a]); y_ = prep(q, lo).b.to_numpy(); print(f'    漲幅最小 1/3 − 其他 {fm(fe(q, lr))}；兩個一起放：價差 <5% {P(np.linalg.lstsq(X_, y_, rcond=None)[0][0])}、漲幅最小 1/3 {P(np.linalg.lstsq(X_, y_, rcond=None)[0][1])}'); m2 = ~lo; print(f'    只看價差 ≥5%：漲幅最小 1/3 − 其他 {fm(fe(q[m2], q[m2].groupby("t").run.rank(pct=True) <= 1 / 3))}')
    z = prep(q, lo); z['n'] = z.a * z.b; z['s'] = z.a ** 2; yv = z.groupby('y')[['n', 's']].sum(); yv = (yv.n / yv.s)[q[lo].groupby('y').size().reindex(yv.index).fillna(0) >= 5]; print('  各年（<5% ≥5 筆）：' + '、'.join(f'{y}:{P(v, 0)}' for y, v in yv.items()) + f' → 較弱 {(yv < 0).sum()}／{len(yv)} 年'); print(f'  <5% 絕對報酬（50 日扣 0.77%）{P(q.r[lo].mean())}、中位 {P(q.r[lo].median())}、勝率 {(q.r[lo] > 0).mean():.0%}；其他 {P(q.r[~lo].mean())}、{P(q.r[~lo].median())}、{(q.r[~lo] > 0).mean():.0%}')
print('\n判定', {k: ''.join('✓' if z else '✗' for z in v) for k, v in ok.items()})
