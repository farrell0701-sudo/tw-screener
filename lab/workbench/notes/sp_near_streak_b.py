# 觀察 O-169 補充（看過第一輪後設計，只描述）：①連續 ≥2 次較弱，是不是波動小造成 ②便宜 × 波動 四種類型的續榜率與表現 ③報酬 ÷ 波動
import pandas as pd, numpy as np
Q = pd.read_pickle('/tmp/o169.pkl'); rng = np.random.default_rng(1690); P = lambda v: f'{v * 100:+.1f}'; yr_ = Q.groupby('i').y.first()
def bs(v): z = pd.DataFrame(dict(v=v, y=yr_[v.index])).dropna(); Z = z.groupby('y').v.agg(['sum', 'size']).to_numpy(); w = np.array([Z[ix].sum(0) for ix in rng.integers(0, len(Z), (4000, len(Z)))]); w = w[:, 0] / w[:, 1]; return z.v.mean(), *np.percentile(w, [5, 95]), z.v[z.y <= 2015].mean(), z.v[z.y > 2015].mean()
fm = lambda b: f'{P(b[0])}（{P(b[1])}～{P(b[2])}；{P(b[3])}／{P(b[4])}）'; Q = Q[Q.groupby('i').j.transform('size') >= 6].copy(); rk = lambda c: Q.groupby('i')[c].rank(pct=True)
A, V, G, G60 = rk('波動 ATR%'), rk('便宜程度'), rk('過去一年漲幅'), rk('60 日漲幅'); t = Q[Q.ok & (Q['first'] | (Q.k > 1))].copy(); print('① 連續次數 × 波動（控制）')
for h in ('em', 'e50', 'e250'):
    q = t.dropna(subset=[h]); X = pd.DataFrame({'k2': (q.k >= 2) * 1., 'atr': A[q.index], 'val': V[q.index], 'g': G60[q.index]}); dm = lambda s: s - s.groupby(q.i).transform('mean'); y_ = dm(q[h]).to_numpy()
    def fit(c, ix): return np.linalg.lstsq(X[c].apply(dm).to_numpy()[ix], y_[ix], rcond=None)[0][0]
    pos = {y: np.nonzero((q.y == y).to_numpy())[0] for y in q.y.unique()}; ys = np.array(list(pos))
    for n, c in (('不控制', ['k2']), ('控制波動、便宜、60 日漲幅', ['k2', 'atr', 'val', 'g'])): w = [fit(c, np.concatenate([pos[y] for y in rng.choice(ys, len(ys))])) for _ in range(600)]; print(f'  {h} 第 2 次以上 − 第 1 次｜{n}：{P(fit(c, np.arange(len(q))))}（{P(np.percentile(w, 5))}～{P(np.percentile(w, 95))}；{P(fit(c, np.nonzero((q.y <= 2015).to_numpy())[0]))}／{P(fit(c, np.nonzero((q.y > 2015).to_numpy())[0]))}）')
print('② 類型（名單內中位切；贏 U，點）'); T4 = {'穩定便宜（低波動＋較便宜）': (A <= .5) & (V > .5), '穩定較貴（低波動＋較不便宜）': (A <= .5) & (V <= .5), '活潑便宜（高波動＋較便宜）': (A > .5) & (V > .5), '活潑較貴（高波動＋較不便宜）': (A > .5) & (V <= .5)}; tr = Q.ok
def line(n, m): q = Q[m & tr]; f = lambda h: fm(bs(q.groupby('i')[h].mean())); mo = q.groupby('i').e50.mean(); print(f'  {n}（{len(q)} 筆）：下月仍在 {Q.stay[m].mean():.0%}｜到下次換股 {f("em")}、50 日 {f("e50")}、250 日 {f("e250")}｜50 日大跌 {(q.r50 <= -.2).sum() / q.r50.notna().sum():.1%}、一年大漲 ≥50% {(q.r250 >= .5).sum() / q.r250.notna().sum():.0%}、個股 50 日標準差 {q.r50.std() * 100:.0f}、平均÷標準差 {q.r50.mean() / q.r50.std():.2f}｜中位 50 日 {P(q.e50.median())}｜過去一年漲幅中位 {q["過去一年漲幅"].median():.0%}、ATR% {q["波動 ATR%"].median():.1%}、單月年增 {q["單月年增"].median():.0%}')
for n, m in T4.items(): line(n, m)
print('③ 過去一年漲幅 × 波動'); [line(n, m) for n, m in {'一年漲少＋低波動': (G <= .5) & (A <= .5), '一年漲多＋低波動': (G > .5) & (A <= .5), '一年漲少＋高波動': (G <= .5) & (A > .5), '一年漲多＋高波動': (G > .5) & (A > .5)}.items()]
