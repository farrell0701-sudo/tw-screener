# 觀察 O-116（奇數）：營收池「貼高但近 20 日沒創高」是不是只是低波動？同日、同池、波動最接近者配對。資料與定義沿用 near_high_vs_new_highs.py（O-115）。
from pathlib import Path
src = (Path(__file__).resolve().parent / 'near_high_vs_new_highs.py').read_text(encoding='utf-8'); exec(src[:src.index('out = {}')].replace('__file__', repr(str(Path(__file__).resolve().parent / 'near_high_vs_new_highs.py'))))
T = D[D.pool == '營收池'].reset_index(drop=True); A_ = D[D.pool == '全部股票'].reset_index(drop=True); b = np.asarray(d.taiex_tr, float); mk = b[np.minimum(T.t.to_numpy() + 51, len(b) - 1)] / b[T.t.to_numpy() + 1] - 1; T['mk'] = mk
near = T.dh >= -.05; T['g'] = np.where(near & (T.c == 0), '只貼高', np.where(near, '貼高有創高', np.where(T.dh >= -.15, '離高5–15', '離高>15'))); A = (T.g == '只貼高').to_numpy()
print('ATR% 分位（10/25/50/75/90）'); print((T.groupby('g').atr.quantile([.1, .25, .5, .75, .9]).unstack() * 100).round(2).to_string())
print('\n一、固定波動帶 × 型態（超額點／左尾%／筆數）'); T['v'] = pd.cut(T.atr * 100, [0, 1.5, 2, 2.5, 3.24, 99], labels=['≤1.5', '1.5–2', '2–2.5', '2.5–3.24', '>3.24']); print(T.groupby(['v', 'g']).apply(lambda s: f'{s.e.mean() * 100:+.1f}／{(s.r <= -.2).mean() * 100:.0f}%／{len(s)}').unstack().to_string())
def match(P, a, pool, tol=.15, k=3):
    """同日 pool 內 ATR 最接近的 k 檔（相對差 ≤ tol）平均；回傳配對表"""
    o = []; G = {t: g for t, g in pool.groupby('t')}
    for t, s in P[a].groupby('t'):
        g = G.get(t)
        if g is None: continue
        ga = g.atr.to_numpy(); ge, gr = g.e.to_numpy(), g.r.to_numpy(); gj = g.j.to_numpy()
        for x in s.itertuples():
            w = np.abs(ga / x.atr - 1); w[gj == x.j] = 9; q = np.argsort(w)[:k]; q = q[w[q] <= tol]
            if len(q): o.append((t, x.yr, x.e, ge[q].mean(), x.r <= -.2, (gr[q] <= -.2).mean(), x.r >= .3, (gr[q] >= .3).mean(), x.r, np.median(gr[q]), x.atr, ga[q].mean(), x.mk))
    return pd.DataFrame(o, columns=['t', 'yr', 'e', 'ce', 'l', 'cl', 'h', 'ch', 'r', 'cr', 'atr', 'catr', 'mk']).astype({'l': float, 'h': float})
def rep(nm, m, n0):
    m = m.copy(); al = np.ones(len(m), bool); m['d'], m['dl'], m['dh'] = m.e - m.ce, m.l - m.cl, m.h - m.ch
    print(f'{nm}：配到 {len(m)}／{n0}；ATR {m.atr.median() * 100:.2f}% vs {m.catr.median() * 100:.2f}%；超額 {m.e.mean() * 100:+.2f} vs {m.ce.mean() * 100:+.2f}，差', st(m, 'd', al), era(m, 'd', al), f'；左尾 {m.l.mean() * 100:.1f}% vs {m.cl.mean() * 100:.1f}%，差', st(m, 'dl', al), f'；右尾 {m.h.mean() * 100:.1f}% vs {m.ch.mean() * 100:.1f}%', f'；大盤跌時差 {m.d[m.mk < 0].mean() * 100:+.2f}、漲時 {m.d[m.mk >= 0].mean() * 100:+.2f}')
print('\n二、同日配對（波動差 ≤15%，最多 3 檔平均）'); n0 = int(A.sum()); A_['mk'] = 0.
for nm, pool in (('vs 營收池其餘全部', T[~A]), ('vs 營收池・貼高有創高', T[T.g == '貼高有創高']), ('vs 營收池・離高 5–15%', T[T.g == '離高5–15']), ('vs 營收池・離高 >15%', T[T.g == '離高>15'])): rep(nm, match(T, A, pool), n0)
rv = set(zip(T.t, T.j)); inn = np.array([(t, j) in rv for t, j in zip(A_.t, A_.j)]); rep('vs 非營收股・同樣只貼高（看營收的貢獻）', match(T, A, A_[~inn & (A_.dh >= -.05) & (A_.c == 0)]), n0); rep('vs 非營收股全部', match(T, A, A_[~inn]), n0)
print('\n三、同日去均值迴歸（點）：型態虛擬變數（基準＝離高 >15%）＋ln ATR'); y = T.x.to_numpy(float); dm = lambda v: (v - pd.Series(v).groupby(T.t).transform('mean')).to_numpy(); X0 = {g: dm((T.g == g).astype(float)) for g in ('只貼高', '貼高有創高', '離高5–15')}; yy = T.yr.to_numpy() - 2005
for nm, V in (('不控制', X0), ('控制 ln ATR、(ln ATR)²', X0 | {'lnATR': dm(np.log(T.atr)), 'lnATR2': dm((np.log(T.atr) + 3.5) ** 2)})):
    for lab, yv in (('報酬', y), ('左尾', dm((T.r <= -.2).astype(float)))):
        X = np.column_stack(list(V.values())); XX = np.array([X[yy == i].T @ X[yy == i] for i in range(20)]); XY = np.array([X[yy == i].T @ yv[yy == i] for i in range(20)]); b0 = np.linalg.solve(XX.sum(0), XY.sum(0)); bs = np.array([np.linalg.solve(np.tensordot(w, XX, 1), w @ XY) for w in WT]); q = np.percentile(bs, [2.5, 97.5], axis=0); print(f'{nm}・{lab}', {k: f'{b0[i] * 100:+.2f} [{q[0, i] * 100:+.2f}, {q[1, i] * 100:+.2f}]' for i, k in enumerate(V)}, '｜只貼高 − 有創高', f'{(b0[0] - b0[1]) * 100:+.2f}', [round(float(z) * 100, 2) for z in np.percentile(bs[:, 0] - bs[:, 1], [2.5, 97.5])])
print('\n四、當成低風險部位：每月一批（50 日、等權、扣成本）'); lv = (T.groupby('t').atr.rank(pct=True) <= .2).to_numpy(); M = {}
for nm, m in (('只貼高', A), ('只貼高且 ATR ≥1%', A & (T.atr >= .01).to_numpy()), ('營收池低波動 1/5', lv), ('低波動 1/5、非只貼高', lv & ~A), ('貼高有創高', (T.g == '貼高有創高').to_numpy()), ('全營收池', np.ones(len(T), bool))):
    g = T[m].groupby('t'); s = g.r.mean(); bm = g.mk.first(); w = bm <= T.groupby('t').mk.first().quantile(.2); beta = np.polyfit(bm, s, 1)[0]; M[nm] = s; print(f'{nm}：月數 {len(s)}（空月 {T.t.nunique() - len(s)}）、每月 {m.sum() / len(s):.1f} 檔、平均 {s.mean():+.2%}、標準差 {s.std():.1%}、比值 {s.mean() / s.std():.2f}、beta {beta:.2f}、大盤最差 1/5 月 {s[w].mean():+.1%}（大盤 {bm[w].mean():+.1%}）、最差一批 {s.min():.1%}、個股左尾 {(T.r[m] <= -.2).mean():.1%}、超額', st(T, 'e', m), era(T, 'e', m))
print('同月比較 只貼高 − 低波動 1/5（非只貼高）', f"{(M['只貼高'] - M['低波動 1/5、非只貼高']).dropna().mean():+.2%}", '；低波動 1/5 中只貼高占', f'{A[lv].mean():.0%}', '；只貼高中屬低波動 1/5', f'{lv[A].mean():.0%}')
