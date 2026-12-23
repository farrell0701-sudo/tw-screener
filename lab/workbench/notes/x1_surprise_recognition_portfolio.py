# 觀察 O-136 續（奇數）：X1 名單依「年增驚喜 × 公布期漲幅」取捨／加權的組合粗算。沿用 x1_calm_signals.py 的簡化逐日模擬。
from pathlib import Path
f0 = Path(__file__).resolve().parent / 'x1_calm_signals.py'; s0_ = f0.read_text(encoding='utf-8'); exec(s0_[:s0_.index("poolnear = lambda")].replace('Path(__file__)', 'Path(' + repr(str(f0)) + ')').replace("print(", "(lambda *a: None)("))
SUR = np.asarray(wb.f('rev_surprise').a); 
def d1(t): return int(dt.searchsorted(pd.Timestamp(dt[t].year, dt[t].month, 1), side='right')) - 1
rk = lambda v: pd.Series(v).rank(pct=True, method='average').fillna(.5).to_numpy(); FT = {}
for t in rd: j = odd(t); q = d1(t); FT[t] = (j, rk(SUR[t, j]), rk(X.Cf[t, j] / np.where(X.Cf[q, j] > 0, X.Cf[q, j], np.nan) - 1))
def pick(f): return lambda t: (lambda j, a, b: j[f(a, b)] if len(j) >= 4 else j)(*FT[t])
def sc(t, j): J, a, b = FT[t]; p = {int(k): x + y for k, x, y in zip(J, a, b)}; return np.array([p[int(k)] for k in j])
def tilt(pw): return lambda t, j: np.minimum((lambda s: s / s.sum() * min(1, len(j) / MN))(np.maximum(sc(t, j), .1) ** pw), .25)
def topn(f): return lambda t: (lambda j, a, b: j[np.argsort(-(a + b), kind='stable')[:max(int(np.ceil(len(j) * f)), min(len(j), 4))]])(*FT[t])
V = {'X1 現行（奇數）': (odd, eq), '驚喜高且漲多（兩者都在前半）': (pick(lambda a, b: (a > .5) & (b > .5)), eq), '剔除驚喜低且漲少': (pick(lambda a, b: ~((a <= .5) & (b <= .5))), eq), '合計分數前 1/2': (topn(.5), eq), '合計分數前 2/3': (topn(2 / 3), eq), '全買・權重 ∝ 分數': (odd, tilt(1)), '全買・權重 ∝ 分數²': (odd, tilt(2)), '只看漲多前半': (pick(lambda a, b: b > .5), eq), '只看驚喜前半': (pick(lambda a, b: a > .5), eq)}
RES = {k: run(*v) for k, v in V.items()}; b0 = RES['X1 現行（奇數）']; WT = np.array([np.bincount(np.random.default_rng(4 + i).integers(0, 20, 20), minlength=20) for i in range(2000)]) / 20; al = np.ones(len(rd), bool)
g9 = np.random.default_rng(3); bl = np.arange(len(rd)) // 3
def pc(o, k): c = np.unique(bl[k]); return np.mean([(lambda i: met([o[q] for q in i], np.ones(len(i), bool))[2] > met([b0[0][q] for q in i], np.ones(len(i), bool))[2])(np.concatenate([np.nonzero(bl == q)[0] for q in g9.choice(c, len(c))])) for _ in range(400)])
for k, o in RES.items(): dy = np.bincount(yr - 2005, [np.sum(np.log1p(x)) - np.sum(np.log1p(y)) for x, y in zip(o[0], b0[0])], 20); z = WT @ dy; print(f'{k}：{fm(met(o[0], E_))}｜{fm(met(o[0], ~E_))}；檔數 {o[2].mean():.1f}、曝險 {o[1].mean():.0%}；每年−現行 {dy.mean() * 100:+.1f} [{np.percentile(z, 2.5) * 100:+.1f}, {np.percentile(z, 97.5) * 100:+.1f}]，勝 {(dy > 0).sum()}／20 年；Calmar 勝率 {pc(o[0], E_):.0%}｜{pc(o[0], ~E_):.0%}')
rng = np.random.default_rng(130); RH = [run(half, eq)[0] for _ in range(200)]; mh = np.array([[*met(o, E_)[:3], *met(o, ~E_)[:3]] for o in RH]); print('對照 隨機留一半：' + '｜'.join(f'年化 {np.median(mh[:, c]):+.1%}（5～95% {np.percentile(mh[:, c], 5):+.1%}～{np.percentile(mh[:, c], 95):+.1%}）、回撤 {np.median(mh[:, c + 1]):.1%}、Calmar {np.median(mh[:, c + 2]):.2f}（{np.percentile(mh[:, c + 2], 5):.2f}～{np.percentile(mh[:, c + 2], 95):.2f}）' for c in (0, 3)))
yy = lambda o: [round((np.prod([np.prod(1 + x) for x, q in zip(o, yr == y) if q]) - 1) * 100) for y in range(2005, 2025)]
for k in ('X1 現行（奇數）', '合計分數前 1/2', '全買・權重 ∝ 分數²'): print(k, dict(zip(range(2005, 2025), yy(RES[k][0]))))
