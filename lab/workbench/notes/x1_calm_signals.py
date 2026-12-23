# 觀察 O-130（奇數）：X1 名單偏向「平穩」股票，單筆不更好但回撤小、整體是否更好（使用者假說）。沿用 x1_parity_gap 的簡化逐日模擬，權重可變。
from pathlib import Path
f_ = Path(__file__).resolve().parent / 'x1_parity_gap.py'; s9 = f_.read_text(encoding='utf-8'); exec(s9[:s9.index('SEG = {')].replace("'2024-12-31'", "'2024-11-24'"))
WR, DHa, R4 = np.asarray(B.get('WR50'), float), np.asarray(B.get('DHC250'), float), np.asarray(B.get('R4M'), float); G_ = {}
def gx(t, j):                                                        # 名單 j 從 t+1 開盤到下次換股隔日開盤的逐日淨值
    u = nx[t]; j = j[X.V[t + 1, j] & (X.OA[t + 1, j] > 0) & ~X.LU[t + 1, j]]; o = X.OA[t + 1, j]; e = np.where(X.OA[u + 1, j] > 0, X.OA[u + 1, j], X.Cf[u + 1, j]); return j, np.vstack([X.Cf[t + 1:u + 1, j] / o, e / o])
def run(pick, wt, cost=.00535):
    """pick(t)→股票；wt(t, j)→權重（合計 ≤1）。回傳逐日淨值報酬、平均曝險、平均檔數、每期單筆報酬。"""
    v, w0, out, ex, nn, rr = 1.0, {}, [], [], [], []
    for t in rd:
        j, G = gx(t, pick(t)); w = wt(t, j) if len(j) else np.zeros(0); d_ = dict(zip(j.tolist(), w)); ch = sum(abs(d_.get(k, 0) - w0.get(k, 0)) for k in d_.keys() | w0.keys()); v0 = v; v *= 1 - ch * cost; c = v * (1 - w.sum() + G @ w) if len(j) else np.full(len(G), v)
        out.append(np.r_[c[0] / v0, c[1:] / c[:-1]] - 1); ex.append(w.sum()); nn.append(len(j)); e = G[-1] * w; T_ = 1 - w.sum() + e.sum(); w0 = {int(k): z / T_ for k, z in zip(j, e)}; v = c[-1]; rr += list(zip([dt[t].year] * len(j), G[-1] - 1, atr[t, j]))
    return out, np.array(ex), np.array(nn), pd.DataFrame(rr, columns=['yr', 'r', 'a'])
E_ = yr <= 2015
def met(o, k): z = np.concatenate([x for x, q in zip(o, k) if q]); w = np.cumprod(1 + z); n = k.sum() / 12; y = w[-1] ** (1 / n) - 1; dd = (w / np.maximum.accumulate(np.r_[1, w])[1:] - 1).min(); return y, dd, y / -dd, z.std() * 252 ** .5
fm = lambda x: f'{x[0]:+.1%}／{x[1]:.1%}／{x[2]:.2f}（波動 {x[3]:.0%}）'
odd = lambda t: X.lists(t)[par[X.lists(t)]]; MN = 5; eq = lambda t, j: np.full(len(j), 1 / max(len(j), MN)); rng = np.random.default_rng(130)
def frac(lo, hi, base=odd, key=None): 
    def f(t):
        j = base(t); a = (atr[t, j] if key is None else key(t, j)); p = pd.Series(a).rank(pct=True, method='first').to_numpy() if len(j) else a; return j[(p > lo) & (p <= hi)] if len(j) >= 4 else j
    return f
def half(t): j = odd(t); return j if len(j) < 4 else np.sort(rng.permutation(j)[:len(j) // 2])
def inv(pw): 
    def f(t, j): a = np.clip(np.nan_to_num(atr[t, j], nan=.03), .008, None) ** -pw; w = a / a.sum() * min(1, len(j) / MN); return np.minimum(w, .25)
    return f
def tgt(x): return lambda t, j: np.minimum(1, x / np.clip(np.nan_to_num(atr[t, j], nan=.03), .008, None)) / max(len(j), MN)
poolnear = lambda t: (lambda j: j[par[j] & (DHa[t, j] >= -.05)])(X.pool(t)); cap = lambda th, base=odd: (lambda t: (lambda j: j[atr[t, j] < th])(base(t)))
V = {'X1 現行（奇數）': (odd, eq), '波動低的一半': (frac(0, .5), eq), '波動高的一半': (frac(.5, 1), eq), '剔波動最高 20%': (frac(0, .8), eq), '剔波動最高 30%': (frac(0, .7), eq), 'ATR <4% 才買（少的留現金）': (cap(.04), eq), 'ATR <3% 才買（少的留現金）': (cap(.03), eq), '權重 ∝ 1／ATR': (odd, inv(1)), '權重 ∝ 1／ATR²': (odd, inv(2)), 'ATR 高就縮小（目標 2.5%）': (odd, tgt(.025)), 'ATR 高就縮小（目標 2%）': (odd, tgt(.02)), '放寬名單（營收池＋離高 ≤5%）': (poolnear, eq), '放寬名單・波動低的一半': (frac(0, .5, poolnear), eq), '放寬名單・ATR <3%': (cap(.03, poolnear), eq)}
RES = {k: run(*v) for k, v in V.items()}; b0 = RES['X1 現行（奇數）']; WT = np.array([np.bincount(np.random.default_rng(4 + i).integers(0, 20, 20), minlength=20) for i in range(2000)]) / 20
RH = [run(half, eq) for _ in range(200)]; mh = np.array([[*met(o[0], E_)[:3], *met(o[0], ~E_)[:3]] for o in RH])
print('一、名單內依 ATR% 分五組（奇數，每期、到換股、扣 1.07%）'); Q = b0[3].copy(); Q['i'] = np.repeat(np.arange(len(rd)), b0[2]); Q['q'] = np.ceil(Q.groupby('i').a.rank(pct=True, method='first') * 5).clip(1, 5); Q['r'] -= .0107
for q, g in Q.groupby('q'): print(f'第 {int(q)} 組（ATR 中位 {g.a.median():.1%}）：平均 {g.r.mean():+.2%}（{g.r[g.yr <= 2015].mean():+.2%}／{g.r[g.yr > 2015].mean():+.2%}）中位 {g.r.median():+.2%}；≤−15% {(g.r <= -.15).mean():.1%}、≥+30% {(g.r >= .3).mean():.1%}；平均÷標準差 {g.r.mean() / g.r.std():.2f}')
print('\n二、組合（年化／最大回撤／Calmar；2005–15｜2016–24/11）')
for k, o in RES.items():
    a, b = met(o[0], E_), met(o[0], ~E_); dy = np.bincount(yr - 2005, [np.sum(np.log1p(x)) - np.sum(np.log1p(y)) for x, y in zip(o[0], b0[0])], 20); z = WT @ dy; s = o[1].mean() / b0[1].mean(); sc = [x * s for x in b0[0]]
    print(f'{k}：{fm(a)}｜{fm(b)}；曝險 {o[1][E_].mean():.0%}／{o[1][~E_].mean():.0%}、檔數 {o[2].mean():.1f}；每年 − 現行 {dy.mean() * 100:+.1f} 點 [{np.percentile(z, 2.5) * 100:+.1f}, {np.percentile(z, 97.5) * 100:+.1f}]；同曝險 X1 Calmar {met(sc, E_)[2]:.2f}｜{met(sc, ~E_)[2]:.2f}')
print('隨機留一半（200 次）：' + '｜'.join(f'年化 {np.median(mh[:, c]):+.1%}、回撤 {np.median(mh[:, c + 1]):.1%}、Calmar 中位 {np.median(mh[:, c + 2]):.2f}（5～95% {np.percentile(mh[:, c + 2], 5):.2f}～{np.percentile(mh[:, c + 2], 95):.2f}）' for c in (0, 3)))
lo = RES['波動低的一半'][0]; print('低波動一半在隨機一半中的百分位（Calmar）', f'{(mh[:, 2] < met(lo, E_)[2]).mean():.0%}｜{(mh[:, 5] < met(lo, ~E_)[2]).mean():.0%}', '回撤較淺', f'{(mh[:, 1] < met(lo, E_)[1]).mean():.0%}｜{(mh[:, 4] < met(lo, ~E_)[1]).mean():.0%}')
H = np.random.default_rng(127).random((500, N)) < .5; rs = []                # CLAUDE.md 規則：隨機切半範圍（全部股票，只輸出範圍）
for h in H: o = run(lambda t: X.lists(t)[h[X.lists(t)]], eq)[0]; rs.append([met(o, E_)[2], met(o, ~E_)[2]])
rs = np.array(rs); print('X1 隨機切兩半 Calmar 5～95%：' + '｜'.join(f'{np.percentile(rs[:, c], 5):.2f}～{np.percentile(rs[:, c], 95):.2f}' for c in (0, 1)))
print('\n三、逐年 %（現行／低波動一半／1÷ATR／ATR<3%）'); yy = lambda o: [round((np.prod([np.prod(1 + x) for x, q in zip(o, yr == y) if q]) - 1) * 100) for y in range(2005, 2025)]
for k in ('X1 現行（奇數）', '波動低的一半', '權重 ∝ 1／ATR', 'ATR <3% 才買（少的留現金）'): print(k, dict(zip(range(2005, 2025), yy(RES[k][0]))))
print('\n四、時間區塊抽樣（3 個月一塊）Calmar 高於現行的機率'); g9 = np.random.default_rng(3); bl = np.arange(len(rd)) // 3
def pc(o, k): c = np.unique(bl[k]); return np.mean([(lambda i: met([o[q] for q in i], np.ones(len(i), bool))[2] > met([b0[0][q] for q in i], np.ones(len(i), bool))[2])(np.concatenate([np.nonzero(bl == q)[0] for q in g9.choice(c, len(c))])) for _ in range(500)])
for k in ('波動低的一半', '剔波動最高 20%', '剔波動最高 30%', '權重 ∝ 1／ATR', '權重 ∝ 1／ATR²', 'ATR <3% 才買（少的留現金）', 'ATR 高就縮小（目標 2%）', '放寬名單・波動低的一半'): print(k, f'{pc(RES[k][0], E_):.0%}｜{pc(RES[k][0], ~E_):.0%}')
print('\n五、「ATR 高就縮小」高原（權重＝min(1, 目標／ATR%)／max(n,5)，餘額現金）與「縮小但不留現金」'); 
def tgn(x):
    def f(t, j): w = np.minimum(1, x / np.clip(np.nan_to_num(atr[t, j], nan=.03), .008, None)); return np.minimum(w / w.sum() * min(1, len(j) / MN), .25)
    return f
for x in (.015, .02, .025, .03, .035, .04):
    for nm, wf in (('留現金', tgt(x)), ('不留現金', tgn(x))): o = run(odd, wf); s = o[1].mean() / b0[1].mean(); sc = [z * s for z in b0[0]]; print(f'目標 {x:.1%}・{nm}：{fm(met(o[0], E_))}｜{fm(met(o[0], ~E_))}；同曝險 X1 {met(sc, E_)[2]:.2f}｜{met(sc, ~E_)[2]:.2f}；Calmar 勝現行機率 {pc(o[0], E_):.0%}｜{pc(o[0], ~E_):.0%}')
o = run(odd, tgt(.025))[0]
def eps(o): z = np.concatenate([x for x, q in zip(o, ~E_) if q]); w = np.r_[1, np.cumprod(1 + z)]; m_ = np.maximum.accumulate(w); g = np.cumsum(w == m_); return sorted(pd.Series(w / m_ - 1).groupby(g).min())[:5]
print('2016–24 前 5 大回撤：現行', [f'{v:.0%}' for v in eps(b0[0])], '縮小 2.5%', [f'{v:.0%}' for v in eps(o)], '同曝險現行', [f'{v:.0%}' for v in eps([z * (run(odd, tgt(.025))[1].mean() / b0[1].mean()) for z in b0[0]])])
