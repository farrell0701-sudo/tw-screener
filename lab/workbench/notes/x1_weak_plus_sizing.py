# 觀察 O-137（奇數）：X1「剔除驚喜低且公布期漲少」（R，O-136／M-494）＋「波動大就買少」（S，O-130）合起來是否互補。沿用 x1_calm_signals.py 的簡化逐日模擬。
# 事前標準（看結果前寫定）：兩段皆 ①年化 ≥ 現行 −1 點 ②最大回撤淺於現行 ③Calmar ≥ 單獨 R 與單獨 S。
from pathlib import Path
f0 = Path(__file__).resolve().parent / 'x1_calm_signals.py'; s0_ = f0.read_text(encoding='utf-8'); exec(s0_[:s0_.index("poolnear = lambda")].replace('Path(__file__)', 'Path(' + repr(str(f0)) + ')').replace("print(", "(lambda *a: None)("))
SUR = np.asarray(wb.f('rev_surprise').a); rk = lambda v: pd.Series(v).rank(pct=True, method='average').fillna(.5).to_numpy(); FT = {}
for t in rd: j = odd(t); q = int(dt.searchsorted(pd.Timestamp(dt[t].year, dt[t].month, 1), side='right')) - 1; FT[t] = (j, rk(SUR[t, j]), rk(X.Cf[t, j] / np.where(X.Cf[q, j] > 0, X.Cf[q, j], np.nan) - 1))
def rem(c): return lambda t: (lambda j, a, b: j[~((a <= c) & (b <= c))] if len(j) >= 4 else j)(*FT[t])
sz = lambda x, t, j: np.minimum(1, x / np.clip(np.nan_to_num(atr[t, j], nan=.03), .008, None))
def cashv(x): return lambda t, j: sz(x, t, j) / max(len(j), MN)                       # 縮小的部分留現金
def full_(x): return lambda t, j: np.minimum((lambda w: w / w.sum() * min(1, len(j) / MN))(sz(x, t, j)), .25)      # 分給其他檔（單檔上限 25%）
V = {'現行': (odd, eq), 'R 剔弱': (rem(.5), eq), 'S 縮小・留現金 2.5%': (odd, cashv(.025)), 'S 縮小・分給其他檔 2.5%': (odd, full_(.025)), 'R＋S 留現金 2.5%': (rem(.5), cashv(.025)), 'R＋S 分給其他檔 2.5%': (rem(.5), full_(.025))}
RES = {k: run(*v) for k, v in V.items()}; b0 = RES['現行']; WT = np.array([np.bincount(np.random.default_rng(4 + i).integers(0, 20, 20), minlength=20) for i in range(3000)]) / 20
ann = lambda o, k: (lambda z: z.mean() / z.std() * 252 ** .5)(np.concatenate([x for x, q in zip(o, k) if q])); mon = lambda o: np.array([np.prod(1 + x) - 1 for x in o])
bl = np.arange(len(rd)) // 3; g9 = np.random.default_rng(3); PK = {n: [np.concatenate([np.nonzero(bl == q)[0] for q in g9.choice(np.unique(bl[k]), len(np.unique(bl[k])))]) for _ in range(800)] for n, k in (('a', E_), ('b', ~E_))}; one = lambda o, i: met([o[q] for q in i], np.ones(len(i), bool))[2]; CB = {}
def cb(k): 
    if k not in CB: CB[k] = {n: np.array([one(RES[k][0], i) for i in PK[n]]) for n in PK}
    return CB[k]
pw = lambda a, b: '｜'.join(f'{(cb(a)[n] > cb(b)[n]).mean():.0%}' for n in 'ab')
print('一、（年化／最大回撤／Calmar 2005–15｜2016–24/11）')
def show(k):
    o = RES[k]; m = mon(o[0]); dy = np.bincount(yr - 2005, [np.sum(np.log1p(x)) - np.sum(np.log1p(y)) for x, y in zip(o[0], b0[0])], 20); z = WT @ dy; s = o[1].mean() / b0[1].mean(); sc = [x * s for x in b0[0]]
    print(f'{k}：{fm(met(o[0], E_))}｜{fm(met(o[0], ~E_))}；夏普 {ann(o[0], E_):.2f}｜{ann(o[0], ~E_):.2f}；曝險 {o[1].mean():.0%}、{o[2].mean():.1f} 檔；最差 5% 月平均 {np.sort(m)[:len(m) // 20].mean():.1%}；每年−現行 {dy.mean() * 100:+.1f} [{np.percentile(z, 2.5) * 100:+.1f}, {np.percentile(z, 97.5) * 100:+.1f}]；同曝險現行 Calmar {met(sc, E_)[2]:.2f}｜{met(sc, ~E_)[2]:.2f}')
for k in V: show(k)
c = lambda k: (met(RES[k][0], E_), met(RES[k][0], ~E_)); B0, RR = c('現行'), c('R 剔弱')
for k, s in (('R＋S 留現金 2.5%', 'S 縮小・留現金 2.5%'), ('R＋S 分給其他檔 2.5%', 'S 縮小・分給其他檔 2.5%')):
    a, S_ = c(k), c(s); T1 = all(a[i][0] >= B0[i][0] - .01 for i in (0, 1)); T2 = all(a[i][1] > B0[i][1] for i in (0, 1)); T3 = all(a[i][2] >= max(RR[i][2], S_[i][2]) for i in (0, 1)); print(f'{k}：①年化 {"✓" if T1 else "✗"} ②回撤 {"✓" if T2 else "✗"} ③Calmar 不輸單獨 {"✓" if T3 else "✗"}；抽樣 Calmar 勝率 對現行 {pw(k, "現行")}、對 R {pw(k, "R 剔弱")}、對 S {pw(k, s)}')
print('\n二、高原（Calmar 2005–15｜2016–24；年化）')
for c_ in (.4, .5, .6):
    for x in (.02, .025, .03, .035, .04): o1, o2 = run(rem(c_), cashv(x))[0], run(rem(c_), full_(x))[0]; f = lambda o: f'{met(o, E_)[2]:.2f}｜{met(o, ~E_)[2]:.2f}（{met(o, E_)[0]:+.0%}｜{met(o, ~E_)[0]:+.0%}，回撤 {met(o, E_)[1]:.0%}｜{met(o, ~E_)[1]:.0%}）'; print(f'剔弱 {c_:.0%}・目標 {x:.1%}：留現金 {f(o1)}；分給其他檔 {f(o2)}')
print('\n三、對照：隨機剔除同檔數＋S（200 次）'); rng = np.random.default_rng(137)
def rrem(t): j, a, b = FT[t]; n = int(((a <= .5) & (b <= .5)).sum()) if len(j) >= 4 else 0; return np.sort(rng.permutation(j)[n:])
for nm, wf, k in (('留現金', cashv(.025), 'R＋S 留現金 2.5%'), ('分給其他檔', full_(.025), 'R＋S 分給其他檔 2.5%')): Z = np.array([[*met(o, E_)[:3], *met(o, ~E_)[:3]] for o in (run(rrem, wf)[0] for _ in range(200))]); a = c(k); print(f'{nm}：隨機 Calmar 中位 {np.median(Z[:, 2]):.2f}｜{np.median(Z[:, 5]):.2f}；R＋S 的百分位 年化 {(Z[:, 0] < a[0][0]).mean():.0%}｜{(Z[:, 3] < a[1][0]).mean():.0%}、Calmar {(Z[:, 2] < a[0][2]).mean():.0%}｜{(Z[:, 5] < a[1][2]).mean():.0%}')
yy = lambda o: [round((np.prod([np.prod(1 + x) for x, q in zip(o, yr == y) if q]) - 1) * 100) for y in range(2005, 2025)]; print('\n四、逐年 %')
for k in ('現行', 'R 剔弱', 'R＋S 留現金 2.5%', 'R＋S 分給其他檔 2.5%'): print(k, yy(RES[k][0]))
def eps(o, k): z = np.concatenate([x for x, q in zip(o, k) if q]); w = np.r_[1, np.cumprod(1 + z)]; m_ = np.maximum.accumulate(w); return [f'{v:.0%}' for v in sorted(pd.Series(w / m_ - 1).groupby(np.cumsum(w == m_)).min())[:5]]
print('前 5 大回撤（2005–15｜2016–24）'); [print(' ', k, eps(RES[k][0], E_), eps(RES[k][0], ~E_)) for k in ('現行', 'R 剔弱', 'S 縮小・留現金 2.5%', 'R＋S 留現金 2.5%', 'R＋S 分給其他檔 2.5%')]
A_ = [atr[t, j].mean() for t in rd for j in [rem(.5)(t)] if len(j)]; print('平均 ATR：全名單', f'{np.mean([atr[t, odd(t)].mean() for t in rd if len(odd(t))]):.2%}', '剔弱後', f'{np.mean(A_):.2%}')
m_ = []
for t in rd:
    j, a, b = FT[t]
    if len(j) < 4: continue
    w = (a <= .5) & (b <= .5); jj, G = gx(t, j); k = np.isin(jj, j[w]); r = G[-1] - 1
    if k.any() and (~k).any(): m_.append(r[~k].mean() - r[k].mean())
m_ = np.array(m_); sd = m_.std(); print(f'\n五、前瞻紀錄要多久：每期 留下 − 剔除 平均 {m_.mean() * 100:+.2f} 點、標準差 {sd * 100:.1f}（奇數半池）；若真實差距為一半（{m_.mean() * 50:.1f} 點）、全部代碼標準差約 ÷√2，達到 t＝2 約需 {(2 * sd / 2 ** .5 / (m_.mean() / 2)) ** 2:.0f} 個月；若差距不打折 {(2 * sd / 2 ** .5 / m_.mean()) ** 2:.0f} 個月')
