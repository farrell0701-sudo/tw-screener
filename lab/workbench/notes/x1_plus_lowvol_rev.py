"""觀察（奇數、2005-01～2024-11-22；使用者：會一起跌，但大虧比例極低，要看加入後的效果）：X1 主候選＋「低波動營收股」
【執行前覆盤，寫於看結果之前】
反駁先寫：單檔左尾薄 ≠ 組合回撤淺（齊跌時沒有一檔算大虧）；O-175 的 SP 較淺幾乎全因波動低，X1 摻現金即可做到 → 公平對照＝同波動的「X1＋現金」。
新籃 L（定義來自 O-189，看過奇數結果＝樣本內）：X1 換股日、X1 營收池（R4 前 10%）∩ 價差 ≥5% ∩ ATR% <3.24，扣掉當期 X1 名單；每檔 1/max(n,5)、不足留現金、月換股、隔日開盤、漲停鎖死買不到。
成本：每邊 0.535%（同 X1，來回 1.07%）。奇數半池名額 5＝X1 觀察慣例（O-127）。
組合：X1 50＋L 50（主）、X1 75＋L 25；每月第一個交易日拉回、計移轉成本。
對照：①X1 ②X1 摻現金至與組合同波動（全期波動比，各段用同一比例）③X1 50＋「同條件但營收非前 10%」的隨機同檔數籃（20 次，看是不是任何低波動股都行）。
判準（事前固定；主組合對②）：加分＝Calmar 2005–15 與 2016–24 皆較高、全期差 ≥ +0.15、60 日區塊配對抽樣 P ≥0.8。只贏①不贏②＝只是降低風險，不算加分。
穩健（不列判準）：L 換股日延後 5、10 個交易日；L 去掉與 X1 的價格條件重疊已在定義中。
另報：日／月相關、X1 最差 10% 月份與回撤段的 L 表現、檔數、X1 的隨機切半範圍（CLAUDE.md 規定，只輸出範圍）。
事前預期：回撤變淺；對②約 60% 不過。保留集 2024-11-25 起與偶數不看。"""
import sys, io, contextlib, warnings
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
warnings.filterwarnings('ignore')
from data import Base
import wb, engine, full
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init(); AP = np.asarray(wb.f('atrp', n=20).a, float) * 100
d = wb._d(); B = Base(); X = full.FullSim(engine.load_spec('x_dh5'), B); dt = pd.DatetimeIndex(d.dates); par = np.asarray(d.parity) == 1; N = d.N
C = pd.DataFrame(d.C); e12 = C.ewm(span=12, adjust=False).mean().to_numpy(); e200 = C.ewm(span=200, adjust=False).mean().to_numpy(); SP = np.where(C.expanding().count().to_numpy() >= 200, (e12 - e200) / e200 * 100, np.nan)
END = pd.Timestamp('2024-11-22'); allrd = list(X.rd); rng = np.random.default_rng(1)
def low(t, rev=True):
    c = np.zeros(N, bool); p = np.asarray(X.pool(t)); c[p] = True
    with np.errstate(all='ignore'): z = X.U[t] & (SP[t] >= 5) & (AP[t] < 3.24)
    c = c & z if rev else ~c & z; c[X.lists(t)] = False; return np.nonzero(c & par)[0]
xl = lambda t: np.array([j for j in X.lists(t) if par[j]], int)
def periods(pick, shift=0):
    o = []; q = [t + shift for t in allrd if dt[t] >= pd.Timestamp('2005-01-01')]
    for t, u in zip(q[:-1], q[1:]):
        if dt[u] > END: break
        j = np.asarray(pick(t), int); j = j[X.V[t + 1, j] & (X.OA[t + 1, j] > 0) & ~X.LU[t + 1, j]] if len(j) else j; b = X.OA[t + 1, j]; e = np.where(X.OA[u + 1, j] > 0, X.OA[u + 1, j], X.Cf[u + 1, j]); o.append((t, u, j, X.Cf[t + 1:u + 1, j] / b, e / b))
    return o
def nav(P, mn=5, fee=.00535):
    s = pd.Series(np.nan, index=dt); v = 1.; w0 = {}
    for t, u, j, G, e in P:
        n = len(j); w = 1 / max(n, mn); S = set(j.tolist()); ch = len(S - w0.keys()) * w + sum(q for k, q in w0.items() if k not in S) + sum(abs(w - w0[k]) for k in S & w0.keys()); v *= 1 - ch * fee
        s.iloc[t + 1:u + 1] = v * (1 - n * w + w * G.sum(1)) if n else v; T_ = 1 - n * w + w * e.sum(); w0 = {int(k): w * x / T_ for k, x in zip(j, e)}; v *= T_
    return s
P1, PL = periods(xl), periods(low); nX, nL = nav(P1), nav(PL); a0, a1 = P1[0][0] + 1, P1[-1][1]; IDX = dt[a0:a1 + 1]
ret = lambda s: s.iloc[a0:a1 + 1].ffill().fillna(1.).pct_change().fillna(s.iloc[a0] - 1 if np.isfinite(s.iloc[a0]) else 0.)
rX, rL = ret(nX), ret(nL); ms = np.r_[True, IDX.month[1:] != IDX.month[:-1]]
def mix(rs, ws, fee=.00535):
    w = np.array(ws, float); out = np.zeros(len(IDX)); cur = w.copy(); M = np.column_stack([r.to_numpy() for r in rs])
    for i in range(len(IDX)):
        c = 0.
        if ms[i] and i: c = np.abs(cur / cur.sum() - w).sum() * fee; cur = w.copy()
        g = cur * (1 + M[i]); out[i] = g.sum() / cur.sum() * (1 - c) - 1; cur = g
    return pd.Series(out, index=IDX)
def st(r):
    n = np.r_[1, np.cumprod(1 + np.asarray(r))]; m = (n / np.maximum.accumulate(n) - 1).min(); y = n[-1] ** (252 / len(r)) - 1; return y, m, y / -m, np.std(r) * 252 ** .5
SEG = {'2005–15': IDX.year <= 2015, '2016–20': (IDX.year >= 2016) & (IDX.year <= 2020), '2021–24': IDX.year >= 2021, '2016–24': IDX.year >= 2016, '全期': IDX.year > 0}
fm = lambda x: f'{x[0]*100:.1f}/{x[1]*100:.1f}/{x[2]:.2f}'
def line(nm, r): print(f'{nm:<16}', '｜'.join(f'{k} {fm(st(r[m]))}' for k, m in SEG.items()), f'｜波動 {st(r)[3]*100:.1f}% 夏普 {np.mean(r)/np.std(r)*252**.5:.2f}')
m50, m75 = mix([rX, rL], [.5, .5]), mix([rX, rL], [.75, .25]); zero = rX * 0
print('期間', IDX[0].date(), IDX[-1].date(), '檔數中位 X1', np.median([len(p[2]) for p in P1]), 'L', np.median([len(p[2]) for p in PL]), 'L <5 檔月份', np.mean([len(p[2]) < 5 for p in PL]).round(2)); print('年化/回撤/Calmar')
line('X1', rX); line('L 低波動營收', rL); line('X1 50＋L 50', m50); line('X1 75＋L 25', m75)
def same(r): f = r.std() / rX.std(); return f, rX * f
boot = np.random.default_rng(2)
def test(r, nm):
    f, z = same(r); line(f'  X1×{f:.0%}＋現金', z); a, b = r.to_numpy(), z.to_numpy(); L = len(a); o = []
    for _ in range(2000): I = ((boot.integers(0, L, L // 60 + 1)[:, None] + np.arange(60)) % L).ravel()[:L]; o.append(st(a[I])[2] - st(b[I])[2])
    dd = {k: st(r[m])[2] - st(z[m])[2] for k, m in SEG.items()}; p = np.mean(np.array(o) > 0); print(f'  {nm} − 同波動 X1：ΔCalmar', {k: round(v, 2) for k, v in dd.items()}, f'P={p:.0%}', '判定', '加分' if dd['2005–15'] > 0 and dd['2016–24'] > 0 and dd['全期'] >= .15 and p >= .8 else '不算加分'); return dd
test(m50, '50／50'); test(m75, '75／25'); test(rL, 'L 單獨')
mo = lambda r: (1 + r).groupby(IDX.to_period('M')).prod() - 1; MX, ML = mo(rX), mo(rL); mk = pd.Series(np.asarray(d.taiex_tr, float), index=dt).pct_change().reindex(IDX).fillna(0); MM = mo(mk)
print('\n相關：日', round(rX.corr(rL), 2), '月', round(MX.corr(ML), 2), '月（減大盤）', round((MX - MM).corr(ML - MM), 2)); bad = MX <= MX.quantile(.1)
print(f'X1 最差 10% 月（{bad.sum()}）：X1 {MX[bad].mean():+.1%} L {ML[bad].mean():+.1%} 大盤 {MM[bad].mean():+.1%}；L 也跌 {(ML[bad]<0).mean():.0%}｜大盤跌 ≥5% 月：X1 {MX[MM<=-.05].mean():+.1%} L {ML[MM<=-.05].mean():+.1%}｜平常 X1 {MX[~bad].mean():+.1%} L {ML[~bad].mean():+.1%}')
nv = (1 + rX).cumprod(); pk = nv.cummax(); ddx = nv / pk - 1; i = 0; ep = []
for g, s in ddx.groupby((ddx == 0).cumsum()):
    if s.min() <= -.12: lo = s.idxmin(); st0 = s.index[0]; ep.append((s.min(), st0, lo, (1 + rL[(IDX > st0) & (IDX <= lo)]).prod() - 1, (1 + mk[(IDX > st0) & (IDX <= lo)]).prod() - 1))
for e in sorted(ep)[:8]: print(f'  X1 回撤 {e[0]:+.1%} {e[1].date()}→{e[2].date()}：L {e[3]:+.1%} 大盤 {e[4]:+.1%}')
al = lambda P: np.concatenate([p[4] - 1 for p in P if len(p[2])]); a, b = al(P1), al(PL); print(f'單檔每期 ≤−15%：X1 {(a<=-.15).mean():.1%} L {(b<=-.15).mean():.1%}；平均 {a.mean():+.2%} {b.mean():+.2%}')
print('\n穩健：L 換股日延後')
for s in (5, 10): r = ret(nav(periods(low, s))); q = mix([rX, r], [.5, .5]); f, z = same(q); print(f' +{s} 日 L {fm(st(r))}｜50／50 {fm(st(q))}｜同波動 X1 {fm(st(z))}')
R = []; cnt = {p[0]: len(low(p[0])) for p in PL}
for b in range(20): r = ret(nav(periods(lambda t: rng.choice(low(t, False), min(cnt.get(t, 0), len(low(t, False))), replace=False)))); q = mix([rX, r], [.5, .5]); z = same(q)[1]; R.append((st(r)[0], st(r)[1], st(r)[2], st(q)[2], st(q)[2] - st(z)[2]))
R = np.array(R); print('隨機低波動、營收非前 10%（20 次中位）：單獨 年化/回撤/Calmar', np.round(np.median(R[:, :3], 0), 3), '50／50 Calmar', np.median(R[:, 3]).round(2), 'Δ同波動 X1', np.median(R[:, 4]).round(2), '範圍', R[:, 4].min().round(2), R[:, 4].max().round(2))
PA = periods(lambda t: X.lists(t)); K = []
for _ in range(300):
    h = rng.random(N) < .5; r = ret(nav([(t, u, j[h[j]], G[:, h[j]], e[h[j]]) for t, u, j, G, e in PA])); K.append([st(r[m])[2] for m in SEG.values()])
print('X1 隨機切半 Calmar 5%～95%', {k: tuple(np.percentile(np.array(K)[:, i], [5, 95]).round(2)) for i, k in enumerate(SEG)})
