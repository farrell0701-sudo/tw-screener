# 觀察 O-141（奇數）：階梯內依 60 日線分 向上／盤整／向下 的 50 日表現（使用者提出）
# 事前寫定：
#   向上＝收盤 > MA60 且 MA60 高於 k 日前；向下＝收盤 < MA60 且 MA60 低於 k 日前；盤整＝其餘（再拆：跌破但均線仍上彎＝回檔、站上但均線下彎＝反彈）。k＝5 主，1、20 對照
#   階梯＝M-476 五格；每月第一個交易日、工作台股池、隔日開盤、50 日、扣 0.77%；超額＝減股池等權；組間差＝同一天階梯內比較（扣同日階梯平均）
#   「有分辨力」標準：與「向上」的同日差 |x| ≥ 1.5 點、按年抽樣 95% 不含 0、兩期同號；筆數 <200 只列不判
#   第二角度：剛進入階梯（前 20 日都不在）的事件；大盤（加權指數）60 日線三狀態
import sys, io, contextlib, warnings
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
warnings.filterwarnings('ignore')
from data import Base
import wb
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init(); um = wb._mask(wb.universe(min_amt_q=0.2)); AP = np.asarray(wb.f('atrp', n=20).a, float) * 100
d = wb._d(); dates = pd.DatetimeIndex(d.dates); C = d.C; B = Base(); assert (d.parity[um.any(0)] == 1).all(), '只能用奇數'
e = lambda a: pd.DataFrame(C).ewm(span=a, adjust=False).mean().to_numpy(); e200 = e(200); SP = np.where(np.isfinite(C).cumsum(0) >= 200, (e(12) - e200) / e200 * 100, np.nan)
SI = np.digitize(np.nan_to_num(SP, nan=-99), [-10, 0, 5, 10, 20, 30, 50]); AI = np.digitize(np.nan_to_num(AP, nan=99), [1.80, 2.50, 3.24, 4.26]); CL = {(4, 0): '10–20%・V1', (4, 1): '10–20%・V2', (5, 1): '20–30%・V2', (6, 1): '30–50%・V2', (6, 2): '30–50%・V3'}
STAIR = np.isin(SI * 10 + AI, [a * 10 + b for a, b in CL])
M60 = np.asarray(wb._roll(C, lambda s: s.rolling(60).mean())); SL = {k: np.asarray(wb._roll(C, lambda s, k=k: (m := s.rolling(60).mean()) / m.shift(k) - 1)) for k in (1, 5, 20)}
F = {h: wb._fwd(h) for h in (20, 50)}; BM = {h: np.array([np.nanmean(F[h][t, um[t]]) if um[t].any() else np.nan for t in range(len(dates))]) for h in F}
tx = pd.Series(np.asarray(B.get('TAIEX_P'), float)); mx = tx.rolling(60).mean(); MK = np.select([(tx > mx) & (mx > mx.shift(5)), (tx < mx) & (mx < mx.shift(5))], ['大盤向上', '大盤向下'], '大盤盤整')
def frame(t, j): return pd.DataFrame({'t': t, 'j': j, 'st': STAIR[t, j], 'cell': SI[t, j] * 10 + AI[t, j], 'ab': C[t, j] > M60[t, j], **{f's{k}': SL[k][t, j] for k in SL}, 'dist': C[t, j] / M60[t, j] - 1, 'e': F[50][t, j] - BM[50][t], 'e20': F[20][t, j] - BM[20][t], 'r': F[50][t, j] - .0077, 'atr': AP[t, j], 'sp': SP[t, j], 'mk': MK[t], 'yr': dates[t].year})
def state(D, k): u = D[f's{k}'] >= 0; return np.select([D.ab & u, ~D.ab & ~u, ~D.ab & u], ['向上', '向下', '盤整：跌破但上彎'], '盤整：站上但下彎')
rng = np.random.default_rng(5); W = np.array([np.bincount(rng.integers(0, 20, 20), minlength=20) for _ in range(3000)])
def bt(D, c, a, b=None):
    y, v = D.yr.to_numpy() - 2005, D[c].to_numpy(float); f = lambda m: (np.bincount(y[m], v[m], 20), np.bincount(y[m], minlength=20)); s, n = f(a); p = s.sum() / n.sum(); z = W @ s / np.maximum(W @ n, 1)
    if b is not None: s, n = f(b); p -= s.sum() / n.sum(); z = z - W @ s / np.maximum(W @ n, 1)
    return p * 100, *np.percentile(z, [2.5, 97.5]) * 100
def table(D, g, order, ref, x='x'):
    o = []; early = (D.yr <= 2015).to_numpy(); g = np.asarray(g); R = g == ref
    for n in order:
        m = np.isin(g, n if isinstance(n, tuple) else (n,)); v = D[m]
        if not m.sum(): o.append({'組': n[0][:2] + '（合計）' if isinstance(n, tuple) else n, '筆數': 0}); continue
        a = bt(D, 'e', m); q = dict(組=n[0][:2] + '（合計）' if isinstance(n, tuple) else n, 筆數=int(m.sum()), 占比=f'{m.mean():.0%}', 淨=round(v.r.mean() * 100, 1), 中位=round(v.r.median() * 100, 1), 勝率=f'{(v.r > 0).mean():.0%}', 超額=f'{a[0]:+.1f}（{a[1]:+.1f}～{a[2]:+.1f}）', 兩期=f'{v.e[early[m]].mean() * 100:+.1f}／{v.e[~early[m]].mean() * 100:+.1f}', 左尾=f'{(v.r <= -.2).mean():.1%}', 右尾=f'{(v.r >= .3).mean():.1%}', ATR=round(v.atr.median(), 2), 離60日線=f'{v.dist.median():+.1%}')
        if n != ref and x: b = bt(D, x, m, R); p = [(D[x][m & k].mean() - D[x][R & k].mean()) * 100 for k in (early, ~early)]; ok = m.sum() >= 200 and abs(b[0]) >= 1.5 and b[1] * b[2] > 0 and p[0] * p[1] > 0; q['同日差 vs ' + ref] = f'{b[0]:+.1f}（{b[1]:+.1f}～{b[2]:+.1f}；{p[0]:+.1f}／{p[1]:+.1f}）' + ('✓' if ok else '')
        o.append(q)
    return pd.DataFrame(o).fillna('').to_string(index=False)
ts = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); T, J = np.nonzero((um & np.isfinite(F[50]) & np.isfinite(SP) & np.isfinite(SL[20]))[ts]); D = frame(np.asarray(ts)[T], J); D['x'] = D.e - D.groupby(['st', 't']).e.transform('mean')
ORD = ['向上', ('盤整：跌破但上彎', '盤整：站上但下彎'), '盤整：跌破但上彎', '盤整：站上但下彎', '向下']; S = D[D.st].reset_index(drop=True); N = D[~D.st].reset_index(drop=True)
print(f'階梯內 {len(S):,} 筆、階梯外 {len(N):,} 筆、{S.t.nunique()} 個月；最後取樣 {dates[D.t.max()].date()}')
for k in (5, 1, 20): print(f'\n一、階梯內（MA60 與 {k} 日前比）'); print(table(S, state(S, k), ORD, '向上'))
print('\n二、對照：階梯外（k＝5）'); print(table(N, state(N, 5), ORD, '向上'))
S['g'] = np.where(state(S, 5) == '向上', '向上', np.where(state(S, 5) == '向下', '向下', '盤整')); print('\n三、階梯各格 超額（筆數）'); print(pd.DataFrame({n: {g: f'{v.e.mean() * 100:+.1f}（{len(v)}）' if len(v := S[(S.cell == a * 10 + b) & (S.g == g)]) else '–' for g in ('向上', '盤整', '向下')} for (a, b), n in CL.items()}).T.to_string())
print('\n四、每年各狀態占比 %'); print((S.groupby(['yr', 'g']).size().unstack(fill_value=0).pipe(lambda z: z.div(z.sum(1), axis=0)) * 100).round(0).astype(int).T.to_string())
print('\n五、離 60 日線多遠（階梯內三等分、同日差 vs 中間）'); print(table(S, pd.qcut(S.dist, [0, .1, .3667, .6333, .9, 1], labels=['最低 10%', '偏低', '中間', '偏高', '最高 10%']).astype(str), ['最低 10%', '偏低', '中間', '偏高', '最高 10%'], '中間'))
print('\n六、剛進入階梯（前 20 日都不在；每日事件）'); pr = pd.DataFrame(STAIR).rolling(20, min_periods=20).max().shift(1).to_numpy(); t0, t1 = ts[0], ts[-1] + 20; Q = um & STAIR & (pr == 0) & np.isfinite(F[50]) & np.isfinite(SL[20]); Q[:t0] = False; Q[dates > pd.Timestamp('2024-08-31')] = False; t, j = np.nonzero(Q); E = frame(t, j); print(table(E, state(E, 5), ORD, '向上', x='e'))
print('\n七、大盤 60 日線三狀態（階梯內；超額已扣股池、淨為絕對報酬；同日無法比，差值用超額）'); print(table(S, S.mk, ['大盤向上', '大盤盤整', '大盤向下'], '大盤向上', x='e')); z = S.groupby(['mk', 'g']).agg(筆數=('e', 'size'), 超額=('e', 'mean'), 淨=('r', 'mean'), 左尾=('r', lambda v: (v <= -.2).mean())); print((z.assign(超額=z.超額 * 100, 淨=z.淨 * 100, 左尾=z.左尾 * 100)).round(1).to_string())
