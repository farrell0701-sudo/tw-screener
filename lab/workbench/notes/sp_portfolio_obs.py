# 觀察 O-173：L-311 通過後的回測層觀察（清單在 L-311 登記時已列）：回撤段、報酬集中度、下跌月、與 X1 的互補時間、換手與成本
# 口徑：全部代碼、單一帳本（不隨機略過、起始日不錯開）、扣成本、2007-01～2024-11-22；只描述，不改規則
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB / 'exp')); import L311 as Q
LX, AM, d, X0, dt = Q.sp_lists(); B = X0.B; s = Q.SP(Q.engine.load_spec('x_dh5'), B); s.LX = LX; s.rd = sorted(LX); s.RD = set(s.rd); s.parity = np.asarray(d.parity); x = Q.full.FullSim(Q.engine.load_spec('x_dh5'), B); P = lambda v, k=1: f'{v * 100:+.{k}f}'
i0 = int(dt.searchsorted(pd.Timestamp(Q.START))); T = int(dt.searchsorted(pd.Timestamp(Q.END), side='right')); ds = dt[i0:T]
def run(S, slip=None):
    old = (S.SLIP, S.FEE, S.TAX); 
    if slip == 0: S.SLIP = S.FEE = S.TAX = 0.
    A = Q.full.Account(S, 1.0, 0.0, np.random.default_rng(0)); r = np.zeros(T); m = np.zeros((T, 2))
    for i in range(i0, T): r[i] = A.step(i, i0); m[i] = (A.sh > 0).sum(), 1 - A.cash / A.eqp
    S.SLIP, S.FEE, S.TAX = old; return pd.Series(r[i0:T], ds), m[i0:T], A
rs, ms, As = run(s); rx, mx, Ax = run(x); g0, *_ = run(s, 0); gx, *_ = run(x, 0); tr = np.asarray(d.taiex_tr, float); ri = pd.Series((tr[1:] / tr[:-1] - 1)[i0 - 1:T - 1], ds); mo = np.asarray(ds.to_period('M').astype('int64')); rh = pd.Series(Q.mix(rs.to_numpy(), rx.to_numpy(), mo, .0107), ds); R = pd.DataFrame({'SP': rs, 'X1': rx, '各半': rh, '大盤': ri}); N = (1 + R).cumprod(); DD = N / N.cummax() - 1
f = lambda r: '{:+.1%}／{:.1%}／{:.2f}'.format(*Q.met(r.to_numpy())[:3]); print('單一帳本 全期｜2016–24：' + '；'.join(f'{c} {f(R[c])}｜{f(R[c].loc["2016":])}' for c in R)); print(f'不扣成本 SP {f(g0)}、X1 {f(gx)} → 成本每年 SP {(Q.met(g0.to_numpy())[0] - Q.met(rs.to_numpy())[0]):.1%}、X1 {(Q.met(gx.to_numpy())[0] - Q.met(rx.to_numpy())[0]):.1%}')
print('\n一、最深 6 段回撤（SP）')
def eps(c, k=6):
    w, n = DD[c].to_numpy().copy(), N[c].to_numpy(); o = []; used = np.zeros(len(w), bool)
    for _ in range(k): e = int(np.where(used, 0, w).argmin()); a = int(n[:e + 1].argmax()); b = np.nonzero(n[e:] >= n[a])[0]; z = e + (int(b[0]) if len(b) else len(n) - 1 - e); used[a:z + 1] = True; o.append((a, e, z, w[e]))
    return o
for c in ('SP', 'X1'):
    print(f'  {c}：'); [print(f'    {ds[a].date()}→{ds[e].date()}（回到前高 {ds[z].date()}，共 {z - a} 日）：' + '、'.join(f'{k} {P(N[k].iloc[e] / N[k].iloc[a] - 1)}' for k in R) + f'；曝險 SP {ms[a:e + 1, 1].mean():.0%}、X1 {mx[a:e + 1, 1].mean():.0%}') for a, e, z, w in eps(c)]
print('  水下（低於前高）天數比例：' + '、'.join(f'{c} {(DD[c] < -.001).mean():.0%}（跌 >10% 占 {(DD[c] < -.1).mean():.0%}）' for c in R))
M = (1 + R).groupby(R.index.to_period('M')).prod() - 1; yy = np.asarray(M.index.year)
print('\n二、報酬集中度'); [print(f'  {c}：最好 10 個月占總對數報酬 {np.log1p(M[c]).nlargest(10).sum() / np.log1p(M[c]).sum():.0%}；去掉後年化 {np.expm1((np.log1p(M[c]).sum() - np.log1p(M[c]).nlargest(10).sum()) / len(M) * 12):+.1%}；月勝率 {(M[c] > 0).mean():.0%}、最差月 {P(M[c].min())}（{M[c].idxmin()}）、最好月 {P(M[c].max())}（{M[c].idxmax()}）') for c in R]
def trades(A):                                                                               # 持倉段：從 0 股到回 0 股
    o, st = [], {}
    for D, k, j, q, px, why in A.log:
        z = st.setdefault(j, dict(sh=0., out=0., inn=0., d0=D, w=0.)); eq = None
        if k == '買': z['sh'] += q; z['out'] += q * px / (1 - .00085); z['d0'] = z['d0'] if z['sh'] > q else D
        else:
            z['sh'] -= q; z['inn'] += q * px * (1 - .00085 - .003)
            if z['sh'] < 1e-9: o.append((j, z['d0'], D, z['inn'] / z['out'] - 1, z['inn'] - z['out'], z['out'])); st.pop(j)
    return pd.DataFrame(o, columns=['j', 'a', 'b', 'r', 'pl', 'out'])
ns = {c: N[c] for c in ('SP', 'X1')}; TR = {}
for c, A in (('SP', As), ('X1', Ax)):
    t = trades(A); t['c'] = t.pl / ns[c].reindex(pd.DatetimeIndex(t.a), method='ffill').to_numpy(); TR[c] = t; w, l = t[t.r > 0], t[t.r <= 0]; t['days'] = [int(dt.get_loc(b) - dt.get_loc(a)) for a, b in zip(t.a, t.b)]; k = max(int(len(t) * .1), 1); top = t.c.nlargest(k); print(f'  {c} 逐筆（{len(t)} 筆，平均抱 {t.days.mean():.0f} 日）：勝率 {len(w) / len(t):.0%}、平均賺 {P(w.r.mean())}%、平均賠 {P(l.r.mean())}%、賺賠比 {w.r.mean() / -l.r.mean():.2f}、每筆平均 {P(t.r.mean())}%、中位 {P(t.r.median())}%；最賺 10% 筆數占總獲利 {top.sum() / t.c.sum():.0%}；單筆 ≤−20% {(t.r <= -.2).mean():.1%}、≥+50% {(t.r >= .5).mean():.1%}；單筆最大拖累 {P(t.c.min(), 2)} 點、最大貢獻 {P(t.c.max(), 2)} 點')
print('\n三、大盤漲跌月'); br = None
for n, m in (('大盤漲', M['大盤'] > 0), ('大盤跌', M['大盤'] <= 0), ('大盤跌 ≥5%', M['大盤'] <= -.05), ('X1 跌', M.X1 < 0), ('X1 跌 ≥5%', M.X1 <= -.05), ('X1 輸大盤', M.X1 < M['大盤']), ('SP 輸大盤', M.SP < M['大盤'])): print(f'  {n}（{int(m.sum())} 月）：' + '、'.join(f'{c} {P(M[c][m].mean())}' for c in R) + f'；SP 為正 {(M.SP[m] > 0).mean():.0%}、SP 贏 X1 {(M.SP > M.X1)[m].mean():.0%}')
b = lambda c, q: np.polyfit(M['大盤'][q], M[c][q], 1); [print(f'  {n}：' + '、'.join(f'{c} beta {b(c, q)[0]:.2f}、月 alpha {P(b(c, q)[1])}' for c in ('SP', 'X1', '各半'))) for n, q in (('2007–15', yy <= 2015), ('2016–24', yy >= 2016))]
print('\n四、和 X1 的互補'); e12 = np.log1p(M[['SP', 'X1']]).rolling(12).sum(); df = (e12.SP - e12.X1).dropna(); print(f'  滾動 12 個月 SP 領先 X1 的時間 {(df > 0).mean():.0%}；最大領先 {np.expm1(df.max()):+.0%}（{df.idxmax()}）、最大落後 {np.expm1(df.min()):+.0%}（{df.idxmin()}）'); i12 = np.log1p(M['大盤']).rolling(12).sum(); print('  滾動 12 個月輸大盤的時間：' + '、'.join(f'{c} {(np.log1p(M[c]).rolling(12).sum() - i12).dropna().lt(0).mean():.0%}' for c in ('SP', 'X1', '各半')) + f'；SP 與 X1 同時輸 {((e12.SP < i12) & (e12.X1 < i12))[11:].mean():.0%}（獨立時預期 {((e12.SP < i12)[11:].mean() * (e12.X1 < i12)[11:].mean()):.0%}）')
ov = []; [ov.append((dt[t].year, len(set(LX[t]) & set(x.lists(u))) / max(min(len(LX[t]), len(x.lists(u))), 1))) for t in s.rd for u in [next((v for v in x.rd if v >= t), None)] if u is not None and len(LX[t]) and len(x.lists(u))]; ov = pd.DataFrame(ov, columns=['y', 'o']); print(f'  名單重疊（占較小名單）平均 {ov.o.mean():.0%}（2016–24 {ov.o[ov.y >= 2016].mean():.0%}）；兩者同時深回撤（>15%）的日子 {((DD.SP < -.15) & (DD.X1 < -.15)).mean():.1%}，SP 自己 {(DD.SP < -.15).mean():.1%}、X1 自己 {(DD.X1 < -.15).mean():.1%}')
print('\n五、輸大盤的年度'); [print(f'  {y}：SP {P(np.prod(1 + rs[rs.index.year == y]) - 1, 0)}% vs 大盤 {P(np.prod(1 + ri[ri.index.year == y]) - 1, 0)}%；平均檔數 {ms[ds.year == y, 0].mean():.0f}、曝險 {ms[ds.year == y, 1].mean():.0%}') for y in range(2007, 2025) if np.prod(1 + rs[rs.index.year == y]) < np.prod(1 + ri[ri.index.year == y])]
me = N.groupby(N.index.to_period('M')).last(); md = DD.groupby(DD.index.to_period('M')).min(); q = slice(None, None, 3); json.dump(dict(x=[str(v) for v in me.index[q]], n={c: [round(float(v), 2) for v in me[c][q]] for c in me}, x2=[str(v) for v in md.index[q]], d={c: [round(float(v) * 100, 1) for v in md[c].rolling(3, min_periods=1).min()[q]] for c in md}), open('/tmp/o173.json', 'w'), ensure_ascii=False)
