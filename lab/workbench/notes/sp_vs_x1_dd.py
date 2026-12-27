# 觀察 O-175：SP（L-311 規則）與 X1 主候選的回撤差在哪——深度、速度、多久回來、誰造成的、是否同時（使用者提問）
# 口徑：全部代碼（L-311 已用過，規則不變）、扣成本、2007-01～2024-11-22（保留集未看）；路徑統計用種子 1000 的 100 條，拆解用單一帳本（不略過、不錯開）
# 定義：回撤段＝淨值前高 → 最低 → 回到前高，深度 ≥10% 才算（同 O-144）；段內拆解 SP − X1 ＝ 曝險差 ＋ 持股差（每日：持股報酬＝日報酬÷前一日收盤曝險）
# 事前標準「SP 較淺是真的」三項皆過：①2007–15、2016–24 路徑中位最大回撤都較淺 ②X1 摻現金降到與 SP 同波動後，兩段仍較淺 ③配對時間區塊抽樣（60 日一塊、2,000 次）P(SP 較淺) ≥ 0.8；同波動版另報
# 已知風險：較淺可能只是波動低或現金多（O-170：早期檔數少）；只描述，不改規則
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB / 'exp')); import L311 as Q
LX, AM, d, X0, dt = Q.sp_lists(); B = X0.B; s = Q.SP(Q.engine.load_spec('x_dh5'), B); s.LX = LX; s.rd = sorted(LX); s.RD = set(s.rd); s.parity = np.asarray(d.parity); x = Q.full.FullSim(Q.engine.load_spec('x_dh5'), B); Q.SIM.update(SP=s, X1=x)
i0 = int(dt.searchsorted(pd.Timestamp(Q.START))); T = int(dt.searchsorted(pd.Timestamp(Q.END), side='right')); ds = dt[i0:T]; Y = np.asarray(ds.year); SG = (('2007–15', Y <= 2015), ('2016–24', Y >= 2016), ('全期', Y > 0)); P = lambda v, k=1: f'{v * 100:+.{k}f}'; tr = np.asarray(d.taiex_tr, float); ix = (tr[1:] / tr[:-1] - 1)[i0 - 1:T - 1]
def mdd(r): n = np.concatenate([[1], np.cumprod(1 + r)]); return (n / np.maximum.accumulate(n) - 1).min()
def job(a): return Q.one((a[0], None, 1000, a[1], .003))[0]
with Pool(2) as po: Z = po.map(job, [(st, p) for st in ('SP', 'X1') for p in range(100)], chunksize=5)
A = {'SP': np.array(Z[:100]), 'X1': np.array(Z[100:])}
def book(S):
    a = Q.full.Account(S, 1., 0., np.random.default_rng(0)); r = np.zeros(T); e = np.zeros(T); q = np.zeros(T); H = np.zeros((T, S.N), np.float32)
    for i in range(i0, T): r[i] = a.step(i, i0); q[i] = a.eqp; e[i] = 1 - a.cash / a.eqp; H[i] = a.sh
    return r[i0:T], e[i0:T], q[i0:T], H[i0:T], a
K = {k: book(S) for k, S in (('SP', s), ('X1', x))}; Cf = s.Cf[i0:T]
print('一、三項標準'); ok = []
for n, m in SG:
    v = {k: np.array([mdd(r[m]) for r in A[k]]) for k in A}; w = np.array([a[m].std() / b[m].std() for a, b in zip(A['SP'], A['X1'])]); vx = np.array([mdd(r[m] * u) for r, u in zip(A['X1'], w)]); ann = lambda r: np.prod(1 + r) ** (252 / len(r)) - 1
    print(f'  {n}：最大回撤中位 SP {P(np.median(v["SP"]))}（{P(np.percentile(v["SP"], 5))}～{P(np.percentile(v["SP"], 95))}）、X1 {P(np.median(v["X1"]))}（{P(np.percentile(v["X1"], 5))}～{P(np.percentile(v["X1"], 95))}）、大盤 {P(mdd(ix[m]))}；年波動 SP {np.median([r[m].std() for r in A["SP"]]) * 252 ** .5:.1%}、X1 {np.median([r[m].std() for r in A["X1"]]) * 252 ** .5:.1%} → X1 降到 {np.median(w):.0%} 資金後回撤 {P(np.median(vx))}、年化 {np.median([ann(r[m] * u) for r, u in zip(A["X1"], w)]):.1%}（SP {np.median([ann(r[m]) for r in A["SP"]]):.1%}）；曝險 SP {K["SP"][1][m].mean():.0%}、X1 {K["X1"][1][m].mean():.0%}'); ok.append((np.median(v['SP']) > np.median(v['X1']), np.median(v['SP']) > np.median(vx)))
rg = np.random.default_rng(175); a, b = K['SP'][0], K['X1'][0]
for n, m in SG:
    u, v = a[m], b[m]; L = len(u); c = u.std() / v.std(); o = []
    for _ in range(2000): I = ((rg.integers(0, L, L // 60 + 1)[:, None] + np.arange(60)) % L).ravel()[:L]; o.append((mdd(u[I]), mdd(v[I]), mdd(v[I] * c)))
    o = np.array(o); print(f'  抽樣 {n}：SP 較淺 P={(o[:, 0] > o[:, 1]).mean():.0%}（中位差 {P(np.median(o[:, 0] - o[:, 1]))} 點）；同波動 P={(o[:, 0] > o[:, 2]).mean():.0%}（{P(np.median(o[:, 0] - o[:, 2]))} 點）')
N = {k: np.cumprod(1 + K[k][0]) for k in K}; N['大盤'] = np.cumprod(1 + ix); DD = {k: v / np.maximum.accumulate(np.maximum(v, 1)) - 1 for k, v in N.items()}
def eps(k, th=.10):
    n = N[k]; o = []; i = 0; pk = 0
    while i < len(n):
        if n[i] >= n[pk]: pk = i; i += 1; continue
        z = next((q for q in range(i, len(n)) if n[q] >= n[pk]), len(n) - 1); e = pk + int(n[pk:z + 1].argmin())
        if n[e] / n[pk] - 1 <= -th: o.append((pk, e, z, n[e] / n[pk] - 1, z == len(n) - 1 and n[z] < n[pk]))
        i = z + 1; pk = z if n[z] >= n[pk] else pk
    return o
def contrib(k, a, e):                                                                       # 每檔在 (a, e] 的損益 ÷ a 日權益（含成本）
    r, ex, q, H, ac = K[k]; v = H[e] * Cf[e] - H[a] * Cf[a]
    for D, sd, j, sh, px, why in ac.log:
        if ds[a] < D <= ds[e]: v[j] += sh * px * (1 - s.FEE - s.TAX) if sd == '賣' else -sh * px / (1 - s.FEE)
    return v / q[a]
SV = pd.DataFrame(np.where(s.CA[i0 - 60:T] > 0, s.CA[i0 - 60:T], np.nan)).pct_change(fill_method=None).rolling(60, min_periods=40).std().to_numpy()[60:]   # 個股 60 日日波動
def hv(k, a): h = np.nonzero(K[k][3][a] > 0)[0]; return np.nanmedian(SV[a, h]) if len(h) else np.nan
print('\n二、回撤段一覽（單一帳本）'); E = {k: eps(k) for k in N}
for k in N:
    for th in (.10, .15, .20): g = [q for q in E[k] if q[3] <= -th]; print(f'  {k} ≥{th:.0%}：{len(g)} 段（2007–15 {sum(Y[q[0]] <= 2015 for q in g)}、2016–24 {sum(Y[q[0]] >= 2016 for q in g)}）' + (f'；深度中位 {P(np.median([q[3] for q in g]))}、高到低 {np.median([q[1] - q[0] for q in g]):.0f} 日、低到回前高 {np.median([q[2] - q[1] for q in g]):.0f} 日、每日跌速 {P(np.median([q[3] / (q[1] - q[0]) for q in g]), 2)}' if g else ''))
    print(f'    低於前高 >5% 的日子 {(DD[k] < -.05).mean():.0%}、>10% {(DD[k] < -.10).mean():.0%}、>15% {(DD[k] < -.15).mean():.0%}；最久水下 {max((q[2] - q[0] for q in eps(k, .0001)), default=0)} 日')
def show(k0, k1):
    rows = []
    for a, e, z, w, op in E[k0]:
        g = {k: N[k][e] / N[k][a] - 1 for k in N}; xx = {}
        for k in ('SP', 'X1'): r, ex = K[k][0][a + 1:e + 1], np.maximum(K[k][1][a:e], .02); xx[k] = (r / ex, ex, K[k][0][a + 1:e + 1])
        lo = {k: np.log1p(xx[k][2]).sum() for k in xx}; hs = {k: xx[k][0].clip(-.12, .12) for k in xx}; dE = ((xx['SP'][1] - xx['X1'][1]) * (hs['SP'] + hs['X1']) / 2).sum(); dH = ((hs['SP'] - hs['X1']) * (xx['SP'][1] + xx['X1'][1]) / 2).sum()
        c = contrib(k0, a, e); neg = np.sort(c[c < 0]); jt = np.nonzero((K['SP'][3][a:e + 1] > 0).any(0) & (K['X1'][3][a:e + 1] > 0).any(0))[0]
        rows.append(dict(a=ds[a], e=ds[e], z=ds[z], n=e - a, rec=z - e, w=w, other=g[k1], mk=g['大盤'], dE=dE, dH=dH, exS=xx['SP'][1].mean(), exX=xx['X1'][1].mean(), top5=neg[:5].sum() / w, nloss=len(neg), nall=(c != 0).sum(), joint=c[jt].sum() / w, vS=hv('SP', a), vX=hv('X1', a)))
        q = rows[-1]; print(f'  {q["a"].date()}→{q["e"].date()}（{q["n"]} 日；{q["rec"]} 日回前高{"，未回" if op else ""}）{k0} {P(w)}、{k1} {P(q["other"])}、大盤 {P(q["mk"])}；曝險 SP {q["exS"]:.0%}／X1 {q["exX"]:.0%}；SP−X1 曝險 {P(dE)}、持股 {P(dH)}；{k0} 最差 5 檔占 {q["top5"]:.0%}、賠錢 {q["nloss"]}／{q["nall"]} 檔、兩邊都有的股票占 {q["joint"]:.0%}')
    return pd.DataFrame(rows)
print('\n三、X1 ≥10% 的回撤段，SP 同期'); RX = show('X1', 'SP'); print('\n四、SP ≥10% 的回撤段，X1 同期'); RS = show('SP', 'X1')
print('\n五、彙總')
for n, R, ot in (('X1 回撤段', RX, 'SP'), ('SP 回撤段', RS, 'X1')):
    for sg, q in (('全部', R), ('≥15%', R[R.w <= -.15]), ('2007–15', R[R.a.dt.year <= 2015]), ('2016–24', R[R.a.dt.year >= 2016])):
        if len(q): print(f'  {n} {sg}（{len(q)} 段）：自己 {P(q.w.mean())}、{ot} {P(q.other.mean())}（{ot} 跌幅為自己的 {q.other.mean() / q.w.mean():.0%}；{ot} 沒跌 {int((q.other >= 0).sum())} 段）、大盤 {P(q.mk.mean())}；SP−X1 拆解 曝險 {P(q.dE.mean())}、持股 {P(q.dH.mean())}；最差 5 檔占 {q.top5.mean():.0%}；大盤跌不到自己一半的段 {int((q.mk > q.w / 2).sum())}')
print(f'  回撤起點持股的 60 日日波動中位：X1 段 SP {RX.vS.median():.2%}、X1 {RX.vX.median():.2%}；SP 段 SP {RS.vS.median():.2%}、X1 {RS.vX.median():.2%}')
print('\n六、下跌日'); 
for n, m in SG:
    q = m; print(f'  {n}：' + '；'.join(f'{k} 單日最差 {P(r[q].min())}、5 日最差 {P(pd.Series(np.log1p(r[q])).rolling(5).sum().min())}、日跌 >3% {(r[q] < -.03).mean():.1%}' for k, r in (('SP', a), ('X1', b), ('大盤', ix)))); z = ix[q] < -.02; print(f'    大盤單日跌 >2%（{z.sum()} 日）SP {P(a[q][z].mean(), 2)}、X1 {P(b[q][z].mean(), 2)}、大盤 {P(ix[q][z].mean(), 2)}；其後 20 日 ' + '、'.join(f'{k} {P(np.nanmean([np.prod(1 + r[q][i + 1:i + 21]) - 1 for i in np.nonzero(z)[0]]))}' for k, r in (('SP', a), ('X1', b), ('大盤', ix))))
print('\n七、換股後第幾天開始跌（回撤段內損失占比；自己的換股日）')
for k, S in (('SP', s), ('X1', x)):
    rd = np.array([t + 1 - i0 for t in S.rd if i0 <= t + 1 < T]); D = np.arange(T - i0) - rd[np.maximum(np.searchsorted(rd, np.arange(T - i0), side='right') - 1, 0)]; I = np.zeros(T - i0, bool)
    for q in E[k]: I[q[0] + 1:q[1] + 1] = True
    l = np.log1p(K[k][0]); print(f'  {k}：' + '、'.join(f'第 {u}～{v} 日 {l[I & (D >= u) & (D <= v)].sum() / l[I].sum():.0%}（占天數 {(I & (D >= u) & (D <= v)).sum() / I.sum():.0%}）' for u, v in ((0, 4), (5, 9), (10, 14), (15, 30))))
print('\n標準：①', ok[0][0] and ok[1][0], '②', ok[0][1] and ok[1][1]); pd.to_pickle(dict(DD={k: v for k, v in DD.items()}, ds=ds, RX=RX, RS=RS), '/tmp/o175.pkl')
