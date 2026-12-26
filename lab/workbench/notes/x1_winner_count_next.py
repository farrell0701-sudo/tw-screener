# 觀察 O-155：強檔數（上一期名單漲 ≥20% 的飆股數）和之後報酬有沒有關係（使用者提問）
# 事前寫定：
#   訊號在換股日 u 收盤已知：上一期名單（t 日定、t+1 開盤買）到 u 收盤漲 ≥+20% 的檔數 K 與比例 K/n；股池同口徑比例；新名單檔數 n(u)；營收池離高 ≤5% 比例（M-487 同類，對照）
#   目標：新名單 u+1 開盤 → 下次換股 v+1 開盤，扣 1.07%；另看減股池、含現金（1／max(n,10)）、下一期飆股比例、下一期 ≤−10% 的機率
#   「有關」＝高 1/3 − 低 1/3（各時期內分組）兩期都 ≥1.5 點（或都 ≤−1.5）、同號，且全期 95%（12 個月區塊抽樣）不含 0；同 M-440 門檻
#   控制：下一期報酬 ~ z(飆股比例) + z(本期名單平均報酬)
#   個股層：新名單中「上期就是飆股」vs 其他，同月相減；以及上期飆股但被換掉者之後如何
#   資料：全部代碼（X1 名單全部代碼已多次看過）、2005-01～賣出日 2024-11-24 以前；名單 ≥4 檔才算比例
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
from M494 import setup
d, B, X, dt, SUR, wb = setup(); U, R4, DH = np.asarray(B.get('U'), bool), np.asarray(B.get('R4M'), float), np.asarray(B.get('DHC250'), float); T = int(dt.searchsorted(pd.Timestamp('2024-11-24'), side='right'))
rd = [t for t in X.rd if dt[t] >= pd.Timestamp('2005-01-01')]; op = lambda i, s: np.where(X.OA[i, s] > 0, X.OA[i, s], X.Cf[i, s]); buy = lambda t, s: s[X.V[t + 1, s] & (X.OA[t + 1, s] > 0) & ~X.LU[t + 1, s] & ~X.OS[t + 1, s]]; rows, stk = [], []
for t, u, v in zip(rd, rd[1:], rd[2:]):
    if v + 1 >= T: continue
    a0, a1 = buy(t, np.nonzero(U[t])[0]), buy(u, np.nonzero(U[u])[0]); x0, x1 = buy(t, np.asarray(X.lists(t))), buy(u, np.asarray(X.lists(u)))
    g0, p0 = X.Cf[u, x0] / X.OA[t + 1, x0] - 1, X.Cf[u, a0] / X.OA[t + 1, a0] - 1; r1, q1 = op(v + 1, x1) / X.OA[u + 1, x1] - 1, op(v + 1, a1) / X.OA[u + 1, a1] - 1
    j = np.nonzero(U[u] & np.isfinite(R4[u]))[0]; P = j[R4[u, j] >= np.quantile(R4[u, j], .9)]
    q = dict(u=u, y=dt[u].year, n0=len(x0), K=(g0 >= .2).sum(), pool=(p0 >= .2).mean(), n1=len(x1), near=(DH[u, P] >= -.05).mean(), self0=g0.mean() if len(x0) else np.nan, next=r1.mean() - .0107 if len(x1) else np.nan, cash=(r1.mean() - .0107) * min(len(x1), 10) / 10 if len(x1) else 0., u1=q1.mean(), k1=(r1 >= .2).mean() if len(x1) >= 4 else np.nan)
    rows.append(q)
    if len(x1) >= 4: w0 = set(x0[g0 >= .2]); h0 = set(x0); stk.append(pd.DataFrame(dict(u=u, y=dt[u].year, j=x1, r=r1 - .0107, x=r1 - q1.mean(), g=['上期飆股' if s in w0 else '上期持有、非飆股' if s in h0 else '新進' for s in x1])))
    dr = np.array([s for s in x0[g0 >= .2] if s not in set(np.asarray(X.lists(u)))], int); dr = buy(u, dr) if len(dr) else dr
    if len(dr): rr = op(v + 1, dr) / X.OA[u + 1, dr] - 1; stk.append(pd.DataFrame(dict(u=u, y=dt[u].year, j=dr, r=rr - .0107, x=rr - q1.mean(), g='飆股但被換掉')))
F = pd.DataFrame(rows); F['share'] = np.where(F.n0 >= 4, F.K / F.n0.clip(lower=1), np.nan); F['ex'] = F.next + .0107 - F.u1; S = pd.concat(stk, ignore_index=True); rg = np.random.default_rng(155)
def blk(n, N=4000, L=12): s = rg.integers(0, n, (N, int(np.ceil(n / L)))); return ((s[:, :, None] + np.arange(L)) % n).reshape(N, -1)[:, :n]
def tri(F, c): return F.groupby(F.y > 2015)[c].transform(lambda v: pd.qcut(v.rank(method='first'), 3, labels=False))
def hl(F, c, y):
    G = F.dropna(subset=[c, y]).reset_index(drop=True); k = tri(G, c).to_numpy(); v = G[y].to_numpy(); I = blk(len(G)); f = lambda i: v[i][k[i] == 2].mean() - v[i][k[i] == 0].mean(); z = [f(i) for i in I]; e = G.y.to_numpy() > 2015; o = lambda m: v[m & (k == 2)].mean() - v[m & (k == 0)].mean()
    return [v[k == i].mean() for i in range(3)], f(np.arange(len(G))), np.percentile(z, [2.5, 97.5]), o(~e), o(e), len(G), pd.Series(G[c]).corr(G[y], method='spearman')
print(f'{len(F)} 期；飆股檔數平均 {F.K.mean():.1f}、比例 {np.nanmean(F.share):.1%}'); s = F.share.dropna(); print(f'飆股比例的延續性：本期 vs 下期 自相關 {F.share.corr(F.k1, method="spearman"):+.2f}；和本期名單報酬相關 {F.share.corr(F.self0, method="spearman"):+.2f}')
for y, nm in (('next', '下一期 X1 名單平均（扣成本）'), ('cash', '下一期 X1 含現金'), ('ex', '下一期 X1 − 股池'), ('u1', '下一期股池'), ('k1', '下一期飆股比例')):
    print('\n' + nm)
    for c, cn in (('K', '飆股檔數'), ('share', '飆股比例'), ('pool', '股池飆股比例'), ('n1', '新名單檔數'), ('near', '營收池貼高比例')):
        m, dd, ci, a, b, n, rho = hl(F, c, y); ok = np.sign(a) == np.sign(b) and min(abs(a), abs(b)) >= .015 and ci[0] * ci[1] > 0; print(f'  {cn}：少 {m[0] * 100:+.2f}／中 {m[1] * 100:+.2f}／多 {m[2] * 100:+.2f}｜多 − 少 {dd * 100:+.2f}（{ci[0] * 100:+.2f}～{ci[1] * 100:+.2f}）；{a * 100:+.2f}／{b * 100:+.2f}｜排名相關 {rho:+.2f}{"  ← 達標" if ok else ""}')
print('\n下一期 X1 ≤ −10% 的月份比例（依飆股比例 少／中／多）', end='：'); G = F.dropna(subset=['share', 'next']); k = tri(G, 'share'); print('／'.join(f'{(G.next[k == i] <= -.1).mean():.0%}' for i in range(3)))
print('分組：'); b = pd.cut(F.K, [-1, 0, 2, 5, 99], labels=['0', '1～2', '3～5', '≥6']); print(F.groupby(b, observed=True).agg(期數=('next', 'size'), 下期=('next', lambda v: v.mean() * 100), 中位=('next', lambda v: v.median() * 100), 下期股池=('u1', lambda v: v.mean() * 100), 超額=('ex', lambda v: v.mean() * 100), 新名單檔數=('n1', 'mean')).round(2).to_string())
Z = F.dropna(subset=['share', 'next', 'self0']); z = lambda v: (v - v.mean()) / v.std(); 
for nm, m in (('全期', Z.y > 0), ('2005–15', Z.y <= 2015), ('2016–24', Z.y > 2015)):
    A = np.column_stack([np.ones(m.sum()), z(Z.share[m]), z(Z.self0[m])]); yy = Z.next[m].to_numpy(); be, *_ = np.linalg.lstsq(A, yy, rcond=None); e = yy - A @ be; se = np.sqrt(np.diag(np.linalg.inv(A.T @ A) * (e @ e) / (len(yy) - 3))); print(f'控制 {nm}：飆股比例每 1 標準差 {be[1] * 100:+.2f}（t {be[1] / se[1]:+.1f}）、本期報酬 {be[2] * 100:+.2f}（t {be[2] / se[2]:+.1f}）')
print('\n個股層（新名單裡）'); M = S.pivot_table(index='u', columns='g', values='x', aggfunc='mean')
for g in ('上期飆股', '上期持有、非飆股', '新進', '飆股但被換掉'): q = S[S.g == g]; print(f'  {g}：{len(q)} 筆、下一期 {q.r.mean() * 100:+.2f}%、中位 {q.r.median() * 100:+.2f}%、贏股池 {q.x.mean() * 100:+.2f}（{q.x[q.y <= 2015].mean() * 100:+.2f}／{q.x[q.y > 2015].mean() * 100:+.2f}）、≤−10% {(q.r <= -.1).mean():.1%}、再漲 ≥20% {(q.r >= .1893).mean():.1%}')
v = (M['上期飆股'] - M[['上期持有、非飆股', '新進']].mean(axis=1)).dropna(); w = rg.choice(v, (4000, len(v))).mean(1); y = np.array([dt[i].year for i in v.index]); print(f'  上期飆股 − 其他（同月）{v.mean() * 100:+.2f}（{np.percentile(w, 2.5) * 100:+.2f}～{np.percentile(w, 97.5) * 100:+.2f}）；{v[y <= 2015].mean() * 100:+.2f}／{v[y > 2015].mean() * 100:+.2f}；{len(v)} 個月')
# 五、看完結果後補查（觀察，非事前）：「飆股但被換掉」同月和新名單比、奇偶、離高、每月檔數、去極端值
odd = np.asarray(d.parity) == 1; Q = S[S.g == '飆股但被換掉'].copy(); Q['odd'] = odd[Q.j]; Q['dh'] = DH[Q.u, Q.j]; base = S[S.g != '飆股但被換掉'].groupby('u').r.mean(); Q['v'] = Q.r - Q.u.map(base); Q = Q.dropna(subset=['v'])
def pm(q): v = q.groupby('u').v.mean(); w = rg.choice(v.to_numpy(), (4000, len(v))).mean(1); return f'{len(q)} 筆 {len(v)} 個月、每月平均差 {v.mean() * 100:+.2f}（{np.percentile(w, 2.5) * 100:+.2f}～{np.percentile(w, 97.5) * 100:+.2f}）、中位 {v.median() * 100:+.2f}、勝 {(v > 0).mean():.0%}'
print('\n五、飆股但被換掉 − 新名單平均（同月）'); print('  全部', pm(Q)); [print(f'  {n}', pm(Q[m])) for n, m in (('2005–15', Q.y <= 2015), ('2016–24', Q.y > 2015), ('奇數', Q.odd), ('偶數', ~Q.odd), ('仍離高 ≤5%', Q.dh >= -.05), ('離高 >5%', Q.dh < -.05))]; c = Q.groupby('u').v.mean().sort_values(); print(f'  去掉最好 5 個月 {c[:-5].mean() * 100:+.2f}；每年約 {len(Q) / 20:.0f} 筆；標準差 被換掉 {Q.r.std() * 100:.1f}% vs 名單 {S[S.g != "飆股但被換掉"].r.std() * 100:.1f}%')
