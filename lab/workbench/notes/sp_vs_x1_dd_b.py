# O-175 第二輪（看過第一輪後的查證，非事前標準）：①中立時段＝大盤 ≥10% 回撤段 ②換股後前 5 日虧損集中是不是成本／少數事件 ③反彈速度 ④跌的部分有多少是大盤帶的 ⑤各半
from pathlib import Path
src = (Path(__file__).resolve().parent / 'sp_vs_x1_dd.py').read_text(encoding='utf-8'); exec(src[:src.index("print('\\n三、X1 ≥10%")])
import io
print('\n==== 第二輪 ====\n①大盤 ≥10% 回撤段'); W = []
for q0, q1, z, w, op in E['大盤']: g = {k: N[k][q1] / N[k][q0] - 1 for k in N}; m = {k: (lambda n: (n / np.maximum.accumulate(n) - 1).min())(N[k][q0:q1 + 1]) for k in N}; r = {k: N[k][min(q1 + 60, len(ds) - 1)] / N[k][q1] - 1 for k in N}; W.append([g['大盤'], g['SP'], g['X1'], m['SP'], m['X1'], r['大盤'], r['SP'], r['X1'], Y[q0]]); print(f'  {ds[q0].date()}→{ds[q1].date()}（{q1 - q0} 日）：大盤 {P(g["大盤"])}、SP {P(g["SP"])}、X1 {P(g["X1"])}；段內最深 SP {P(m["SP"])}、X1 {P(m["X1"])}；曝險 SP {K["SP"][1][q0:q1].mean():.0%}、X1 {K["X1"][1][q0:q1].mean():.0%}；低點後 60 日 大盤 {P(r["大盤"])}、SP {P(r["SP"])}、X1 {P(r["X1"])}')
W = np.array(W); [print(f'  平均 {n}（{int(m.sum())} 段）：大盤 {P(W[m, 0].mean())}、SP {P(W[m, 1].mean())}、X1 {P(W[m, 2].mean())}；段內最深 SP {P(W[m, 3].mean())}、X1 {P(W[m, 4].mean())}（SP 較淺 {int((W[m, 3] > W[m, 4]).sum())} 段）；低點後 60 日 {P(W[m, 5].mean())}、{P(W[m, 6].mean())}、{P(W[m, 7].mean())}') for n, m in (('全部', W[:, 0] < 0), ('2007–15', W[:, 8] <= 2015), ('2016–24', W[:, 8] >= 2016))]
print('②換股後前 5 日')
def gross(S): o = (S.SLIP, S.FEE, S.TAX); S.SLIP = S.FEE = S.TAX = 0.; r = book(S)[0]; S.SLIP, S.FEE, S.TAX = o; return r
for k, S in (('SP', s), ('X1', x)):
    rd = np.array([t + 1 - i0 for t in S.rd if i0 <= t + 1 < T]); D = np.arange(T - i0) - rd[np.maximum(np.searchsorted(rd, np.arange(T - i0), side='right') - 1, 0)]; g = np.log1p(gross(S)); l = np.log1p(K[k][0]); mk = np.log1p(ix); f = D <= 4
    for n, es in (('全部', E[k]), ('去掉最深 3 段', sorted(E[k], key=lambda q: q[3])[3:])):
        I = np.zeros(T - i0, bool)
        for q in es: I[q[0] + 1:q[1] + 1] = True
        print(f'  {k} {n}（{len(es)} 段）：前 5 日占虧損 扣成本 {l[I & f].sum() / l[I].sum():.0%}、不扣成本 {g[I & f].sum() / g[I].sum():.0%}；同一批日子大盤虧損 {mk[I & f].sum() / mk[I].sum():.0%}；占天數 {(I & f).sum() / I.sum():.0%}')
    print(f'    所有日子 不扣成本每日平均（基點）：前 5 日 {g[f].mean() * 1e4:+.1f}、其餘 {g[~f].mean() * 1e4:+.1f}；大盤 {mk[f].mean() * 1e4:+.1f}、{mk[~f].mean() * 1e4:+.1f}；分段前 5 日 ' + '、'.join(f'{n} {g[f & m].mean() * 1e4:+.1f}（大盤 {mk[f & m].mean() * 1e4:+.1f}）' for n, m in SG[:2]))
    sh = [(sum(g[(np.arange(len(D)) > q[0]) & (np.arange(len(D)) <= q[1]) & f]), sum(g[q[0] + 1:q[1] + 1]), ds[q[0]].date()) for q in E[k]]; print('    各段前 5 日占比：' + '、'.join(f'{c} {u / v:.0%}' for u, v, c in sh))
print('③反彈（低點後 20／60／120 日，自己的 ≥10% 段）')
for k in ('SP', 'X1'): print(f'  {k}：' + '、'.join(f'{h} 日 {P(np.mean([N[k][min(q[1] + h, len(ds) - 1)] / N[k][q[1]] - 1 for q in E[k]]))}（大盤 {P(np.mean([N["大盤"][min(q[1] + h, len(ds) - 1)] / N["大盤"][q[1]] - 1 for q in E[k]]))}）' for h in (20, 60, 120)) + f'；60 日收復跌幅的中位比例 {np.median([(N[k][min(q[1] + 60, len(ds) - 1)] - N[k][q[1]]) / (N[k][q[0]] - N[k][q[1]]) for q in E[k]]):.0%}；水下 >250 日的段 {sum(q[2] - q[0] > 250 for q in E[k])}；深度 10～20% 者低到前高中位 {np.median([q[2] - q[1] for q in E[k] if q[3] > -.2]):.0f} 日（{sum(q[3] > -.2 for q in E[k])} 段）')
print('④大盤帶的部分（beta × 大盤，beta＝該日前 120 日日報酬回歸，算到 0～1.5）')
def beta(r): u, v = pd.Series(r), pd.Series(ix); return (u.rolling(120, min_periods=60).cov(v) / v.rolling(120, min_periods=60).var()).shift(1).clip(0, 1.5).fillna(.7).to_numpy()
for k in ('SP', 'X1'):
    be = beta(K[k][0]); o = [((be[q[0] + 1:q[1] + 1] * ix[q[0] + 1:q[1] + 1]).sum(), K[k][0][q[0] + 1:q[1] + 1].sum(), Y[q[0]]) for q in E[k]]; o = np.array(o); print(f'  {k}：' + '、'.join(f'{n} 大盤 {P(o[m, 0].mean())}＋自己 {P((o[m, 1] - o[m, 0]).mean())}＝{P(o[m, 1].mean())}（大盤占 {o[m, 0].sum() / o[m, 1].sum():.0%}）' for n, m in (('全部', o[:, 2] > 0), ('2007–15', o[:, 2] <= 2015), ('2016–24', o[:, 2] >= 2016))) + f'；平均 beta 2007–15 {be[Y <= 2015].mean():.2f}、2016–24 {be[Y >= 2016].mean():.2f}')
print('⑤各半'); mo = np.asarray(ds.to_period('M').astype('int64')); H = np.array([Q.mix(u, v, mo, .0107) for u, v in zip(A['SP'], A['X1'])])
for n, m in SG: h, u, v = (np.median([mdd(r[m]) for r in q]) for q in (H, A['SP'], A['X1'])); print(f'  {n}：SP {P(u)}、X1 {P(v)}、各半 {P(h)}（兩者平均 {P((u + v) / 2)} → 分散省 {P(h - (u + v) / 2)} 點）')
c = pd.DataFrame({'SP': K['SP'][0], 'X1': K['X1'][0]}, ds); mk = pd.Series(ix, ds); print('  日相關 ' + '、'.join(f'{n} {c[m].corr().iloc[0, 1]:.2f}' for n, m in SG) + f'；大盤跌 >2% 的日子 {c[mk < -.02].corr().iloc[0, 1]:.2f}；X1 日跌 >3% 時 SP 也跌 >1.5% {(c.SP < -.015)[c.X1 < -.03].mean():.0%}（平常 {(c.SP < -.015).mean():.0%}）')
q = pd.DataFrame(DD, ds).groupby(ds.to_period('Q')).min(); print([str(v) for v in q.index]); print({k: [round(float(v) * 100, 1) for v in q[k]] for k in q})
