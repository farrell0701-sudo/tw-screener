# O-176 第二輪（看過圖後的查證，非事前標準）：①集中程度 ②落點是「近高」還是「SP」造成 ③同一格 SP vs X1 ④價差 0～5% 那排是不是真的弱（同日比、兩期、換算每單位波動）⑤SP 全部在股池差的格子
from pathlib import Path
src = (Path(__file__).resolve().parent / 'sp_coords.py').read_text(encoding='utf-8'); exec(src[:src.index("Q = pd.concat(o, ignore_index=True)")])
for i in allm:
    a = A2[i]
    if dt[a].year < 2007 or dt[a].year in (2013, 2014) or a + 51 >= LAST: continue
    u, p = pl(a); add('股池 近高', a, u[DH[a, u] >= -.05], p)
exec(src[src.index("Q = pd.concat(o, ignore_index=True)"):src.index("cell = Q[Q.g")]); cell = Q[Q.g == '股池'].groupby(['late', 'si', 'ai']).agg(loc=('e', 'mean')).reset_index(); Q = Q.merge(cell, on=['late', 'si', 'ai'], how='left'); N_ = Q[Q.g == '股池 近高'].groupby(['late', 'si', 'ai']).e.mean().rename('locn').reset_index(); Q = Q.merge(N_, on=['late', 'si', 'ai'], how='left')
A = {g: q for g, q in Q.groupby('g')}; Z = {'左下（V1～V2、價差 0～20%）': lambda q: (q.ai <= 1) & q.si.between(2, 4), '右上（V4～V5、價差 ≥20%）': lambda q: (q.ai >= 3) & (q.si >= 5), '價差 <0': lambda q: q.si <= 1, '高波動 V4～V5': lambda q: q.ai >= 3}
print('①②占比'); [print(f'  {n}：' + '、'.join(f'{g} {f(A[g]).mean():.0%}' for g in ('SP 全部', 'SP 近高（L-311）', '股池 近高', 'X1 主候選', '股池'))) for n, f in Z.items()]; print('  中位（價差／ATR）：' + '、'.join(f'{g} {A[g].sp.median():+.1f}／{A[g]["at"].median():.2f}' for g in A))
q = A['SP 近高（L-311）']; print('  SP 近高 格內增量，對照改用「股池近高」同格：', bs(q.e - q.locn, q.y))
print('③同一格 SP 近高 − X1（兩邊各 ≥30 筆，依 SP 筆數加權）'); a, b = (A[g].groupby(['si', 'ai']).agg(n=('e', 'size'), e=('e', 'mean'), l=('r', lambda v: (v <= -.2).mean())) for g in ('SP 近高（L-311）', 'X1 主候選')); m = a.join(b, rsuffix='x', how='inner'); m = m[(m.n >= 30) & (m.nx >= 30)]; print(f'  {len(m)} 格；報酬 SP {P(np.average(m.e, weights=m.n))}、X1 {P(np.average(m.ex, weights=m.n))}；左尾 SP {np.average(m.l, weights=m.n):.1%}、X1 {np.average(m.lx, weights=m.n):.1%}；SP 較好 {(m.e > m.ex).sum()} 格')
print('④價差 <5% vs ≥5%')
for g in ('SP 近高（L-311）', '股池 近高', 'X1 主候選', 'SP 全部'):
    q = A[g]; lo = q.sp < 5; v = (q[lo].groupby('t').e.mean() - q[~lo].groupby('t').e.mean()).dropna(); ir = lambda w: w.e.mean() / w.e.std(); print(f'  {g}：<5% 占 {lo.mean():.0%} 贏股池 {bs(q.e[lo], q.y[lo])}、≥5% {bs(q.e[~lo], q.y[~lo])}；同日差 {bs(v, dt[v.index].year)}（{len(v)} 月）；左尾 {(q.r[lo] <= -.2).mean():.1%} vs {(q.r[~lo] <= -.2).mean():.1%}；平均÷標準差 {ir(q[lo]):.2f} vs {ir(q[~lo]):.2f}')
q = A['SP 近高（L-311）']; l1 = q[(q.ai <= 1)]; lo = l1.sp < 5; v = (l1[lo].groupby('t').e.mean() - l1[~lo].groupby('t').e.mean()).dropna(); print('  只看低波動 V1～V2：同日差', bs(v, dt[v.index].year), f'（{len(v)} 月、{lo.sum()} 筆）'); mo = q.assign(lo=q.sp < 5).groupby('lo').dh.median(); print('  離高中位', {('<5%' if k else '≥5%'): P(x) for k, x in mo.items()})
print('⑤SP 全部在價差 <0（股池最差區）：', bs(A['SP 全部'].e[A['SP 全部'].sp < 0], A['SP 全部'].y[A['SP 全部'].sp < 0]), '；股池同區', bs(A['股池'].e[A['股池'].sp < 0], A['股池'].y[A['股池'].sp < 0]), '；格內增量 價差 <0', *[bs((w := A['SP 全部'][A['SP 全部'].sp < 0]).e - w['loc'], w.y)], '、價差 ≥0', *[bs((w := A['SP 全部'][A['SP 全部'].sp >= 0]).e - w['loc'], w.y)])
print('⑥V5（>4.26%）：' + '；'.join(f'{g} {bs(A[g].e[A[g].ai == 4], A[g].y[A[g].ai == 4])}、左尾 {(A[g].r[A[g].ai == 4] <= -.2).mean():.1%}（{(A[g].ai == 4).sum()} 筆）' for g in ('SP 全部', 'SP 近高（L-311）', 'X1 主候選', '股池')))
