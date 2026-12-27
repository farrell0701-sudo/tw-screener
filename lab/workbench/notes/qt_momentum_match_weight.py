"""看過 resample_offsets 結果後才加的檢查（不列判準）：O-186 首日 +2.42 → 全部日 +1.21，是取樣起點還是加權方式造成？
同一批全部交易日（≥3 檔），比較：每天等權／每檔等權／依 1÷max(n,10)、1÷max(n,20) 的持股口徑（檔數少的日子只占部分資金）。"""
src = open('qt_momentum_match_offset.py', encoding='utf-8').read(); exec(src.split("D['per'] =")[0].split("; D['per']")[0] if "; D['per']" in src else src.split("g = D.groupby('k')")[0])
D['s'] = D.q - D.c; D['dL'] = (D.qL - D.cL) * 100; y = D.index.year.to_numpy(); ys = np.unique(y); yi = np.searchsorted(ys, y)
Wb = np.stack([np.bincount(rng.integers(0, len(ys), len(ys)), minlength=len(ys)) for _ in range(2000)])
for nm, w in (('每天等權', np.ones(len(D))), ('每檔等權', D.n.to_numpy(float)), ('持股口徑 min(n/10,1)', np.minimum(D.n / 10, 1).to_numpy()), ('持股口徑 min(n/20,1)', np.minimum(D.n / 20, 1).to_numpy())):
    for lab, v in (('平均差', D.s.to_numpy()), ('左尾差', D.dL.to_numpy())):
        N = np.bincount(yi, w * v, len(ys)); M_ = np.bincount(yi, w, len(ys)); b = (Wb @ N) / (Wb @ M_); a, z = y < 2016, y >= 2016
        off = [np.average(v[D.k == j], weights=w[(D.k == j).to_numpy()]) for j in range(1, 19)]
        print(f'{nm} {lab} {np.average(v, weights=w):+.2f}（{np.quantile(b,.025):+.2f}～{np.quantile(b,.975):+.2f}）前 {np.average(v[a], weights=w[a]):+.2f} 後 {np.average(v[z], weights=w[z]):+.2f}｜首日 {off[0]:+.2f}（排第 {sum(o > off[0] for o in off)+1 if lab=="平均差" else sum(o < off[0] for o in off)+1}）起點 {min(off):+.2f}～{max(off):+.2f}')
few = D[D.n < 10]; print('n<10 的日子', len(few), f'占 {len(few)/len(D):.0%} 日、{few.n.sum()/D.n.sum():.1%} 檔次', f'差 {few.s.mean():+.2f}', '年份分布', few.groupby(few.index.year).size().to_dict())
print('n<10 去掉 2009、2020', f"{few[~few.index.year.isin([2009, 2020])].s.mean():+.2f}")
