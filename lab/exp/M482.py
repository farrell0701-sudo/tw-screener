# M-482：X1 主候選新進股 隔日收盤進 vs 隔日開盤進（偶數確認）。判準見 registry_M.md M-482。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
from M469 import adj_ohlc
from M403 import nw
from M475 import block_ci

END = pd.Timestamp('2024-08-31')


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T = len(d)
    even = pd.Series(np.asarray(B.sid).astype(str)).str[-1].map(lambda c: c.isdigit() and int(c) % 2 == 0).to_numpy()
    OA, HA, LA, CC, _a, _b, _c = adj_ohlc(B); OAf = pd.DataFrame(OA).ffill().to_numpy()
    LU = np.asarray(B.get('LUL'), bool)
    raw_c = np.asarray(B.F['CA'], np.float64); HAraw = None
    # 收盤漲停鎖死：以還原收盤 = 還原最高 且 當日漲幅 ≥ 9.5%（2015-06 前 6.5%）近似
    pc = np.vstack([np.full((1, CC.shape[1]), np.nan), pd.DataFrame(CC).ffill().to_numpy()[:-1]])
    with np.errstate(all='ignore'):
        lim = np.where((d >= '2015-06-01')[:, None], 0.095, 0.065)
        LUC = (CC >= HA - 1e-9) & (CC / pc - 1 >= lim)
    DH = np.asarray(B.get('DHC250'), np.float64)
    xs = full.FullSim(engine.load_spec('x_dh5'), B); rd = [t for t in xs.rd if d[t] <= END]
    rows = []; prev = set()
    for a, t in enumerate(rd[:-1]):
        t1 = rd[a + 1]; cur = set(xs.lists(t))
        for j in cur:
            new = j not in prev
            if not even[j]: continue
            ex = OAf[t1 + 1, j]; o1, c1 = OA[t + 1, j], CC[t + 1, j]
            lo, lc = bool(LU[t + 1, j]) or not np.isfinite(o1), bool(LUC[t + 1, j]) or not np.isfinite(c1)
            rows.append(dict(t=d[t], new=new, lo=lo, lc=lc, ro=ex / o1 - 1 if not lo else np.nan, rc=ex / c1 - 1 if not lc else np.nan,
                             intr=c1 / o1 - 1 if np.isfinite(o1) and np.isfinite(c1) else np.nan, dh=DH[t, j]))
        prev = cur
    D = pd.DataFrame(rows); D['dl'] = D.rc - D.ro
    Nw = D[D.new]; P = Nw.dropna(subset=['dl'])
    def stat(X):
        m = X.groupby(X.t.dt.to_period('M')).dl.mean(); mu, t_ = nw(m.to_numpy(), 3); ci = block_ci(m.to_numpy())
        return mu, t_, ci, m
    mu, tt, ci, m = stat(P)
    seg = {s: stat(P[(P.t.dt.year <= 2015) if s == '2005–15' else (P.t.dt.year >= 2016)])[0] for s in ('2005–15', '2016–24')}
    q = P.dl.abs().quantile(0.99); P2 = P[P.dl.abs() <= q]; mu2, _, ci2, _ = stat(P2)
    luo, luc = Nw.lo.mean(), Nw.lc.mean()
    c1 = mu >= 0.0015 and ci[0] > 0; c2 = all(v > 0 for v in seg.values()); c3 = luc <= luo + 0.01; c4 = mu2 >= 0.0015 and ci2[0] > 0
    ok = c1 and c2 and c3 and c4
    L = [f'# M-482：X1 主候選新進股 隔日收盤進 vs 隔日開盤進（偶數 2005-01～2024-08；共同出場＝下次換股日隔日開盤）\n',
         f'**結論：{"確認通過" if ok else "不通過"}**（①{"✓" if c1 else "✗"}②{"✓" if c2 else "✗"}③{"✓" if c3 else "✗"}④{"✓" if c4 else "✗"}）\n',
         f'- 新進股 {len(Nw):,} 筆、配對 {len(P):,} 筆；r_開 {P.ro.mean():+.2%}、r_收 {P.rc.mean():+.2%}',
         f'- ① Δ 月平均 {mu:+.2%}（t {tt:.1f}，90% 區間 [{ci[0]:+.2%}，{ci[1]:+.2%}]）；門檻 ≥ +0.15 點且下界 > 0',
         f'- ② 2005–15 {seg["2005–15"]:+.2%}、2016–24 {seg["2016–24"]:+.2%}',
         f'- ③ 買不到：隔日開盤漲停 {luo:.1%}、隔日收盤漲停 {luc:.1%}',
         f'- ④ 去掉 |Δ| 前 1%（> {q:.1%}）：{mu2:+.2%}，區間 [{ci2[0]:+.2%}，{ci2[1]:+.2%}]',
         f'- Δ 分布：中位 {P.dl.median():+.2%}、四分位 {P.dl.quantile(.25):+.2%}～{P.dl.quantile(.75):+.2%}；隔日開盤→收盤平均 {P.intr.mean():+.2%}（中位 {P.intr.median():+.2%}）']
    yr = P.groupby(P.t.dt.year).dl.mean(); L += ['\n## 逐年 Δ', ' '.join(f'{y}: {v:+.2%}' for y, v in yr.items()), f'正的年份 {(yr > 0).sum()}／{len(yr)}']
    P = P.assign(g=pd.cut(P.dh, [-1, -0.03, -0.01, 1e-9, 1], labels=['−5%～−3%', '−3%～−1%', '−1%～0', '創新高']))
    L += ['\n## 依換股日距 250 日高', P.groupby('g', observed=True).agg(筆數=('dl', 'size'), Δ=('dl', 'mean'), 隔日盤中=('intr', 'mean')).to_markdown(floatfmt='.4f')]
    A = D.dropna(subset=['dl']); L.append(f'\n（只報）全部名單股含續抱：Δ {A.dl.mean():+.2%}，{len(A):,} 筆')
    return dict(summary='\n'.join(L) + '\n', headline=('確認通過' if ok else '不通過') + f'（Δ {mu:+.2%}，區間 [{ci[0]:+.2%}，{ci[1]:+.2%}]）', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
