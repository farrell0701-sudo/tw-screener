# O-182：L-311B 修正後的回測數據彙整（使用者要求）——SP、X1 主候選、各半、大盤；名單日 A（10 日）與 B（和 X1 同一天）。只描述，不改規則、不判
# 口徑：全部代碼、扣成本、2007-01～2024-11-22、種子 1000 的 100 條路徑中位；逐筆統計用單一帳本（不略過）；保留集未看
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB / 'exp')); import L311 as Q, L311B as R
P = lambda v, k=1: f'{v * 100:+.{k}f}'; x = None
for z in ('A', 'B'):
    LX, AM, d, X0, dt = R.lists(z); s = Q.SP(Q.engine.load_spec('x_dh5'), X0.B); s.LX = LX; s.rd = sorted(LX); s.RD = set(s.rd); s.parity = np.asarray(d.parity); Q.SIM['SP' + z] = s; x = x or Q.full.FullSim(Q.engine.load_spec('x_dh5'), X0.B)
Q.SIM['X1'] = x; i0 = int(dt.searchsorted(pd.Timestamp(Q.START))); T = int(dt.searchsorted(pd.Timestamp(Q.END), side='right')); ds = dt[i0:T]; Y = np.asarray(ds.year); mo = np.asarray(ds.to_period('M').astype('int64')); tr = np.asarray(d.taiex_tr, float); ix = (tr[1:] / tr[:-1] - 1)[i0 - 1:T - 1]; SL = (.003, .005, .008)
def job(a): r = Q.one((a[0], None, 1000, a[1], a[2])); return r[0], r[1], r[2][:, 0].mean(), r[2][:, 1].mean()
J = [(k, p, sl) for k in ('SPA', 'SPB', 'X1') for sl in SL for p in range(100)]
with Pool(2) as po: Z = dict(zip(J, po.map(job, J, chunksize=5)))
A = {(k, sl): np.array([Z[k, p, sl][0] for p in range(100)]) for k in ('SPA', 'SPB', 'X1') for sl in SL}
for z in 'AB':
    for sl in SL: A['各半' + z, sl] = np.array([Q.mix(a, b, mo, 2 * sl + .0047) for a, b in zip(A['SP' + z, sl], A['X1', sl])])
A['大盤', .003] = ix[None]; K = ['SPA', '各半A', 'SPB', '各半B', 'X1', '大盤']; bm = np.array([np.prod(1 + ix[mo == m]) - 1 for m in np.unique(mo)]); bl = np.array([np.prod(1 + ix[Y == y]) - 1 for y in range(2007, 2025)])
def stat(r):
    n = np.cumprod(1 + r); pk = np.maximum.accumulate(np.r_[1, n])[1:]; dd = n / pk - 1; uw = 0; c = 0
    for v in dd < -1e-9: c = c + 1 if v else 0; uw = max(uw, c)
    m = np.array([np.prod(1 + r[mo == q]) - 1 for q in np.unique(mo)]); y = np.array([np.prod(1 + r[Y == q]) - 1 for q in range(2007, 2025)]); lm, lb = np.log1p(m), np.log1p(bm); r12 = np.convolve(lm, np.ones(12), 'valid'); b12 = np.convolve(lb, np.ones(12), 'valid'); neg = r[r < 0]
    return dict(年化=n[-1] ** (252 / len(r)) - 1, 最大回撤=dd.min(), 年波動=r.std() * 252 ** .5, 夏普=r.mean() / r.std() * 252 ** .5, 索提諾=r.mean() * 252 / (np.sqrt((np.minimum(r, 0) ** 2).mean()) * 252 ** .5), 月勝率=(m > 0).mean(), 最差月=m.min(), 最好月=m.max(), 最差單日=r.min(), 最久水下=uw, 跌逾10日比=(dd < -.1).mean(), 賺錢年=(y > 0).sum(), 滾動12月虧=(r12 < 0).mean(), 滾動12月輸大盤=(r12 < b12).mean(), 大盤漲月=m[bm > 0].mean(), 大盤跌月=m[bm <= 0].mean(), 大盤跌5月=m[bm <= -.05].mean(), beta=np.polyfit(bm, m, 1)[0])
M = {k: pd.DataFrame([stat(r) for r in A[k, .003]]).median() for k in K}; print(pd.DataFrame(M).round(3).to_string())
SG = (('2007–15', Y <= 2015), ('2016–20', (Y >= 2016) & (Y <= 2020)), ('2021–24', Y >= 2021), ('全期', Y > 0)); f3 = lambda v: '{:.1%}／{:.1%}／{:.2f}'.format(*v)
print('\n各段 年化／回撤／Calmar'); [print(f'  {k}：' + '、'.join(f'{n} {f3(np.median([Q.met(r[m])[:3] for r in A[k, .003]], 0))}' for n, m in SG)) for k in K]
print('\n滑價（全期）'); [print(f'  {k}：' + '、'.join(f'每邊 {sl:.1%} {f3(np.median([Q.met(r)[:3] for r in A[k, sl]], 0))}' for sl in SL)) for k in K[:-1]]
print('\n逐年'); YA = {k: np.array([np.median([np.prod(1 + r[Y == y]) - 1 for r in A[k, .003]]) for y in range(2007, 2025)]) for k in K}; [print(f'  {k}：' + ' '.join(f'{y % 100:02d}:{v * 100:+.0f}' for y, v in zip(range(2007, 2025), YA[k])) + (f'｜贏大盤 {(YA[k] > bl).sum()}／18、贏 X1 {(YA[k] > YA["X1"]).sum()}／18' if k != '大盤' else '')) for k in K]
print('\n急跌段'); [print(f'  {a}～{b}：' + '、'.join(f'{k} {np.median([np.prod(1 + r[(ds >= a) & (ds <= b)]) - 1 for r in A[k, .003]]):+.0%}' for k in K)) for a, b in Q.CRASH]
print('\n換手／檔數／曝險'); [print(f'  {k}：年換手 {np.mean([Z[k, p, .003][1] for p in range(100)]):.1f} 倍、平均 {np.mean([Z[k, p, .003][2] for p in range(100)]):.0f} 檔、投入 {np.mean([Z[k, p, .003][3] for p in range(100)]):.0%}') for k in ('SPA', 'SPB', 'X1')]
g = {k: pd.Series(np.expm1(np.log1p(A[k, .003]).mean(0)), ds) for k in K}; mm = pd.DataFrame({k: (1 + v).groupby(v.index.to_period('M')).prod() - 1 for k, v in g.items()}); print('\n相關 月／日：' + '、'.join(f'{a}–{b} {mm[a].corr(mm[b]):.2f}／{g[a].corr(g[b]):.2f}' for a, b in (('SPA', 'X1'), ('SPB', 'X1'), ('SPA', '大盤'), ('SPB', '大盤'), ('X1', '大盤'))))
def book(S):
    a = Q.full.Account(S, 1., 0., np.random.default_rng(0)); eq = {}
    for i in range(i0, T): a.step(i, i0); eq[dt[i]] = a.eqp
    st, o = {}, []
    for D, k, j, q, px, why in a.log:
        z = st.setdefault(j, dict(sh=0., out=0., inn=0., d0=D))
        if k == '買': z['sh'] += q; z['out'] += q * px / (1 - .00085)
        else:
            z['sh'] -= q; z['inn'] += q * px * (1 - .00085 - .003)
            if z['sh'] < 1e-9: o.append((z['inn'] / z['out'] - 1, z['inn'] - z['out'], dt.get_loc(D) - dt.get_loc(z['d0']))); st.pop(j)
    return pd.DataFrame(o, columns=['r', 'pl', 'n'])
print('\n逐筆（單一帳本，扣成本）')
for k in ('SPA', 'SPB', 'X1'): t = book(Q.SIM[k]); w, l = t.r[t.r > 0], t.r[t.r <= 0]; print(f'  {k}：{len(t)} 筆、平均抱 {t.n.mean():.0f} 日、勝率 {len(w) / len(t):.0%}、平均賺 {P(w.mean())} 賠 {P(l.mean())}、賺賠比 {w.mean() / -l.mean():.2f}、每筆 {P(t.r.mean())}（中位 {P(t.r.median())}）、≤−20% {(t.r <= -.2).mean():.1%}、≥+50% {(t.r >= .5).mean():.1%}')
print('\n容量（2021–24，部位÷20 日均額 第 99 百分位 10% 對應的單本上限）')
for k in ('SPA', 'SPB', 'X1'):
    S = Q.SIM[k]; L_ = [(a, S.lists(a)) for a in S.rd if 2021 <= dt[a].year and dt[a] <= pd.Timestamp(Q.END)]; v = np.concatenate([1 / max(len(c), 10) / AM[a, c] for a, c in L_ if len(c)]); v = v[np.isfinite(v)]; print(f'  {k}：約 {.10 / np.percentile(v, 99) / 1e4:,.0f} 萬')
