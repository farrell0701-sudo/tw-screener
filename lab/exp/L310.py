# L-310：X1 主候選——資金分兩半、每月輪流換股、各抱 2 個月。判準見 registry_L.md L-310。
import sys, types
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from L309 import Sim, Acc, engine, setup

END = '2024-12-31'; SEEDS = (1000, 2000, 3000); NP = 100; SIM = {}; SEG = (('全期', 2005, 2024), ('2005–15', 2005, 2015), ('2016–20', 2016, 2020), ('2021–24', 2021, 2024)); GP = {'全部': None, '偶數': 0, '奇數': 1}
CRASH = (('2008-05-20', '2008-10-28'), ('2020-01-20', '2020-03-23'), ('2021-04-29', '2021-05-17'), ('2021-12-30', '2022-10-25'), ('2024-07-11', '2024-12-31'))


def one(a):
    """K 份資金、各自逐日記帳；每年第一個換股日拉回等份（計移轉成本）。回傳日報酬、年換手、平均檔數（不重複）、曝險。"""
    par, K, sb, p, sl = a; s = SIM['s']; s.par, s.rule, s.MINN, s.SLIP = par, None, 10 if par is None else 5, sl; i0 = int(s.dates.searchsorted(pd.Timestamp('2005-01-01'))); T = int(s.dates.searchsorted(pd.Timestamp(END), side='right')); s0 = i0 + p % 20
    first = next(k for k, t in enumerate(s.rd) if t >= s0 - 1); R, tv, H = [], 0.0, []
    for k in range(K):
        s.RD = set(s.rd[first + k::K]); A = Acc(s, 1.0, s.SKIP, np.random.default_rng(sb + p if K == 1 else [sb + p, k])); r = np.zeros(T); m = np.zeros((T, 2)); held = {}
        for i in range(s0, T):
            r[i] = A.step(i, s0); q = A.log
            while held.get('n', 0) < len(q): z = q[held.get('n', 0)]; held['n'] = held.get('n', 0) + 1; tv += (z[3] * z[4] / A.eqp / K) if z[1] == '買' else 0
            m[i] = (A.sh > 0).sum(), 1 - A.cash / A.eqp
        R.append(r); H.append(m[i0:T])
    s.RD = set(s.rd); R = np.array(R); dt = s.dates; w = np.full(K, 1 / K); o = np.zeros(T); fy = set(); seen = set()
    for t in s.rd:
        if dt[t].year not in seen: seen.add(dt[t].year); fy.add(t + 1)
    for i in range(s0, T):
        c = 0.0
        if K > 1 and i in fy: x = w / w.sum(); c = np.abs(x - 1 / K).sum() / 2 * (2 * sl + .0017 + .003); w = np.full(K, w.sum() * (1 - c) / K)
        b = w.sum() / (1 - c); w = w * (1 + R[:, i]); o[i] = w.sum() / b - 1
    H = np.array(H); return o[i0:T], tv / ((T - s0) / 252), H[:, :, 0].sum(0).mean(), H[:, :, 1].mean()


def met(r): n = np.concatenate([[1], np.cumprod(1 + r)]); d = (n / np.maximum.accumulate(n) - 1).min(); a = n[-1] ** (252 / len(r)) - 1; return a, d, a / -d, r.mean() / r.std() * 252 ** .5


def main(np_=NP):
    d, B, X0, dt, SUR, wb = setup(); s = Sim(engine.load_spec('x_dh5'), B); s.dt, s.SUR, s.LC = dt, SUR, {}; s.parity = np.asarray(d.parity); SIM['s'] = s; sl0 = s.SLIP; assert abs(sl0 - .003) < 1e-9
    assert np.allclose(X0.path(3, 1000, end=END)[0].to_numpy(), one((None, 1, 1000, 3, sl0))[0]), '現行版與原引擎不同'
    J = [(g, K, sb, p, sl0) for g, ks in ((None, (1, 2, 3)), (0, (1, 2)), (1, (1, 2))) for K in ks for sb in SEEDS for p in range(np_)] + [(None, K, 1000, p, .005) for K in (1, 2) for p in range(np_)]
    sys.modules.setdefault(__name__, types.ModuleType(__name__)).one = one
    with Pool(2) as po: Z = dict(zip(J, po.imap(one, J, chunksize=4)))
    i0 = int(dt.searchsorted(pd.Timestamp('2005-01-01'))); ds = dt[i0:int(dt.searchsorted(pd.Timestamp(END), side='right'))]; Y = np.asarray(ds.year); mo = np.unique(np.asarray(ds.to_period('M').astype('int64')), return_inverse=True)[1]
    P = lambda g, K, sbs=SEEDS, sl=sl0: np.array([Z[g, K, sb, p, sl][0] for sb in sbs for p in range(np_)]); ex = lambda g, K, c: np.mean([Z[g, K, sb, p, sl0][c] for sb in SEEDS for p in range(np_)]); med = lambda X, a, b: np.median([met(r) for r in X[:, (Y >= a) & (Y <= b)]], 0)
    w5 = lambda X: np.median([np.sort(np.bincount(mo, np.log1p(r)))[:12].mean() for r in X]); w5p = lambda X: np.expm1(w5(X)); M, R5, OUT = {}, {}, []
    for g, par in GP.items():
        ks = (1, 2, 3) if par is None else (1, 2); OUT += [f'\n## {g}（年化／最大回撤／Calmar，300 路徑中位）', '| 版本 | ' + ' | '.join(n for n, *_ in SEG) + ' | 夏普 | 最差 5% 月 | 年換手 | 檔數 | 曝險 |', '|' + '---|' * 10]
        for K in ks: X = P(par, K); M[g, K] = {n: med(X, a, b) for n, a, b in SEG}; R5[g, K] = w5p(X); OUT.append(f'| {K} 個月{"（現行）" if K == 1 else ""} | ' + ' | '.join('{:+.1%}／{:.1%}／{:.2f}'.format(*M[g, K][n][:3]) for n, *_ in SEG) + f' | {M[g, K]["全期"][3]:.2f} | {R5[g, K]:.2%} | {ex(par, K, 1):.1f} 倍 | {ex(par, K, 2):.0f} | {ex(par, K, 3):.0%} |')
    dC = lambda g, K, n: M[g, K][n][2] - M[g, 1][n][2]; tv = {(g, K): ex(GP[g], K, 1) for g, K in M}; cut = lambda g: 1 - tv[g, 2] / tv[g, 1]; ck = lambda z: '✓' if z else '✗'; D = lambda n: M['全部', 2][n][1] - M['全部', 1][n][1]
    c1 = dC('全部', 2, '全期') >= -.05 and all(dC('全部', 2, n) >= -.15 for n, *_ in SEG[1:]); c2 = D('全期') >= -.03 and D('2005–15') >= -.03 and R5['全部', 2] >= R5['全部', 1]; c3 = cut('全部') >= .3; c4 = dC('偶數', 2, '全期') >= -.15 and cut('偶數') >= .3; c5 = dC('全部', 3, '全期') >= -.15; ok = c1 and c2 and c3 and c4 and c5
    h = [f'# L-310：X1 資金分兩半、各抱 2 個月（目的：不變差、降換手）\n\n**{"通過 → 列降換手備案（不取代現行）" if ok else "不通過"}**\n', f'1. 全部代碼 ΔCalmar 全期 {dC("全部", 2, "全期"):+.2f}（≥ −0.05）、' + '、'.join(f'{n} {dC("全部", 2, n):+.2f}' for n, *_ in SEG[1:]) + f'（各 ≥ −0.15）{ck(c1)}', f'2. 回撤差 全期 {D("全期") * 100:+.1f} 點、2005–15 {D("2005–15") * 100:+.1f} 點（≥ −3）；最差 5% 月 {R5["全部", 1]:.2%} → {R5["全部", 2]:.2%} {ck(c2)}', f'3. 年換手 {tv["全部", 1]:.1f} → {tv["全部", 2]:.1f} 倍（−{cut("全部"):.0%}，≥ 30%）{ck(c3)}', f'4. 偶數 ΔCalmar 全期 {dC("偶數", 2, "全期"):+.2f}（≥ −0.15）、換手 −{cut("偶數"):.0%} {ck(c4)}', f'5. 高原：3 個月版 全期 ΔCalmar {dC("全部", 3, "全期"):+.2f}（≥ −0.15）{ck(c5)}']
    a, b = P(None, 1), P(None, 2); la, lb = np.log1p(a).mean(0), np.log1p(b).mean(0); dy = np.array([(lb - la)[Y == y].sum() for y in range(2005, 2025)]); rg = np.random.default_rng(1); z = rg.choice(dy, (5000, 20)).mean(1); OUT += ['\n## 其他必報（不影響判定）', '- 三組種子 ΔCalmar（全部、全期）：' + '／'.join(f'{med(P(None, 2, (sb,)), 2005, 2024)[2] - med(P(None, 1, (sb,)), 2005, 2024)[2]:+.2f}' for sb in SEEDS), f'- 每年差（2 個月 − 現行，對數）平均 {dy.mean():+.2%}（{np.percentile(z, 2.5):+.2%}～{np.percentile(z, 97.5):+.2%}）、{(dy > 0).sum()}／20 年勝；逐年 ' + '、'.join(f'{y} {v * 100:+.0f}' for y, v in zip(range(2005, 2025), dy))]
    x1, x2 = med(P(None, 1, (1000,), .005), 2005, 2024), med(P(None, 2, (1000,), .005), 2005, 2024); OUT.append(f'- 滑價每邊 0.5%（種子 1000）：現行 {x1[0]:+.1%}／{x1[1]:.1%}／{x1[2]:.2f}、2 個月 {x2[0]:+.1%}／{x2[1]:.1%}／{x2[2]:.2f}'); OUT.append('- 急跌段（路徑中位累計）：' + '；'.join(f'{u}～{v} 現行 {np.median(np.prod(1 + a[:, (ds >= u) & (ds <= v)], 1) - 1):+.0%}、2 個月 {np.median(np.prod(1 + b[:, (ds >= u) & (ds <= v)], 1) - 1):+.0%}' for u, v in CRASH)); OUT.append('- 只看路徑配對：2 個月 Calmar 較高的路徑占 ' + f'{np.mean([met(q)[2] > met(p_)[2] for p_, q in zip(a, b)]):.0%}')
    return dict(summary='\n'.join(h + OUT) + '\n', n_variants=2, headline=f'{"通過（降換手備案）" if ok else "不通過"}：全期 Calmar {M["全部", 1]["全期"][2]:.2f}→{M["全部", 2]["全期"][2]:.2f}，換手 {tv["全部", 1]:.1f}→{tv["全部", 2]:.1f} 倍')


if __name__ == '__main__': print(main(int(sys.argv[1]) if len(sys.argv) > 1 else NP)['summary'])
