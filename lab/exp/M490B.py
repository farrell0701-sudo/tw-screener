# M-490B：M-490 訊號能不能躲掉 X1 深回撤。判準見 registry_M.md M-490B。
import sys, copy, warnings
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('workbench', 'kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
from M490 import Half, S0, SPLIT, LAST, pp
warnings.filterwarnings('ignore'); COST = .0107


def stats(r):
    w = np.cumprod(1 + r); dd = (w / np.maximum(np.maximum.accumulate(w), 1) - 1).min(); g = w[-1] ** (252 / len(r)) - 1; return g, dd, g / -dd


def main():
    B = Base(); d = B.dates; T = len(d); PAR = pd.to_numeric(pd.Series(B.keys.astype(str)).str.extract(r'^(\d+)')[0], errors='coerce').fillna(0).astype(int).to_numpy() % 2
    U, V, DH, R4 = np.asarray(B.get('U'), bool), np.asarray(B.get('VALID'), bool), np.asarray(B.get('DHC250'), float), np.asarray(B.get('R4M'), float); NH = V & np.isfinite(DH) & (DH >= -.05)
    a0, a1, e0 = int(d.searchsorted(S0)), int(d.searchsorted(SPLIT)), int(d.searchsorted(LAST, 'right')); D = d[a0:e0]; n = len(D); c = a1 - a0; P = (slice(0, c), slice(c, n)); exm = np.arange(n) < c
    def signal(h):
        S = np.zeros(T)
        for t in range(T):
            j = np.nonzero(U[t] & np.isfinite(R4[t]) & ((PAR == h) if h is not None else True))[0]
            if len(j) > 25: q = j[(R4[t, j] >= np.quantile(R4[t, j], .9)) & V[t, j]]; S[t] = NH[t, q].sum() / len(q) if len(q) >= 10 else 0.
        L = pd.Series(S).rolling(250, min_periods=200).rank(pct=True).to_numpy(); x = np.r_[np.full(10, np.nan), S[10:] - S[:-10]]; return ((L >= .8) & (x <= 0))[a0:e0], ((L >= .8) & (x > 0))[a0:e0]
    def strat(h):
        s = copy.deepcopy(engine.load_spec('x_dh5'))
        if h is None: q = full.FullSim(s, B)
        else: s['weight']['min_n'] = 5; q = Half(s, B); q.par, q.PAR = h, PAR
        return pd.concat([q.path(p, 1000)[0] for p in range(20)], axis=1).fillna(0).mean(axis=1).reindex(d).fillna(0).to_numpy()[a0:e0]
    def out_mask(hd):                       # 第 i 日報酬要不要空手：某 HD 日 t 使 t+2～t+21 的日報酬為空手
        m = np.zeros(n, bool)
        for t in np.nonzero(hd)[0]: m[t + 2:t + 22] = True
        return m
    def over(r, m, cost=COST): z = np.where(m, 0., r); z[m & ~np.r_[False, m[:-1]]] -= cost; return z
    out = ['# M-490B：近高檔數「高檔減少」時停手，能不能躲掉 X1 深回撤\n', '@@']; TA, TB, TC, TD, ok = [], [], [], [], {}
    for nm, hs, ht in (('奇→偶', 1, 0), ('偶→奇', 0, 1), ('全部→X1 主候選', None, None)):
        hd, hu = signal(hs); r = strat(ht); w = np.cumprod(1 + r); m = out_mask(hd)
        mdd = np.array([w[i + 2:i + 62].min() / w[i + 1] - 1 if i + 62 <= n else np.nan for i in range(n)]); f20 = np.array([w[i + 21] / w[i + 1] - 1 if i + 21 < n else np.nan for i in range(n)]); fin = np.isfinite(mdd); Aok = []
        for k, v in (('2005–15', exm), ('2016–24', ~exm)):
            q = lambda s, th=-.15: np.mean(mdd[s & v & fin] <= th); al = np.ones(n, bool); Aok.append(q(hd) >= 1.3 * q(al))
            TA.append({'組': nm, '期間': k, 'HD 60日跌≥15%': f'{q(hd):.0%}', 'HU': f'{q(hu):.0%}', '全部': f'{q(al):.0%}', '倍數': f'{q(hd) / q(al):.2f}', 'HD 60日跌≥20%／全部': f'{q(hd, -.2):.0%}／{q(al, -.2):.0%}', 'HD 20日 ≤−10%／全部': f'{np.nanmean(f20[hd & v] <= -.1):.0%}／{np.nanmean(f20[v] <= -.1):.0%}', 'HD 20日 ≥+10%／全部': f'{np.nanmean(f20[hd & v] >= .1):.0%}／{np.nanmean(f20[v] >= .1):.0%}'})
        z, z0 = over(r, m), over(r, m, 0.); sh = [np.roll(m, k) for k in range(60, n - 60, 5)]; Bok = []
        for i, k in enumerate(('2005–15', '2016–24')):
            b, s, s0 = stats(r[P[i]]), stats(z[P[i]]), stats(z0[P[i]]); C = np.array([stats(over(r, x)[P[i]])[2] for x in sh]); rank = (C < s[2]).mean(); Bok.append(s[2] - b[2] >= .15 and rank >= .9); mm = m[P[i]]; rr = r[P[i]][mm]
            g = lambda x: f'{x[0]:.1%}／{x[1]:.1%}／{x[2]:.2f}'
            TB.append({'組': nm, '期間': k, '不停手（年化／回撤／Calmar）': g(b), '停手': g(s), '停手不扣成本': g(s0), 'ΔCalmar': f'{s[2] - b[2]:+.2f}', '勝過平移': f'{rank:.0%}', '空手時間': f'{mm.mean():.0%}', '停手次數': int((mm & ~np.r_[False, mm[:-1]]).sum()), '避開的跌': f'{np.minimum(rr, 0).sum() * 100:.0f} 點', '錯過的漲': f'{np.maximum(rr, 0).sum() * 100:.0f} 點'})
        # 最深回撤
        pk = np.maximum.accumulate(w); ep = []; i = 0
        while i < n:
            if w[i] < pk[i]:
                j = i
                while j < n and w[j] < pk[j]: j += 1
                lo = i + int(np.argmin(w[i:j])); ep.append((w[lo] / pk[i] - 1, i - 1, lo)); i = j
            else: i += 1
        ep = sorted(ep)[:10]; hit = lambda s: sum(s[max(p - 20, 0):p + 21].any() for _, p, _ in ep); base = np.mean([hit(np.roll(hd, k)) for k in range(60, n - 60)])
        TC.append(f'- {nm}：最深 10 次回撤，高點前後 20 日內出現訊號 {hit(hd)} 次（平移平均 {base:.1f} 次）'); ok[nm] = (all(Aok), all(Bok))
        for x, p, l in ep: k = slice(p + 1, l + 1); TD.append({'組': nm, '回撤': f'{x:.1%}', '高點': str(D[p].date()), '低點': str(D[l].date()), '高點前後有訊號': '有' if hd[max(p - 20, 0):p + 21].any() else '', '停手後同段報酬': f'{(np.prod(1 + z[k]) - 1):.1%}'})
    J = [all(ok[x][i] for x in ('奇→偶', '偶→奇')) for i in (0, 1)]; k = lambda z: '✓' if z else '✗'
    out[1] = f'- 判準 A 尾部：{k(J[0])}（奇→偶 {k(ok["奇→偶"][0])}、偶→奇 {k(ok["偶→奇"][0])}）\n- 判準 B 組合：{k(J[1])}（奇→偶 {k(ok["奇→偶"][1])}、偶→奇 {k(ok["偶→奇"][1])}）\n'
    out += ['## A 尾部\n', pd.DataFrame(TA).to_markdown(index=False), '\n## B 停手版\n', pd.DataFrame(TB).to_markdown(index=False), '\n## 深回撤與訊號\n', *TC, '', pd.DataFrame(TD).to_markdown(index=False)]
    return dict(summary='\n'.join(out) + '\n', n_variants=1, headline=f'尾部{k(J[0])} 停手改善 Calmar{k(J[1])}')


if __name__ == '__main__': print(main()['summary'])
