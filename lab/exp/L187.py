# L-187：品質成長股長抱策略（A_k 股池 × 營收排序，最多 20 檔）。L-109 第一關，5 個變體。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E
from M298 import load_fin, snapshot

START, END = pd.Timestamp('2008-05-12'), pd.Timestamp('2026-11-13')
SEEDS = (1000, 2000, 3000); NP = 100; SLOTS = 20; SKIP = 0.2
SEGS = {'2008-05～15': ('2008-05-12', '2015-12-31'), '2016～24': ('2016-01-01', '2024-12-31'), '2025～26.11（一致性）': ('2025-01-01', '2026-11-13')}
VARS = {'V1 主版本（長抱）': ('hold', 0.4), 'V2 每月換股': ('monthly', 0.4), 'V3 長抱＋趨勢出場': ('trend', 0.4), 'V4 k=30%': ('hold', 0.3), 'V5 k=50%': ('hold', 0.5)}


class Ctx:
    def __init__(self, slip=0.0015):
        B = Base(); self.B = B; S = engine.load_spec('x_dh5'); fs = full.FullSim(S, B)
        self.d = pd.DatetimeIndex(B.dates); self.T = len(self.d); self.N = B.N
        self.V, self.OA, self.Cf, self.CA, self.LV, self.LU, self.LD, self.OS = fs.V, fs.OA, fs.Cf, fs.CA, fs.LASTV, fs.LU, fs.LD, fs.OS
        self.FEE, self.TAX, self.SLIP = 0.00085, 0.003, slip
        U = fs.U; R4 = np.asarray(B.get('R4M'), np.float64); self.TLD = np.asarray(B.get('TLD'), np.float64)
        keys = np.asarray(B.keys); sid = np.asarray(B.sid).astype(str)
        ind = np.array([str(x) if isinstance(x, str) else '' for x in B.P['meta']['industry'].tolist()])
        fin_ex = np.array([s[:2] in ('28', '58') or s == '6005' or (s.isdigit() and 6015 <= int(s) <= 6026) or ('金融' in i) for s, i in zip(sid, ind)])
        p = load_fin(); kix = {k: j for j, k in enumerate(keys)}
        self.RD = [i for i in sorted(fs.rd) if START <= self.d[i] <= END]; self.RDs = set(self.RD)
        self.pool = {k: {} for k in (0.3, 0.4, 0.5)}; self.rank = {k: {} for k in (0.3, 0.4, 0.5)}
        for i in self.RD:
            q = snapshot(p, self.d[i]); jj = q.index.map(kix); ok = ~pd.isna(jj); q = q[ok]; jj = np.asarray(jj[ok], int)
            base = U[i, jj] & ~fin_ex[jj] & (q.np8.to_numpy() == 8); gm = q.gm.to_numpy()
            for k in self.pool:
                m = jj[base & (gm >= k)]; self.pool[k][i] = set(m.tolist())
                r = R4[i, m]; o = np.argsort(-np.nan_to_num(r, nan=-1e9), kind='stable'); self.rank[k][i] = m[o][np.isfinite(r[o])]
        wk = self.d.to_period('W'); wl = pd.Series(np.arange(self.T), index=wk).groupby(level=0).max().to_numpy()
        self.wend = set(wl.tolist()); self.wprev = {b: a for a, b in zip(wl[:-1], wl[1:])}


def path(C, mode, k, p, seed):
    rng = np.random.default_rng(seed + p); d = C.d
    i0 = int(d.searchsorted(START)) + p % 20; T = int(d.searchsorted(END, side='right'))
    sh = np.zeros(C.N); cash = 1.0; eqp = 1.0; ps = set(); pb = {}; ret = np.zeros(T); nbuy = 0; nh = []; cr = []
    for i in range(i0, T):
        held = sh > 0
        for j in np.nonzero(held & (i > C.LV))[0]:
            cash += sh[j] * C.Cf[C.LV[j], j] * (1 - C.SLIP) * (1 - C.FEE - C.TAX); sh[j] = 0; ps.discard(j); pb.pop(j, None)
        for j in list(ps):
            if C.V[i, j] and not C.LD[i, j] and (C.OA[i, j] > 0 or C.OS[i, j]):
                px = (C.CA[i, j] if (C.OS[i, j] or not C.OA[i, j] > 0) else C.OA[i, j]) * (1 - C.SLIP)
                cash += sh[j] * px * (1 - C.FEE - C.TAX); sh[j] = 0; ps.discard(j)
        for j in list(pb):
            if C.V[i, j] and C.OA[i, j] > 0 and not C.LU[i, j] and not C.OS[i, j]:
                a = min(pb.pop(j), cash)
                if a > 0: sh[j] += a / (C.OA[i, j] * (1 + C.SLIP) * (1 + C.FEE)); cash -= a; nbuy += 1
        eq = cash + float((sh * C.Cf[i]).sum()); ret[i] = eq / eqp - 1 if i > i0 else 0.0; eqp = eq
        nh.append(int((sh > 0).sum())); cr.append(cash / eq if eq > 0 else 1)
        # 收盤後決定次日的單
        if mode == 'trend' and i in C.wend and i in C.wprev:
            a = C.wprev[i]
            for j in np.nonzero(sh > 0)[0]:
                if C.TLD[a, j] > 0 and not C.TLD[i, j] > 0: ps.add(j)
        if i in C.RDs:
            pb.clear(); P = C.pool[k][i]; R = C.rank[k][i]; R = R[rng.random(len(R)) >= SKIP]
            hold = set(np.nonzero(sh > 0)[0].tolist()) - ps
            if mode == 'monthly':
                tgt = set(R[:SLOTS].tolist())
                for j in hold - tgt: ps.add(j)
                for j in R[:SLOTS]:
                    if j not in hold: pb[j] = eq / SLOTS
            else:
                for j in list(hold):
                    if j not in P: ps.add(j); hold.discard(j)
                free = SLOTS - len(hold)
                for j in R:
                    if free <= 0: break
                    if j in hold or j in ps: continue
                    pb[j] = eq / SLOTS; free -= 1
    s = pd.Series(ret[i0:T], index=d[i0:T])
    return s, nbuy, np.mean(nh), np.mean(cr)


def main():
    C = Ctx(); B = C.B; d = C.d
    trp = pd.Series(np.asarray(B.get('TAIEX_TR_RET'), np.float64), index=d)
    res = {}; seedc = {}
    for nm, (mode, k) in VARS.items():
        P = []; info = []; per_seed = {s: [] for s in SEGS}
        for sb in SEEDS:
            tmp = {s: [] for s in SEGS}
            for pp in range(NP):
                s, nb, h, c = path(C, mode, k, pp, sb); P.append(s); info.append((nb, h, c))
                for sg, (lo, hi) in SEGS.items(): tmp[sg].append(E.met(s.loc[lo:hi])[2])
            for sg in SEGS: per_seed[sg].append(np.nanmedian(tmp[sg]))
        rows = {}
        for sg, (lo, hi) in SEGS.items():
            M = np.array([E.met(x.loc[lo:hi]) for x in P]); tr = E.met(trp.loc[lo:hi])[0]
            rows[sg] = dict(年化=np.nanmedian(M[:, 0]), 回撤=np.nanmedian(M[:, 1]), Calmar=np.nanmedian(M[:, 2]), 指數=tr, 超額=np.nanmedian(M[:, 0]) - tr)
        inf = np.median(np.array(info), 0)
        res[nm] = dict(seg=rows, 買進=inf[0], 檔數=inf[1], 現金=inf[2], mean=pd.concat(P, axis=1).fillna(0).mean(axis=1)); seedc[nm] = per_seed
    # 滑價 0.30% 敏感度（主版本，種子 1000）
    C2 = Ctx(slip=0.003); sens = [path(C2, 'hold', 0.4, pp, 1000)[0] for pp in range(NP)]
    sens_r = {sg: np.nanmedian([E.met(x.loc[lo:hi])[0] for x in sens]) - E.met(trp.loc[lo:hi])[0] for sg, (lo, hi) in SEGS.items()}
    # 判準
    s1, s2 = '2008-05～15', '2016～24'
    ok = all(res[v]['seg'][s][ '超額'] > 0 for v in ('V1 主版本（長抱）', 'V4 k=30%', 'V5 k=50%') for s in (s1, s2)) and res['V1 主版本（長抱）']['買進'] >= 100
    # DSR
    m1 = res['V1 主版本（長抱）']['mean']; srs = [res[v]['mean'].pipe(lambda r: r.mean() / r.std()) for v in VARS]
    dsr = E.dsr(m1, 807, float(np.var(srs, ddof=1)))
    # 與 X 主候選相關（觀察；確定路徑月報酬）
    xs = full.FullSim(engine.load_spec('x_dh5'), B).path(0, 0, start='2008-05-12', end='2026-11-13', skip=0.0, offset=False)[0]
    mm = lambda r: (1 + r).groupby(r.index.to_period('M')).prod() - 1
    corr = mm(m1).corr(mm(xs))
    f = lambda x: f'{x:+.1%}'
    L = ['# L-187：品質成長股長抱策略（最多 20 檔、營收排序）\n',
         '3 組種子 × 100 路徑中位數；成本來回 0.77%（滑價每邊 0.15%）。格式：年化／最大回撤／Calmar（相對加權報酬指數超額）。\n',
         '| 變體 | ' + ' | '.join(SEGS) + ' | 買進筆數 | 平均檔數 | 平均現金 |', '|' + '---|' * (len(SEGS) + 4)]
    for nm, r in res.items():
        L.append(f'| {nm} | ' + ' | '.join(f"{r['seg'][s]['年化']:+.1%}／{r['seg'][s]['回撤']:.1%}／{r['seg'][s]['Calmar']:.2f}（{f(r['seg'][s]['超額'])}）" for s in SEGS) + f" | {r['買進']:.0f} | {r['檔數']:.1f} | {r['現金']:.0%} |")
    L.append('\n- 指數年化：' + '；'.join(f"{s} {f(res['V1 主版本（長抱）']['seg'][s]['指數'])}" for s in SEGS))
    L.append('\n## 出場比較（相對 V1 的 Calmar 差；3 組種子方向）\n| 變體 | ' + ' | '.join(SEGS) + ' |\n|' + '---|' * (len(SEGS) + 1))
    for nm in ('V2 每月換股', 'V3 長抱＋趨勢出場'):
        cells = []
        for s in SEGS:
            dd = res[nm]['seg'][s]['Calmar'] - res['V1 主版本（長抱）']['seg'][s]['Calmar']; per = [a - b for a, b in zip(seedc[nm][s], seedc['V1 主版本（長抱）'][s])]
            cells.append(f"{dd:+.2f}（{'一致' if all(x > 0 for x in per) or all(x < 0 for x in per) else '不一致'}）")
        L.append(f'| {nm} | ' + ' | '.join(cells) + ' |')
    L.append('\n- 主版本滑價 0.30%（種子 1000）超額：' + '；'.join(f'{s} {f(v)}' for s, v in sens_r.items()))
    L.append(f'- DSR（N=807，試驗間 SD 取本次 5 變體）：{dsr:.3f}；與 X 主候選月報酬相關（觀察）：{corr:.2f}')
    head = f"第一關{'通過' if ok else '不通過'}：V1 超額 {f(res['V1 主版本（長抱）']['seg'][s1]['超額'])}／{f(res['V1 主版本（長抱）']['seg'][s2]['超額'])}（2008–15／2016–24）"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=5, series={nm: r['mean'] for nm, r in res.items()})


if __name__ == '__main__':
    print(main()['summary'])
