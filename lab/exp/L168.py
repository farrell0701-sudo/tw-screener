# L-168：X（L-165）延長持有期 3／6 個月 × 汰弱（W4 營收轉弱、W1 跌破 60 日均線）（3 組種子 × 100 路徑；評估到 2024-12-31）。計 8 個變體。
# 執行：python lab/core/run.py L-168
import sys, os
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, rank, evalu as E
import L165, M120
from L165 import SEEDS, NP, END, SKIP, FEE, TAX, SLIP, SEGS, seg, combine

VERS = {'L-165（H＝1，同引擎）': (1, ''), 'H3 無汰弱': (3, ''), 'H3 W4': (3, 'W4'), 'H3 W1': (3, 'W1'), 'H3 W1或W4': (3, 'W1W4'),
        'H6 無汰弱': (6, ''), 'H6 W4': (6, 'W4'), 'H6 W1': (6, 'W1'), 'H6 W1或W4': (6, 'W1W4')}


class Ext(L165.P1c):
    def __init__(self, B):
        super().__init__(B)
        CA = np.asarray(B.F['CA'], np.float64); ma = pd.DataFrame(CA).rolling(60, min_periods=40).mean().to_numpy()
        R4 = M120.rev_factors()['R4 營收創高']; R4.columns = R4.columns.astype(str); d = self.dates
        self.W1, self.W4, self.CX = {}, {}, {}
        for t in self.rd:
            with np.errstate(all='ignore'): self.W1[t] = CA[t] < ma[t]
            mo = d[t].to_period('M') - 1
            r = R4.loc[mo].reindex(B.keys).to_numpy(np.float64) if mo in R4.index else np.full(self.N, np.nan)
            m = self.U[t] & np.isfinite(r); pc = np.full(self.N, np.nan); pc[m] = pd.Series(r[m]).rank(pct=True).to_numpy()
            self.W4[t] = np.nan_to_num(pc, nan=0.0) < 0.5
            self.CX[t] = self.cands(t, 20.0)

    def path(self, p, v, seed_base):
        H, wk = v
        rng = np.random.default_rng(seed_base + p); s0 = self.t0 + p % 20; T = self.TEND
        RD = set(self.rd); N = self.N; OA, Cf, V, LV = self.OA, self.Cf, self.V, self.LASTV
        sh = np.zeros(N); age = np.full(N, -1); cash = 1.0; eqp = 1.0; ret = np.zeros(T); ntr = 0; nh = []; ex = []
        for i in range(s0, T):
            held = sh > 0
            dl = held & (i > LV)
            if dl.any():
                jj = np.nonzero(dl)[0]; cash += float((sh[jj] * Cf[LV[jj], jj]).sum()) * (1 - SLIP) * (1 - FEE - TAX); sh[jj] = 0; age[jj] = -1
            t = i - 1
            if t in RD and t >= s0 - 1:
                cf = self.CX[t]; inX = np.zeros(N, bool); inX[cf] = True
                c = cf[rng.random(len(cf)) >= SKIP]
                tradable = V[i] & (OA[i] > 0)
                px = np.where(tradable, OA[i], Cf[t])
                held = sh > 0
                age[held] += 1
                ret_ = held & (age < H) & ~inX
                if 'W4' in wk: ret_ &= ~self.W4[t]
                if 'W1' in wk: ret_ &= ~self.W1[t]
                sel = np.zeros(N, bool); sel[c] = True
                tg = sel | ret_; tj = np.nonzero(tg)[0]
                eq = cash + float((sh[held] * px[held]).sum())
                n = len(tj); w = 1.0 / max(n, 10) if n else 0.0
                tgt = np.zeros(N); tgt[tj] = w * eq / np.where(px[tj] > 0, px[tj], np.nan); tgt = np.nan_to_num(tgt)
                tgt[tj[~tradable[tj]]] = 0.0
                keep = held & ~tradable
                tgt[keep] = sh[keep]
                d = tgt - sh
                sell = (d < 0) & tradable
                cash += float((-d[sell] * OA[i, sell]).sum()) * (1 - SLIP) * (1 - FEE - TAX); sh[sell] = tgt[sell]
                buy = (d > 0) & tradable
                if buy.any():
                    cost = d[buy] * OA[i, buy] * (1 + SLIP) / (1 - FEE); tot = float(cost.sum())
                    sc = min(1.0, cash / tot) if tot > 0 else 0.0
                    sh[buy] += d[buy] * sc; cash -= tot * sc
                newh = sh > 0; ntr += int((newh & ~held).sum())
                age[sel & newh] = 0; age[~newh] = -1
                nh.append(int(newh.sum()))
            held = sh > 0
            eq = cash + float((sh[held] * Cf[i, held]).sum())
            ex.append(float((sh[held] * Cf[i, held]).sum()) / eq if eq > 0 else 0.0)
            ret[i] = eq / eqp - 1; eqp = eq
        return pd.Series(ret[self.t0:T], index=self.dates[self.t0:T]), (ntr, float(np.mean(nh)), float(np.mean(ex)))


_S = None
def _work(args):
    p, v, sb = args; return _S.path(p, v, sb)


def run_all(S, v):
    import multiprocessing as mp
    global _S; _S = S
    jobs = [(p, v, sb) for sb in SEEDS for p in range(NP)]
    with mp.get_context('fork').Pool(os.cpu_count()) as pool: R = pool.map(_work, jobs, chunksize=10)
    return [r for r, _ in R], np.mean([x[0] for _, x in R]), np.mean([x[1] for _, x in R]), np.mean([x[2] for _, x in R])


def main():
    B = Base(); S = Ext(B); trp = pd.Series(B.get('TAIEX_TR_RET'), index=B.dates).loc[:END]
    RES = {}
    for nm, v in VERS.items():
        ps, ntr, nh, ex = run_all(S, v); RES[nm] = dict(paths=ps, ntr=ntr, nh=nh, ex=ex); print(nm, 'done', flush=True)
    T = {nm: seg(r['paths'], trp) for nm, r in RES.items()}
    base = 'L-165（H＝1，同引擎）'; s3 = ('2005–15', '2016–20', '2021–24')
    L = ['# L-168：X（L-165）延長持有期 × 汰弱（3 組種子 × 100 路徑中位數；評估到 2024-12-31）\n',
         '| 版本 | ' + ' | '.join(SEGS) + ' | 每路徑進場 | 平均持股數 | 平均曝險 |', '|' + '---|' * (len(SEGS) + 4)]
    for nm, t in T.items():
        r = RES[nm]
        L.append(f'| {nm} | ' + ' | '.join(f"{t.loc[s,'年化']:+.1%}／{t.loc[s,'回撤']:.1%}／{t.loc[s,'Calmar']:.2f}" for s in SEGS) + f" | {r['ntr']:.0f} | {r['nh']:.1f} | {r['ex']:.0%} |")
    L.append('\n格式：年化／最大回撤／Calmar。')
    bmp = E.path_mean(RES[base]['paths'])
    L.append('\n## 判準（相對同引擎 L-165：Calmar 2016–20、2021–24 都 ≥ +0.15；2016–24 P ≥ 0.8；2005–15 回撤不加深 > 5pt）\n')
    L.append('| 版本 | ΔCalmar 2005–15 | 2016–20 | 2021–24 | 2016–24 | P | Δ回撤 2005–15 | 種子方向（2016–20／2021–24） | 判定 |'); L.append('|---|---|---|---|---|---|---|---|---|')
    passed = []; series = {'L165 同引擎': bmp}
    for nm in VERS:
        if nm == base: continue
        dc = {s: T[nm].loc[s, 'Calmar'] - T[base].loc[s, 'Calmar'] for s in SEGS}
        pv = E.boot_p(E.path_mean(RES[nm]['paths']), bmp, lo='2016-01-01', hi='2024-12-31')
        ddd = T[nm].loc['2005–15', '回撤'] - T[base].loc['2005–15', '回撤']
        sd = []
        for k in range(len(SEEDS)):
            sl = slice(k * NP, (k + 1) * NP); a, b = seg(RES[nm]['paths'][sl], trp), seg(RES[base]['paths'][sl], trp)
            sd.append(''.join('+' if a.loc[s, 'Calmar'] > b.loc[s, 'Calmar'] else '−' for s in ('2016–20', '2021–24')))
        ok = dc['2016–20'] >= 0.15 and dc['2021–24'] >= 0.15 and pv >= 0.8 and ddd >= -0.05
        if ok: passed.append(nm)
        L.append(f"| {nm} | {dc['2005–15']:+.2f} | {dc['2016–20']:+.2f} | {dc['2021–24']:+.2f} | {dc['2016–24']:+.2f} | {pv:.2f} | {ddd * 100:+.1f}pt | {' '.join(sd)} | {'**通過**' if ok else '不通過'} |")
        series[nm] = E.path_mean(RES[nm]['paths'])
    # L-109 第二關參考
    mix = rank.MixSim(engine.load_spec('small_combo'), B); BM = []
    for sb in SEEDS: BM += [p.loc[:END] for p in mix.run(NP, seed_base=sb, end=S.TEND)['paths']]
    tb = seg(BM, trp); bm = E.path_mean(BM)
    L.append('\n## 參考：L-109 第二關（新基準＋本變體，等風險；Calmar）\n')
    L.append('| 組合 | ' + ' | '.join(SEGS) + ' | P（2016–24） |'); L.append('|' + '---|' * (len(SEGS) + 2))
    L.append('| 新基準 | ' + ' | '.join(f"{tb.loc[s,'Calmar']:.2f}" for s in SEGS) + ' | |')
    for nm in VERS:
        Cm = [combine(s_, b_, 'er')[0] for s_, b_ in zip(RES[nm]['paths'], BM)]; tc = seg(Cm, trp)
        L.append(f'| ＋{nm} | ' + ' | '.join(f"{tc.loc[s,'Calmar']:.2f}" for s in SEGS) + f" | {E.boot_p(E.path_mean(Cm), bm, lo='2016-01-01', hi='2024-12-31'):.2f} |")
    # 年度
    yr = lambda s: s.groupby(s.index.year).apply(lambda x: (1 + x).prod() - 1)
    Y = pd.DataFrame({nm: yr(E.path_mean(RES[nm]['paths'])) for nm in VERS})
    L.append('\n## 年度報酬（路徑平均）\n'); L.append('| 年 | ' + ' | '.join(VERS) + ' |'); L.append('|' + '---|' * (len(VERS) + 1))
    for y_, r in Y.iterrows(): L.append(f'| {y_} | ' + ' | '.join(f'{x:+.1%}' for x in r) + ' |')
    head = ('通過：' + '、'.join(passed)) if passed else '全部不通過'
    head += '（Calmar ' + '；'.join(f"{nm} " + '／'.join(f"{T[nm].loc[s,'Calmar']:.2f}" for s in s3) for nm in ('L-165（H＝1，同引擎）', 'H3 無汰弱', 'H6 W1或W4')) + '）'
    return dict(summary='\n'.join(L) + '\n', headline=head, series=series, n_variants=8)


if __name__ == '__main__':
    print(main()['summary'])
