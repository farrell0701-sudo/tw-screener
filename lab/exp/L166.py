# L-166：L-165 ＋ 大盤閘門縮倉（MA200／大盤多空點；m＝0.2 主、0／0.4 高原）。計 6 個變體。
# 執行：python lab/core/run.py L-166
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, rank, evalu as E
import L165
from L165 import FEE, TAX, SLIP, SKIP, SEEDS, NP, END, SEGS, seg, combine


class Gated(L165.P1c):
    def path(self, p, ver, seed_base, bear=None, m=1.0):
        rng = np.random.default_rng(seed_base + p); s0 = self.t0 + p % 20; T = self.TEND
        RD = set(self.rd); N = self.N; OA, Cf, V, LV = self.OA, self.Cf, self.V, self.LASTV
        sh = np.zeros(N); full = np.zeros(N); cash = 1.0; eqp = 1.0; ret = np.zeros(T); state = False; flips = 0; ex = []
        for i in range(s0, T):
            held = sh > 0; dl = (held | (full > 0)) & (i > LV)
            if dl.any():
                jj = np.nonzero(dl)[0]; cash += float((sh[jj] * Cf[LV[jj], jj]).sum()) * (1 - SLIP) * (1 - FEE - TAX); sh[jj] = 0; full[jj] = 0
            tradable = V[i] & (OA[i] > 0)
            nb = bool(bear[i - 1]) if bear is not None else False; mult = m if nb else 1.0
            t = i - 1
            if t in RD:
                c = self.cands(t, ver); c = c[rng.random(len(c)) >= SKIP]
                px = np.where(tradable, OA[i], Cf[t]); held = sh > 0
                eq = cash + float((sh[held] * px[held]).sum())
                n = len(c); w = 1.0 / max(n, 10) if n else 0.0
                newfull = np.zeros(N)
                if n: newfull[c] = np.nan_to_num(w * eq / np.where(px[c] > 0, px[c], np.nan)); newfull[c[~tradable[c]]] = 0.0
                keep = (sh > 0) & ~tradable; newfull[keep] = full[keep]
                full = newfull; tgt = full * mult; tgt[keep] = sh[keep]
            elif nb != state:
                tgt = full * mult; keep = ~tradable; tgt[keep] = sh[keep]
            else:
                tgt = None
            if nb != state: flips += 1; state = nb
            if tgt is not None:
                d = tgt - sh; sell = (d < 0) & tradable
                cash += float((-d[sell] * OA[i, sell]).sum()) * (1 - SLIP) * (1 - FEE - TAX); sh[sell] = tgt[sell]
                buy = (d > 0) & tradable
                if buy.any():
                    cost = d[buy] * OA[i, buy] * (1 + SLIP) / (1 - FEE); tot = float(cost.sum()); sc = min(1.0, cash / tot) if tot > 0 else 0.0
                    sh[buy] += d[buy] * sc; cash -= tot * sc
            held = sh > 0; pv = float((sh[held] * Cf[i, held]).sum()); eq = cash + pv
            ret[i] = eq / eqp - 1; eqp = eq; ex.append(pv / eq if eq > 0 else 0)
        yrs = (self.dates[T - 1] - self.dates[s0]).days / 365.25
        return pd.Series(ret[self.t0:T], index=self.dates[self.t0:T]), flips / yrs, float(np.mean(ex))


def main():
    B = Base(); S = Gated(B); trp = pd.Series(B.get('TAIEX_TR_RET'), index=B.dates).loc[:END]
    G = {'G1 MA200': np.asarray(B.get('BELOW200'), bool), 'G2 多空點': np.asarray(B.get('BEAR_BULLLINE'), bool)}
    VER = {'L-165（無閘門）': (None, 1.0)}
    for g in G:
        for m in (0.2, 0.0, 0.4): VER[f'{g} m={m}'] = (g, m)
    RES = {}
    for nm, (g, m) in VER.items():
        ps, fl, ex = [], [], []
        for sb in SEEDS:
            for p in range(NP):
                r, f, e = S.path(p, 20.0, sb, G[g] if g else None, m); ps.append(r); fl.append(f); ex.append(e)
        RES[nm] = dict(paths=ps, flips=np.mean(fl), expo=np.mean(ex))
    T = {nm: seg(r['paths'], trp) for nm, r in RES.items()}
    base = 'L-165（無閘門）'
    L = ['# L-166：L-165 ＋ 大盤閘門縮倉（3 組種子 × 100 路徑中位數；到 2024-12-31）\n',
         '| 版本 | ' + ' | '.join(SEGS) + ' | 年翻轉 | 平均曝險 |', '|' + '---|' * (len(SEGS) + 3)]
    for nm, t in T.items():
        L.append(f'| {nm} | ' + ' | '.join(f"{t.loc[s,'年化']:+.1%}／{t.loc[s,'回撤']:.1%}／{t.loc[s,'Calmar']:.2f}" for s in SEGS) + f" | {RES[nm]['flips']:.1f} | {RES[nm]['expo']:.0%} |")
    L.append('\n格式：年化／最大回撤／Calmar。')
    bm0 = E.path_mean(RES[base]['paths']); heads = []
    L.append('\n## 判準（相對 L-165）\n')
    for g in G:
        mn = f'{g} m=0.2'; d = {s: T[mn].loc[s, 'Calmar'] - T[base].loc[s, 'Calmar'] for s in ('2016–20', '2021–24')}
        pv = E.boot_p(E.path_mean(RES[mn]['paths']), bm0, lo='2016-01-01', hi='2024-12-31')
        dd = T[mn].loc['2005–15', '回撤'] - T[base].loc['2005–15', '回撤']
        pl = all(T[f'{g} m={m}'].loc[s, 'Calmar'] >= T[base].loc[s, 'Calmar'] for m in (0.0, 0.4) for s in ('2016–20', '2021–24'))
        ok = all(v >= 0.15 for v in d.values()) and pv >= 0.8 and dd >= -0.05
        sd = []
        for k, sb in enumerate(SEEDS):
            sl = slice(k * NP, (k + 1) * NP); a, b = seg(RES[mn]['paths'][sl], trp), seg(RES[base]['paths'][sl], trp)
            sd.append('／'.join(f"{a.loc[s,'Calmar']-b.loc[s,'Calmar']:+.2f}" for s in ('2005–15', '2016–20', '2021–24')))
        L.append(f"- {mn}：Calmar 差 2016–20 {d['2016–20']:+.2f}、2021–24 {d['2021–24']:+.2f}；P {pv:.2f}；2005–15 回撤差 {dd:+.1%}；高原 {'不低於' if pl else '有低於'} L-165；"
                 f"各種子（05–15／16–20／21–24）{'；'.join(sd)} → **{'通過' if ok and pl else ('通過但脆弱' if ok else '不通過')}**")
        heads.append(f"{g} {'過' if ok and pl else '不過'}")
    # L-109 第二關（參考）
    mix = rank.MixSim(engine.load_spec('small_combo'), B); BM = []
    for sb in SEEDS: BM += [p.loc[:END] for p in mix.run(NP, seed_base=sb, end=S.TEND)['paths']]
    tb = seg(BM, trp); bm = E.path_mean(BM)
    L.append('\n## 參考：L-109 第二關（等風險合併 vs 新基準；Calmar）\n\n| 組合 | ' + ' | '.join(SEGS) + ' | P（2016–24） | 平均權重 | 相關 |')
    L.append('|' + '---|' * (len(SEGS) + 4))
    L.append('| 新基準 | ' + ' | '.join(f"{tb.loc[s,'Calmar']:.2f}" for s in SEGS) + ' | | | |')
    for nm in (base, 'G1 MA200 m=0.2', 'G2 多空點 m=0.2'):
        Cm, ws = [], []
        for s_, b_ in zip(RES[nm]['paths'], BM):
            c, w = combine(s_, b_, 'er'); Cm.append(c); ws.append(w)
        tc = seg(Cm, trp); pv = E.boot_p(E.path_mean(Cm), bm, lo='2016-01-01', hi='2024-12-31')
        L.append(f'| 新基準＋{nm} | ' + ' | '.join(f"{tc.loc[s,'Calmar']:.2f}" for s in SEGS) + f" | {pv:.2f} | {np.mean(ws):.0%} | {E.path_mean(RES[nm]['paths']).corr(bm):.2f} |")
    yr = lambda s: s.groupby(s.index.year).apply(lambda x: (1 + x).prod() - 1)
    Y = {nm: yr(E.path_mean(RES[nm]['paths'])) for nm in (base, 'G1 MA200 m=0.2', 'G2 多空點 m=0.2')}
    L.append('\n## 年度報酬（路徑平均）\n\n| 年 | L-165 | G1 MA200 | G2 多空點 |\n|---|---|---|---|')
    L += [f'| {y} | ' + ' | '.join(f'{Y[k][y]:+.1%}' for k in Y) + ' |' for y in Y[base].index]
    return dict(summary='\n'.join(L) + '\n', headline='；'.join(heads), series={k: E.path_mean(RES[k]['paths']) for k in Y}, n_variants=6)


if __name__ == '__main__':
    print(main()['summary'])
