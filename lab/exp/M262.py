# M-262：L-165 的改善拆解為擇時（曝險）與選股。定義見 registry_M.md M-262。描述性，不計 L 系列試驗。
# 執行：python lab/core/run.py M-262
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import evalu as E
import L165
from L165 import FEE, TAX, SLIP, SKIP, SEEDS, NP, END

SEGS = {k: v for k, v in L165.SEGS.items() if k != '2016–24'}


class Dec(L165.P1c):
    def targets(self, t, R, mode):
        """回傳 (代碼陣列, 每檔權重, 曝險)。R＝本路徑未被略過的營收池成員。"""
        w = self.W[t, R]; f3 = R[np.isfinite(w) & (w < 20)]; n = len(f3); e = min(n, 10) / 10
        if mode == 'A': return f3, (1 / max(n, 10)) if n else 0.0, e
        if mode == 'B': return R, (e / len(R)) if len(R) else 0.0, e
        if mode == 'D': return R, (1 / len(R)) if len(R) else 0.0, e
        if mode == 'C':
            k = max(n, 10); o = np.argsort(np.where(np.isfinite(w), w, np.inf), kind='stable'); c = R[o[:k]]
            return c, (1 / len(c)) if len(c) else 0.0, e

    def path(self, p, mode, seed_base):
        rng = np.random.default_rng(seed_base + p); s0 = self.t0 + p % 20; T = self.TEND
        RD = set(self.rd); N = self.N; OA, Cf, V, LV = self.OA, self.Cf, self.V, self.LASTV
        sh = np.zeros(N); cash = 1.0; eqp = 1.0; ret = np.zeros(T); ex = {}
        for i in range(s0, T):
            held = sh > 0; dl = held & (i > LV)
            if dl.any():
                jj = np.nonzero(dl)[0]; cash += float((sh[jj] * Cf[LV[jj], jj]).sum()) * (1 - SLIP) * (1 - FEE - TAX); sh[jj] = 0
            t = i - 1
            if t in RD:
                R = self.R[t]; R = R[rng.random(len(R)) >= SKIP]
                c, w, e = self.targets(t, R, mode); ex[self.dates[t]] = e
                tradable = V[i] & (OA[i] > 0); px = np.where(tradable, OA[i], Cf[t])
                held = sh > 0; eq = cash + float((sh[held] * px[held]).sum())
                tgt = np.zeros(N)
                if len(c): tgt[c] = np.nan_to_num(w * eq / np.where(px[c] > 0, px[c], np.nan)); tgt[c[~tradable[c]]] = 0.0
                keep = held & ~tradable; tgt[keep] = sh[keep]; d = tgt - sh
                sell = (d < 0) & tradable
                cash += float((-d[sell] * OA[i, sell]).sum()) * (1 - SLIP) * (1 - FEE - TAX); sh[sell] = tgt[sell]
                buy = (d > 0) & tradable
                if buy.any():
                    cost = d[buy] * OA[i, buy] * (1 + SLIP) / (1 - FEE); tot = float(cost.sum()); sc = min(1.0, cash / tot) if tot > 0 else 0.0
                    sh[buy] += d[buy] * sc; cash -= tot * sc
            held = sh > 0; eq = cash + float((sh[held] * Cf[i, held]).sum()); ret[i] = eq / eqp - 1; eqp = eq
        return pd.Series(ret[self.t0:T], index=self.dates[self.t0:T]), pd.Series(ex)


def main():
    B = Base(); S = Dec(B)
    NM = {'A': 'A L-165（擇時＋選股）', 'B': 'B 只有擇時（全池 × A 的曝險）', 'C': 'C 只有選股（W%R 前 max(n,10) 檔，滿倉）', 'D': 'D 全池滿倉（P0）'}
    P, X = {}, []
    for m in NM:
        ps = []
        for sb in SEEDS:
            for p in range(NP):
                r, e = S.path(p, m, sb); ps.append(r)
                if m == 'A': X.append(e)
        P[m] = ps
    T = {m: E.seg_table(P[m], SEGS) for m in NM}
    L = ['# M-262：L-165 改善拆解（擇時 vs 選股；3 組種子 × 100 路徑中位數；到 2024-12-31）\n',
         '| 組合 | ' + ' | '.join(SEGS) + ' |', '|' + '---|' * (len(SEGS) + 1)]
    for m, nm in NM.items():
        L.append(f'| {nm} | ' + ' | '.join(f"{T[m].loc[s,'年化']:+.1%}／{T[m].loc[s,'回撤']:.1%}／{T[m].loc[s,'Calmar']:.2f}" for s in SEGS) + ' |')
    L.append('\n格式：年化／最大回撤／Calmar。\n\n## 拆解（相對 D）\n\n| 段 | 指標 | 合計 A−D | 擇時 B−D | 選股 C−D | 交互 | 判讀 |\n|---|---|---|---|---|---|---|')
    for s in SEGS:
        for k, f in (('年化', '{:+.1%}'), ('回撤', '{:+.1%}'), ('Calmar', '{:+.2f}')):
            a, b, c, d = (T[m].loc[s, k] for m in 'ABCD'); tot, ti, se = a - d, b - d, c - d
            j = ''
            if k == 'Calmar':
                j = '擇時為主' if ti >= 0.6 * tot and se < 0.4 * tot else ('選股為主' if se >= 0.6 * tot and ti < 0.4 * tot else '兩者都有')
            L.append(f'| {s} | {k} | {f.format(tot)} | {f.format(ti)} | {f.format(se)} | {f.format(tot - ti - se)} | {j} |')
    ex = pd.concat(X, axis=1).mean(axis=1)
    L.append('\n## A 的平均曝險（換股日，路徑平均）\n\n| 年 | 平均曝險 | 最低月 |\n|---|---|---|')
    for y, g in ex.groupby(ex.index.year): L.append(f'| {y} | {g.mean():.0%} | {g.min():.0%} |')
    yr = lambda s: s.groupby(s.index.year).apply(lambda x: (1 + x).prod() - 1)
    Y = {m: yr(E.path_mean(P[m])) for m in NM}
    L.append('\n## 年度報酬（路徑平均）\n\n| 年 | A | B | C | D |\n|---|---|---|---|---|')
    L += [f'| {y} | ' + ' | '.join(f'{Y[m][y]:+.1%}' for m in 'ABCD') + ' |' for y in Y['A'].index]
    t5 = T['A'].loc['2005–15', 'Calmar']
    return dict(summary='\n'.join(L) + '\n', headline='擇時／選股拆解：' + '；'.join(
        f"{s} Calmar A−D {T['A'].loc[s,'Calmar']-T['D'].loc[s,'Calmar']:+.2f}（擇時 {T['B'].loc[s,'Calmar']-T['D'].loc[s,'Calmar']:+.2f}、選股 {T['C'].loc[s,'Calmar']-T['D'].loc[s,'Calmar']:+.2f}）" for s in SEGS),
        series={m: E.path_mean(P[m]) for m in NM}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
