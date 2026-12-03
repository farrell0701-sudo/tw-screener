# L-177：X 的 N（1/max(n,N)）高原：N=6,8,12,15,20 vs 10。另提供 L-178／L-179 共用的比較與報表工具。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import evalu as E
import L171, M263
from L165 import SEEDS, NP, END, SEGS, seg


class XVar(L171.XFix):
    """sv＝(mode, m, k, opt)：opt＝None｜'ind40'｜'top10'。"""
    def __init__(self, B):
        super().__init__(B)
        ind = B.P['meta']['industry'].fillna('?').to_numpy(); self.INDN, self.IND = np.unique(ind, return_inverse=True)
        import M264; self.Tr = M264.sig_arrays(B)[0]
        self.log = []

    def weights(self, t, c, sv):
        mode, m, k = sv[:3]; opt = sv[3] if len(sv) > 3 else None; n = len(c)
        if n == 0: return np.zeros(0)
        if opt == 'top10':
            w = np.zeros(n); o = np.argsort(-np.nan_to_num(self.Tr[t, c], nan=-1e9))[:10]; w[o] = 0.10
            self.log.append(dict(t=t, n=n, bind=n > 10, exp=w.sum(), mx=w.max())); return w
        if k != 1.0 and opt is None:                                   # L-169 趨勢股加權：沿用 L171.XFix（2026-12-04 修正：原版忽略 k）
            w = L171.XFix.weights(self, t, c, (mode, m, k)); self.log.append(dict(t=t, n=n, bind=False, exp=w.sum(), mx=w.max())); return w
        w = np.full(n, 1.0 / max(n, m))
        if opt == 'ind40':
            g = self.IND[c]; tot0 = w.sum(); cut = []
            for gi in np.unique(g):
                s = w[g == gi].sum()
                if s > 0.40 + 1e-12: w[g == gi] *= 0.40 / s; cut.append((self.INDN[gi], s - 0.40))
            self.log.append(dict(t=t, n=n, bind=bool(cut), cut=sum(x for _, x in cut), inds=[a for a, _ in cut], exp=w.sum(), mx=w.max()))
            return w
        self.log.append(dict(t=t, n=n, bind=False, exp=w.sum(), mx=w.max())); return w


def run(S, sv): return [S.path(p, sv, 'E1', sb)[0] for sb in SEEDS for p in range(NP)]


def compare(V, XP, trp, crit=True):
    """V：{名稱: 路徑}；回傳 (表格行, 判定 dict)。"""
    tx = seg(XP, trp); xm = E.path_mean(XP); L = []; J = {}
    T = {'X 原版（N=10）': tx}
    for k, v in V.items(): T[k] = seg(v, trp)
    L.append('| 版本 | ' + ' | '.join(SEGS) + ' |'); L.append('|' + '---|' * (len(SEGS) + 1))
    for k, t in T.items(): L.append(f'| {k} | ' + ' | '.join(f"{t.loc[s,'年化']:+.1%}／{t.loc[s,'回撤']:.1%}／{t.loc[s,'Calmar']:.2f}" for s in SEGS) + ' |')
    L.append('\n格式：年化／最大回撤／Calmar。\n')
    L.append('| 版本 | ΔCalmar 2005–15 | 2016–20 | 2021–24 | 2016–24 | P | Δ回撤 2005–15 | 種子方向 | 判定 |'); L.append('|---|---|---|---|---|---|---|---|---|')
    for k, v in V.items():
        t = T[k]; dc = {s: t.loc[s, 'Calmar'] - tx.loc[s, 'Calmar'] for s in SEGS}
        pv = E.boot_p(E.path_mean(v), xm, lo='2016-01-01', hi='2024-12-31'); ddd = t.loc['2005–15', '回撤'] - tx.loc['2005–15', '回撤']; sd = []
        for kx in range(len(SEEDS)):
            sl = slice(kx * NP, (kx + 1) * NP); a, b = seg(v[sl], trp), seg(XP[sl], trp)
            sd.append(''.join('+' if a.loc[s, 'Calmar'] > b.loc[s, 'Calmar'] else '−' for s in ('2016–20', '2021–24')))
        ok = dc['2016–20'] >= 0.15 and dc['2021–24'] >= 0.15 and pv >= 0.8 and ddd >= 0
        J[k] = dict(ok=ok, dc=dc, p=pv)
        L.append(f"| {k} | {dc['2005–15']:+.2f} | {dc['2016–20']:+.2f} | {dc['2021–24']:+.2f} | {dc['2016–24']:+.2f} | {pv:.2f} | {ddd*100:+.1f}pt | {' '.join(sd)} | {('過' if ok else '不過') if crit else '—'} |")
    return L, J, T


def episodes_years(V, XP):
    xm = E.path_mean(XP); PM = {k: E.path_mean(v) for k, v in V.items()}; L = []
    f = lambda s, w: (1 + s.loc[w].iloc[1:]).prod() - 1
    L.append('\n## X 最大 6 段回撤：同期報酬（路徑平均）\n'); L.append('| 前高 → 谷底 | X | ' + ' | '.join(V) + ' |'); L.append('|' + '---|' * (len(V) + 2))
    for e in sorted(M263.episodes(xm.loc[:END]), key=lambda e: e['depth'])[:6]:
        w = slice(e['peak'], e['trough'])
        L.append(f"| {e['peak']:%Y-%m-%d} → {e['trough']:%Y-%m-%d} | {e['depth']:.1%} | " + ' | '.join(f'{f(PM[k], w):+.1%}' for k in V) + ' |')
    yr = lambda s: s.groupby(s.index.year).apply(lambda x: (1 + x).prod() - 1)
    Y = pd.DataFrame({'X': yr(xm), **{k: yr(PM[k]) for k in V}})
    L.append('\n## 年度報酬（路徑平均）\n'); L.append('| 年 | ' + ' | '.join(Y.columns) + ' |'); L.append('|' + '---|' * (len(Y.columns) + 1))
    for y_, r in Y.iterrows(): L.append(f'| {y_} | ' + ' | '.join(f'{x:+.1%}' for x in r) + ' |')
    return L, PM


def main():
    B = Base(); S = XVar(B); d = pd.DatetimeIndex(B.dates); trp = pd.Series(B.get('TAIEX_TR_RET'), index=d).loc[:END]
    S.log = []; XP = run(S, ('all', 10, 1.0)); lx = pd.DataFrame(S.log)
    V = {}; ST = {'N=10（X）': lx}
    for N in (6, 8, 12, 15, 20):
        S.log = []; V[f'N={N}'] = run(S, ('all', N, 1.0)); ST[f'N={N}'] = pd.DataFrame(S.log)
    L = ['# L-177：X 的 N（1／max(n,N)）高原（3 組種子 × 100 路徑中位數；到 2024-12-31）\n']
    tl, J, T = compare(V, XP, trp, crit=False); L += tl
    tx = T['X 原版（N=10）']
    nb = all(J[f'N={N}']['dc'][s] >= -0.15 for N in (8, 12) for s in ('2016–20', '2021–24'))
    nc = all(J[k]['dc'][s] >= -0.30 for k in J for s in ('2005–15', '2016–20', '2021–24'))
    res_ = '高原成立' if nb and nc else '高原不成立（脆弱）'
    L.append(f'\n判定：{res_}（N=8、12 兩段不低於 N=10 超過 0.15：{"是" if nb else "否"}；6～20 無任一段低 > 0.30：{"是" if nc else "否"}）。依登記不改用其他 N。\n')
    L.append('\n## 平均曝險（換股日目標權重合計）與持股\n'); L.append('| 版本 | 平均名單檔數（略過後） | 目標曝險平均 | 最大單檔權重平均 |'); L.append('|---|---|---|---|')
    for k, s in ST.items(): L.append(f"| {k} | {s.n.mean():.1f} | {s.exp.mean():.0%} | {s.mx.mean():.1%} |")
    el, _ = episodes_years(V, XP); L += el
    head = f"{res_}（Calmar 2016–20／2021–24：" + '、'.join(f"N={N} {T[f'N={N}'].loc['2016–20','Calmar']:.2f}／{T[f'N={N}'].loc['2021–24','Calmar']:.2f}" for N in (6, 8, 12, 15, 20)) + f"；N=10 {tx.loc['2016–20','Calmar']:.2f}／{tx.loc['2021–24','Calmar']:.2f}）"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=5)


if __name__ == '__main__':
    print(main()['summary'])
