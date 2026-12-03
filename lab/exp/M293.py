# M-293：X 名單內彩票型過濾（漲停 ≥3 天、MAX 最高三分之一）。探索奇數、確認偶數 2005–15；2016–24 一致性。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M272 import Ctx, block_p

LT, RT = -0.15, 0.20
FS = ['L1 漲停≥3天', 'L2 MAX 前三分之一']


def main():
    C = Ctx(); S, B = C.S, C.B; d = pd.DatetimeIndex(C.d)
    Cr = np.asarray(B.P['C'], float); LU = np.asarray(B.P['LIMU'], float)
    CA = np.where(np.asarray(B.F['VALID'], bool), np.asarray(B.F['CA'], float), np.nan)
    rows = []
    for k, t in enumerate(C.rd):
        if t + 1 >= S.TEND or k + 1 >= len(C.rd) or C.rd[k + 1] + 1 >= S.TEND or not (2005 <= d[t].year <= 2024): continue
        X = S.cands(t, 20.0); X = X[S.V[t + 1, X] & (S.OA[t + 1, X] > 0)]
        if len(X) < 3: continue
        hit = (Cr[t - 19:t + 1, X] >= LU[t - 19:t + 1, X] - 0.01) & np.isfinite(LU[t - 19:t + 1, X]) & (LU[t - 19:t + 1, X] > 0)
        nlu = hit.sum(0)
        W = CA[t - 20:t + 1, X]
        with np.errstate(all='ignore'):
            mx = np.nanmax(W[1:] / W[:-1] - 1, 0); r = C.exit_px(k + 1, X) / S.OA[t + 1, X] - 1
        q = np.nanquantile(mx, 2 / 3) if np.isfinite(mx).sum() >= 3 else np.nan
        for i, j in enumerate(X):
            rows.append(dict(t=d[t], odd=bool(C.odd[j]), r=r[i], nlu=nlu[i], mx=mx[i], **{FS[0]: float(nlu[i] >= 3), FS[1]: float(mx[i] >= q) if np.isfinite(mx[i]) else np.nan}))
    D = pd.DataFrame(rows).dropna(subset=['r']); D['ex'] = D.r - D.groupby('t').r.transform('mean')
    samp = {'探索：奇數 2005–15': (True, 2005, 2015), '確認：偶數 2005–15': (False, 2005, 2015), '一致性：全部 2016–24': (None, 2016, 2024)}
    L = ['# M-293：X 名單內彩票型過濾\n']
    L.append(f"X 名單 {len(D):,} 筆。近 20 日漲停天數分布：0 天 {(D.nlu==0).mean():.0%}、1–2 天 {D.nlu.between(1,2).mean():.0%}、≥3 天 {(D.nlu>=3).mean():.0%}。\n")
    res = {}
    for sn, (odd, y0, y1) in samp.items():
        q = D[(D.t.dt.year >= y0) & (D.t.dt.year <= y1)]
        if odd is not None: q = q[q.odd == odd]
        L.append(f'\n## {sn}（{q.t.nunique()} 個月，{len(q):,} 筆）\n')
        L.append('| 因子 | 「是」比例 | 是組 每月超額 | 否組 | 差（是−否） | P(差<0) | 是組 左尾／右尾 | 否組 左尾／右尾 | 計入月數 |'); L.append('|---|---|---|---|---|---|---|---|---|')
        for c in FS:
            z = q.dropna(subset=[c]); g = z.groupby(['t', c]).ex.agg(['mean', 'size']).unstack()
            okm = (g['size'].get(1.0, pd.Series(0, index=g.index)) >= 2) & (g['size'].get(0.0, pd.Series(0, index=g.index)) >= 2)
            g = g[okm]
            if len(g) == 0: res[(sn, c)] = None; continue
            dif = (g['mean'][1.0] - g['mean'][0.0]).values; pv = block_p(-dif)
            y1_, y0_ = z[z[c] == 1].r, z[z[c] == 0].r
            res[(sn, c)] = dict(d=dif.mean(), p=pv, lt1=(y1_ < LT).mean(), lt0=(y0_ < LT).mean(), rt1=(y1_ > RT).mean(), rt0=(y0_ > RT).mean())
            L.append(f"| {c} | {z[c].mean():.0%} | {g['mean'][1.0].mean():+.2%} | {g['mean'][0.0].mean():+.2%} | {dif.mean()*100:+.2f}pt | {pv:.2f} | {(y1_ < LT).mean():.1%}／{(y1_ > RT).mean():.1%} | {(y0_ < LT).mean():.1%}／{(y0_ > RT).mean():.1%} | {len(g)} |")
        # 漲停天數分組
        z = q.copy(); z['gb'] = pd.cut(z.nlu, [-1, 0, 2, 100], labels=['0 天', '1–2 天', '≥3 天'])
        gg = z.groupby('gb', observed=True).agg(n=('r', 'size'), mean=('r', 'mean'), med=('r', 'median'), lt=('r', lambda s: (s < LT).mean()), rt=('r', lambda s: (s > RT).mean()))
        L.append('\n| 漲停天數 | 筆數 | 平均月報酬 | 中位數 | 左尾 | 右尾 |'); L.append('|---|---|---|---|---|---|')
        for ix, r_ in gg.iterrows(): L.append(f'| {ix} | {r_['n']:.0f} | {r_['mean']:+.2%} | {r_['med']:+.2%} | {r_['lt']:.1%} | {r_['rt']:.1%} |')
    E, Cf = '探索：奇數 2005–15', '確認：偶數 2005–15'; nom, conf, cut = [], [], []
    for c in FS:
        e = res.get((E, c))
        if e and e['d'] <= -0.005 and e['p'] >= 0.8 and e['lt1'] > e['lt0']:
            nom.append(c); f = res.get((Cf, c))
            if e['rt1'] > e['rt0'] + 0.03: cut.append(c)
            if f and f['d'] <= -0.0025 and f['p'] >= 0.7: conf.append(c)
    head = f"探索提名 {'、'.join(nom) if nom else '無'}；確認通過 {'、'.join(conf) if conf else '無'}" + (f"；會切右尾：{'、'.join(cut)}" if cut else '')
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head)


if __name__ == '__main__':
    print(main()['summary'])
