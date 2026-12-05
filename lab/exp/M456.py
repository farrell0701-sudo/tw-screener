# M-456：T_ld 帳篷型（倒 V）加分。判準見 registry_M.md M-456。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base

END = pd.Timestamp('2024-11-24')


def tent(p, c): return np.where(p <= c, p / c, (1 - p) / (1 - c))


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
    V = np.asarray(B.F['VALID'], bool); U = np.asarray(B.get('U'), bool) & V
    R4 = np.asarray(B.get('R4M'), np.float64); DH = np.asarray(B.get('DHC250'), np.float64); TLD = np.asarray(B.get('TLD'), np.float64)
    CA = np.asarray(B.F['CA'], np.float64); Cf = np.asarray(B.get('CAff'), np.float64); af = np.where(CA > 0, Cf / CA, np.nan)
    OA = np.asarray(B.get('OA'), np.float64); OA = np.where(V & (OA > 0), OA * af, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy()
    odd = (pd.Series(B.sid).str[-1].astype(int) % 2 == 1).to_numpy()
    t0 = int(d.searchsorted(pd.Timestamp('2010-01-01'))); t1 = int(d.searchsorted(END, side='right')) - 121; rows = []
    for t in range(t0, t1, 5):
        jj = np.nonzero(U[t])[0]; f = pd.DataFrame({'r4': R4[t, jj], 'dh': DH[t, jj], 'tl': TLD[t, jj]})
        ok = f.notna().all(axis=1).to_numpy(); jj = jj[ok]; f = f[ok].reset_index(drop=True)
        if len(jj) < 200: continue
        pr = f.rank(pct=True); two = pr[['r4', 'dh']].mean(axis=1).rank(pct=True)
        o = {'two': (two > 0.9).to_numpy(), 'cand20': (two > 0.8).to_numpy(), 'tlp': pr.tl.to_numpy()}
        for c in (0.80, 0.90, 0.95):
            s = pd.Series(tent(pr.tl.to_numpy(), c)).rank(pct=True); o[f'c{int(c*100)}'] = ((pr.r4 + pr.dh + s) / 3).rank(pct=True).gt(0.9).to_numpy()
        e0 = t + 1; r = np.clip(OAf[min(e0 + 60, T - 1)] / OA[e0] - 1, -0.5, 0.5); bm = np.nanmean(r[U[t] & np.isfinite(OA[e0])])
        rows.append(pd.DataFrame({'t': d[t], 'odd': odd[jj], 'e': r[jj] - bm, **o}))
    D = pd.concat(rows, ignore_index=True).dropna(subset=['e'])
    sets = {'探索：奇數 2010–15': D[D.odd & (D.t <= '2015-12-31')], '確認：偶數 2010–2024-11': D[~D.odd], '全部 2016–2024-11': D[D.t >= '2016-01-01']}
    L = ['# M-456：T_ld 帳篷型加分（60 日超額相對 U 等權；2010～2024-11-24）\n', '## 第一部分：營收＋距高前 20% 內，依 T_ld 全市場百分位分組']
    for sn, S in sets.items():
        C = S[S.cand20]; g = pd.cut(C.tlp, [0, .5, .6, .7, .8, .85, .9, .95, 1.0], include_lowest=True)
        tb = C.groupby(g, observed=True).e.agg(['count', 'mean', lambda x: (x <= -0.2).mean(), lambda x: (x >= 0.3).mean()])
        L += [f'\n### {sn}', '| T_ld 百分位 | 筆數 | 60 日超額 | 左尾 | 右尾 |', '|---|---|---|---|---|'] + [f'| {i} | {int(r.iloc[0])} | {r.iloc[1]:+.2%} | {r.iloc[2]:.1%} | {r.iloc[3]:.1%} |' for i, r in tb.iterrows()]
    L += ['\n## 第二部分：帳篷分數（最高十分位 60 日超額）', '| 資料集 | 兩因子 | 帳篷 c＝0.80 | c＝0.90（主） | c＝0.95 | 主版 − 兩因子 | 兩因子 左尾 | 主版 左尾 |', '|---|---|---|---|---|---|---|---|']
    res = {}
    for sn, S in sets.items():
        a = S[S.two]; m = {c: S[S[f'c{c}']] for c in (80, 90, 95)}
        res[sn] = {c: m[c].e.mean() - a.e.mean() for c in m}; dl = (m[90].e <= -0.2).mean() - (a.e <= -0.2).mean(); res[sn]['dl'] = dl
        L.append(f'| {sn} | {a.e.mean():+.2%} | {m[80].e.mean():+.2%} | {m[90].e.mean():+.2%} | {m[95].e.mean():+.2%} | {res[sn][90]:+.2%} | {(a.e <= -0.2).mean():.1%} | {(m[90].e <= -0.2).mean():.1%} |')
    k = ('探索：奇數 2010–15', '確認：偶數 2010–2024-11')
    ok = all(res[s][90] >= 0.005 and res[s]['dl'] <= 0.01 and res[s][80] > 0 and res[s][95] > 0 for s in k)
    L.append(f"\n**判準：{'提名' if ok else '不提名'}**（主版 − 兩因子：探索 {res[k[0]][90]:+.2%}、確認 {res[k[1]][90]:+.2%}）")
    return dict(summary='\n'.join(L) + '\n', headline=f"T_ld 帳篷加分：{'提名' if ok else '不提名'}", n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
