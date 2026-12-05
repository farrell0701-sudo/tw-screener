# M-455：X2 換因子——營收＋距高＋T_ld vs 兩因子 vs 現版（散戶）。判準見 registry_M.md M-455。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base

END = pd.Timestamp('2024-11-24')


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
    V = np.asarray(B.F['VALID'], bool); U = np.asarray(B.get('U'), bool) & V
    R4 = np.asarray(B.get('R4M'), np.float64); DH = np.asarray(B.get('DHC250'), np.float64); TLD = np.asarray(B.get('TLD'), np.float64)
    B4 = np.load(LAB / 'cache' / 'M244' / 'B4.npy', mmap_mode='r')
    CA = np.asarray(B.F['CA'], np.float64); Cf = np.asarray(B.get('CAff'), np.float64); af = np.where(CA > 0, Cf / CA, np.nan)
    OA = np.asarray(B.get('OA'), np.float64); OA = np.where(V & (OA > 0), OA * af, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy()
    odd = (pd.Series(B.sid).str[-1].astype(int) % 2 == 1).to_numpy()
    t0 = int(d.searchsorted(pd.Timestamp('2010-01-01'))); t1 = int(d.searchsorted(END, side='right')) - 121; rows = []; cors = []
    for t in range(t0, t1, 5):
        jj = np.nonzero(U[t])[0]; f = pd.DataFrame({'r4': R4[t, jj], 'dh': DH[t, jj], 'tl': TLD[t, jj], 'b4': -np.asarray(B4[t, jj], np.float64)})
        ok = f.notna().all(axis=1).to_numpy(); jj = jj[ok]; f = f[ok].reset_index(drop=True)
        if len(jj) < 200: continue
        pr = f.rank(pct=True); cors.append(pr.corr().to_numpy()[np.triu_indices(4, 1)])
        top = lambda cols: (pr[cols].mean(axis=1).rank(pct=True) > 0.9).to_numpy()
        e0 = t + 1; r = np.clip(OAf[min(e0 + 60, T - 1)] / OA[e0] - 1, -0.5, 0.5); bm = np.nanmean(r[U[t] & np.isfinite(OA[e0])])
        rows.append(pd.DataFrame({'t': d[t], 'odd': odd[jj], 'e': r[jj] - bm, 'two': top(['r4', 'dh']), 'tld': top(['r4', 'dh', 'tl']), 'b4': top(['r4', 'dh', 'b4']), 'tl1': top(['tl'])}))
    D = pd.concat(rows, ignore_index=True).dropna(subset=['e']); cm = np.nanmean(np.array(cors), axis=0)
    names = ['營收–距高', '營收–T_ld', '營收–散戶', '距高–T_ld', '距高–散戶', 'T_ld–散戶']
    L = ['# M-455：X2 換因子（最高十分位 60 日超額，相對 U 等權；2010～2024-11-24）\n', '排名相關：' + '、'.join(f'{n} {c:+.2f}' for n, c in zip(names, cm)) + '\n',
         '| 資料集 | ①營收＋距高 | ②營收＋距高＋T_ld | ③營收＋距高＋散戶（現版） | T_ld 單一 | ②−① | ① 左尾／右尾 | ② 左尾／右尾 |', '|---|---|---|---|---|---|---|---|']
    sets = {'探索：奇數 2010–15': D[D.odd & (D.t <= '2015-12-31')], '確認：偶數 2010–2024-11': D[~D.odd], '全部 2016–2024-11': D[D.t >= '2016-01-01']}
    res = {}; tl = lambda s: f'{(s.e <= -0.2).mean():.1%}／{(s.e >= 0.3).mean():.1%}'
    for sn, S in sets.items():
        a, b = S[S.two], S[S.tld]; dm = b.e.mean() - a.e.mean(); dl = (b.e <= -0.2).mean() - (a.e <= -0.2).mean(); res[sn] = (dm, dl)
        L.append(f'| {sn} | {a.e.mean():+.2%} | {b.e.mean():+.2%} | {S[S.b4].e.mean():+.2%} | {S[S.tl1].e.mean():+.2%} | {dm:+.2%} | {tl(a)} | {tl(b)} |')
    k1, k2 = '探索：奇數 2010–15', '確認：偶數 2010–2024-11'
    if all(res[k][0] >= 0.005 and res[k][1] <= 0.01 for k in (k1, k2)): v = '提名（另登記 L、與原版並列進保留集）'
    elif all(abs(res[k][0]) < 0.005 for k in (k1, k2)): v = '無增量（依簡單原則以兩因子為準）'
    elif all(res[k][0] <= -0.005 for k in (k1, k2)): v = '不支持'
    else: v = '兩集不一致（不提名）'
    L.append(f'\n**判準：{v}**')
    return dict(summary='\n'.join(L) + '\n', headline=f'X2 換 T_ld：{v}', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
