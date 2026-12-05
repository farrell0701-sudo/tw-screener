# M-461：營收轉弱時，原本有營收撐腰的貼高股會走弱嗎。判準見 registry_M.md M-461。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M460 import setup, sets_of, START


def main():
    E = setup(); d, U, DH, WR, R4, LU, OA, OAf, CAf, xs, odd = (E[k] for k in ('d', 'U', 'DH', 'WR', 'R4', 'LU', 'OA', 'OAf', 'CAf', 'xs', 'odd'))
    rd = [t for t in xs.rd if START <= d[t]]
    rows = []
    for a, b in zip(rd[:-1], rd[1:]):
        if b + 62 > E['iend']: break
        pool = set(xs.pool(a).tolist())
        G = [j for j in np.nonzero(U[a] & (DH[a] >= -0.05) & (WR[a] < 20))[0] if j in pool]
        jj = np.nonzero(U[b] & np.isfinite(R4[b]))[0]; pr = dict(zip(jj, pd.Series(R4[b, jj]).rank(pct=True).to_numpy()))
        r = np.clip(OAf[b + 61] / OA[b + 1] - 1, -0.5, 0.95); e = r - np.nanmean(r[U[b] & np.isfinite(OA[b + 1])])
        for j in G:
            if j not in pr or LU[b + 1, j] or not np.isfinite(OA[b + 1, j]): continue
            q = pr[j]; c = 'S' if q >= 0.9 else ('W' if q < 0.5 else 'M')
            rows.append((d[b], odd[j], c, DH[b, j] >= -0.05, e[j]))
    D = pd.DataFrame(rows, columns=['t', 'odd', 'c', 'hi', 'e']).dropna(subset=['e'])
    L = [f'# M-461：上月有營收撐腰的貼高股，本月營收強弱與之後 60 日（{D.t.nunique()} 個換股日，{len(D)} 筆）\n',
         '| 資料集 | 子樣本 | 組 | 筆數 | 60 日超額 | 中位數 | 左尾 ≤ −20% | 右尾 ≥ +30% |', '|---|---|---|---|---|---|---|---|']
    res = {}
    for sn, S in sets_of(D).items():
        rr = {}
        for sub, X in (('全部', S), ('b 日仍貼高', S[S.hi]), ('b 日已離高', S[~S.hi])):
            for c, lab in (('S', 'S 仍強（≥ 0.9）'), ('M', '中間'), ('W', 'W 轉弱（< 0.5）')):
                s = X[X.c == c]
                L.append(f'| {sn} | {sub} | {lab} | {len(s)} | {s.e.mean():+.2%} | {s.e.median():+.2%} | {(s.e <= -0.2).mean():.1%} | {(s.e >= 0.3).mean():.1%} |')
            rr[sub] = X[X.c == 'S'].e.mean() - X[X.c == 'W'].e.mean()
        res[sn] = rr
    L += ['', '| 資料集 | S − W 全部 | S − W b 日仍貼高 | S − W b 日已離高 |', '|---|---|---|---|']
    for sn, r in res.items(): L.append(f'| {sn} | {r["全部"]:+.2%} | {r["b 日仍貼高"]:+.2%} | {r["b 日已離高"]:+.2%} |')
    ks = list(res)[:2]
    ok = all(res[s]['全部'] >= 0.02 for s in ks); ok2 = all(res[s]['b 日仍貼高'] > 0 for s in ks)
    tag = f'營收轉弱預示走弱：{"成立" if ok else "不成立"}；價格以外仍有效：{"成立" if ok2 else "不成立"}'
    L.append(f'\n**{tag}**')
    return dict(summary='\n'.join(L) + '\n', headline=tag, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
