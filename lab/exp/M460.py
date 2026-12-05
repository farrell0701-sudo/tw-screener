# M-460：沒有營收撐腰的上漲比較容易吐回嗎。判準見 registry_M.md M-460。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
from M458 import compact_roll

START, END = pd.Timestamp('2005-02-01'), pd.Timestamp('2024-11-24')


def setup():
    B = Base(); d = pd.DatetimeIndex(B.dates); T = len(d)
    V = np.asarray(B.F['VALID'], bool); U = np.asarray(B.get('U'), bool) & V
    DH = np.asarray(B.get('DHC250'), np.float64); WR = np.asarray(B.get('WR50'), np.float64); R4 = np.asarray(B.get('R4M'), np.float64)
    LU = np.asarray(B.get('LUL'), bool)
    CA = np.asarray(B.F['CA'], np.float64); Cf = np.asarray(B.get('CAff'), np.float64); af = np.where(CA > 0, Cf / CA, np.nan)
    OA = np.asarray(B.get('OA'), np.float64); OA = np.where(V & (OA > 0), OA * af, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy()
    Cv = np.where(V & (Cf > 0), Cf, np.nan); CAf = pd.DataFrame(Cv).ffill().to_numpy(); Vc = V & np.isfinite(Cv)
    odd = pd.Series(np.asarray(B.sid).astype(str)).str[-1].map(lambda c: c.isdigit() and int(c) % 2 == 1).to_numpy()
    L0 = compact_roll(Cv, Vc, lambda s: s.rolling(250, min_periods=200).min().values)
    xs = full.FullSim(engine.load_spec('x_dh5'), B)
    iend = int(d.searchsorted(END, side='right')) - 1
    return dict(B=B, d=d, T=T, U=U, DH=DH, WR=WR, R4=R4, LU=LU, OA=OA, OAf=OAf, Cv=Cv, CAf=CAf, odd=odd, L0=L0, xs=xs, iend=iend)


def sets_of(D):
    return {'探索：奇數 2005–15': D[D.odd & (D.t <= '2015-12-31')], '確認：偶數 2005–2024-11': D[~D.odd], '全部 2016–2024-11': D[D.t >= '2016-01-01']}


def main():
    E = setup(); d, U, DH, WR, LU, OA, OAf, CAf, L0, xs, odd = (E[k] for k in ('d', 'U', 'DH', 'WR', 'LU', 'OA', 'OAf', 'CAf', 'L0', 'xs', 'odd'))
    rd = [t for t in xs.rd if START <= d[t] and t + 252 <= E['iend']]
    rows = []
    for a in rd:
        pool = set(xs.pool(a).tolist())
        P = np.nonzero(U[a] & (DH[a] >= -0.05) & (WR[a] < 20) & ~LU[a + 1] & np.isfinite(OA[a + 1]) & np.isfinite(L0[a]))[0]
        if len(P) < 30: continue
        C0 = CAf[a, P]; gain = C0 - L0[a, P]; ok = gain > 0; P, C0, gain = P[ok], C0[ok], gain[ok]
        ex = {}
        for h in (120, 250):
            r = np.clip(OAf[a + 1 + h] / OA[a + 1] - 1, -0.9, 3.0); ex[h] = r - np.nanmean(r[U[a] & np.isfinite(OA[a + 1])])
        g120 = (C0 - CAf[a + 120, P]) / gain; g250 = (C0 - CAf[a + 250, P]) / gain
        mn = np.nanmin(CAf[a + 1:a + 251, P], axis=0); gany = (C0 - mn) / gain
        run = pd.Series(C0 / L0[a, P] - 1).rank(pct=True).to_numpy()
        rows.append(pd.DataFrame({'t': d[a], 'odd': odd[P], 'G': [j in pool for j in P], 'g120': g120 >= 0.5, 'g250': g250 >= 0.5, 'gany': gany >= 0.5,
                                  'e120': ex[120][P], 'e250': ex[250][P], 'rt': np.where(run <= 1 / 3, 1, np.where(run > 2 / 3, 3, 2))}))
    D = pd.concat(rows, ignore_index=True).dropna(subset=['e250'])
    L = [f'# M-460：有沒有營收撐腰的貼高股，之後吐回上漲段的比例（{D.t.nunique()} 個換股日，{len(D)} 筆；a 至 2023-11 前後）\n',
         '| 資料集 | 組 | 筆數 | 120 日期末吐回 ≥ 50% | 250 日期末吐回 ≥ 50% | 250 日內任一日吐回 ≥ 50% | 120 日超額 | 250 日超額 | 250 日中位數 | 250 日 ≤ −30% |', '|---|---|---|---|---|---|---|---|---|---|']
    res = {}
    for sn, S in sets_of(D).items():
        for lab, s in (('G 營收前 10%', S[S.G]), ('N 其他', S[~S.G])):
            L.append(f'| {sn} | {lab} | {len(s)} | {s.g120.mean():.1%} | {s.g250.mean():.1%} | {s.gany.mean():.1%} | {s.e120.mean():+.2%} | {s.e250.mean():+.2%} | {s.e250.median():+.2%} | {(s.e250 <= -0.3).mean():.1%} |')
        g, n = S[S.G], S[~S.G]
        sub = [(n[n.rt == k].g250.mean() - g[g.rt == k].g250.mean()) for k in (1, 2, 3)]
        res[sn] = dict(gb=n.g250.mean() - g.g250.mean(), ex=g.e250.mean() - n.e250.mean(), sub=sub)
    L += ['', '| 資料集 | N − G 250 日吐回 | G − N 250 日超額 | 前一波漲幅三組內 N − G 吐回（低／中／高） |', '|---|---|---|---|']
    for sn, r in res.items():
        L.append(f'| {sn} | {r["gb"] * 100:+.1f}pt | {r["ex"]:+.2%} | ' + '／'.join(f'{x * 100:+.1f}pt' for x in r['sub']) + ' |')
    ks = list(res)[:2]
    ok = all(res[s]['gb'] >= 0.05 and res[s]['ex'] >= 0.03 and sum(x > 0 for x in res[s]['sub']) >= 2 for s in ks)
    tag = '有營收撐腰較不吐回：成立' if ok else '有營收撐腰較不吐回：不成立'
    L.append(f'\n**{tag}**')
    return dict(summary='\n'.join(L) + '\n', headline=tag, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
