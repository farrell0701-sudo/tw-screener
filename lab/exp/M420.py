# M-420：月線上彎股池 P 的 5／10／20 日超額（描述）。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M416 import setup, xsel
from M403 import nw

HS = [5, 10, 20]


def main():
    B, d, fs = setup(); T = len(d); U, OA = fs.U, fs.OA
    CA = np.asarray(B.get('CAff'), np.float64); TLD = np.asarray(B.get('TLD'), np.float64)
    C = pd.DataFrame(CA); MA = C.rolling(20).mean().to_numpy(); H250 = C.rolling(250).max().to_numpy()
    out = []
    for i in sorted(fs.rd):
        if not (pd.Timestamp('2005-02-01') <= d[i] <= pd.Timestamp('2026-11-13')) or i + 21 >= T or i < 260: continue
        t = i - 1; c = CA[t]; tl = TLD[t]; uu = U[i] & np.isfinite(tl) & np.isfinite(c)
        tp = np.full(len(c), np.nan); tp[uu] = pd.Series(tl[uu]).rank(pct=True).to_numpy()
        base = uu & (tp >= 0.8) & (OA[i + 1] > 0)
        with np.errstate(all='ignore'): P = base & (c > MA[t]) & (MA[t] > MA[t - 5]) & (c >= 0.9 * H250[t])
        sets = {'B T_ld 前 20%': base, 'P 月線上彎股池': P, 'X 選股（參考）': xsel(B, fs, i) & (OA[i + 1] > 0)}
        per = '2005-02～2024-11' if d[i] <= pd.Timestamp('2024-11-24') else '2024-11～2026-11'
        for h in HS:
            o = OA[i + 1 + h].copy(); bad = ~(o > 0); o[bad] = CA[i + 1 + h][bad]
            with np.errstate(all='ignore'): r = o / OA[i + 1] - 1
            ok = U[i] & (OA[i + 1] > 0) & np.isfinite(r); x = r - r[ok].mean(); p10, p90 = np.percentile(x[ok], [10, 90])
            for g, m in sets.items():
                v = x[m & np.isfinite(x)]
                if len(v): out.append(dict(per=per, g=g, h=h, x=v.mean(), win=(v > 0).mean(), lo=(v < p10).mean(), hi=(v > p90).mean(), n=len(v)))
    D = pd.DataFrame(out)
    L = ['# M-420：月線上彎股池 P 的短持有期超額（全部代碼；超額＝減同日 U 平均，未扣成本）\n']
    for per in ('2005-02～2024-11', '2024-11～2026-11'):
        L.append(f'\n## {per}\n| 組 | 平均檔數 | ' + ' | '.join(f'{h} 日超額（t）' for h in HS) + ' | 10 日勝率 | 10 日左尾／右尾 |\n|' + '---|' * (len(HS) + 4))
        for g in D.g.unique():
            s = D[(D.per == per) & (D.g == g)]
            cells = [f'{s[s.h == h].x.mean():+.2%}（{nw(s[s.h == h].x)[1]:.1f}）' for h in HS]; s10 = s[s.h == 10]
            L.append(f'| {g} | {s10.n.mean():.0f} | ' + ' | '.join(cells) + f' | {s10.win.mean():.0%} | {s10.lo.mean():.1%}／{s10.hi.mean():.1%} |')
    L.append('\n來回成本 0.77%：若每 10 日換一次，10 日超額需 > 0.77% 才有淨利。')
    return dict(summary='\n'.join(L) + '\n', headline='短持有期超額', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
