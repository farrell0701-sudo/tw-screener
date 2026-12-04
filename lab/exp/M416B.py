# M-416B：偶數 2005–24 確認 X 選股內單月 YoY 高 1/3 vs 低 1/3（偏態與壞月份）。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import M120
from M416 import setup, xsel
from M403 import nw


def main():
    B, d, fs = setup(); keys = pd.Index(np.asarray(B.keys).astype(str)); T = len(d); sid = np.asarray(B.sid).astype(str)
    par = np.array([s[-1].isdigit() and int(s[-1]) % 2 == 0 for s in sid]); OA = fs.OA; U = fs.U; CA = np.asarray(B.get('CAff'), np.float64)
    R1 = M120.rev_factors()['R1 單月年增']
    rows = []
    for i in sorted(fs.rd):
        if not (pd.Timestamp('2005-02-01') <= d[i] <= pd.Timestamp('2024-12-31')) or i + 61 >= T: continue
        p = d[i].to_period('M') - 1
        if p not in R1.index: continue
        f = R1.loc[p].reindex(keys).to_numpy(np.float64)
        m = xsel(B, fs, i) & par & (OA[i + 1] > 0) & np.isfinite(f); js = np.nonzero(m)[0]
        if len(js) < 6: continue
        o = OA[i + 61].copy(); bad = ~(o > 0); o[bad] = CA[i + 61][bad]
        with np.errstate(all='ignore'): r = o / OA[i + 1] - 1
        ok = U[i] & (OA[i + 1] > 0) & np.isfinite(r); mu = r[ok].mean(); x = r - mu; p10, p90 = np.percentile(x[ok], [10, 90])
        q = pd.Series(f[js]).rank(pct=True).to_numpy(); hi, lo = q > 2 / 3, q <= 1 / 3
        rec = dict(t=d[i], mu=mu)
        for g, s in (('h', hi), ('l', lo)):
            v = x[js[s]]; rr = r[js[s]]; okv = np.isfinite(v)
            rec[g] = v[okv].mean(); rec[g + 'raw'] = rr[okv].mean(); rec[g + 'L'] = (v[okv] < p10).mean(); rec[g + 'R'] = (v[okv] > p90).mean()
        rows.append(rec)
    D = pd.DataFrame(rows).dropna(subset=['h', 'l'])
    dm, dt = nw(D.h - D.l)
    eras = [(n, *nw((s.h - s.l))) for n, s in (('2005–15', D[D.t.dt.year <= 2015]), ('2016–24', D[D.t.dt.year >= 2016]))]
    dL = D.hL.mean() - D.lL.mean(); dR = D.hR.mean() - D.hR.mean() * 0 - D.lR.mean()
    badm = D[D.mu <= D.mu.quantile(0.25)]; bh, bl = badm.hraw.mean(), badm.lraw.mean()
    c1 = dm >= 0.015 and dt >= 2; c2 = all(e[1] > 0 for e in eras); c3 = dR > 0 and dR >= 2 * dL; c4 = bh - bl >= -0.01
    ok = c1 and c2 and c3 and c4; tag = '確認通過' if ok else '確認不通過'
    L = [f'# M-416B：X 選股內單月 YoY 高 1/3 vs 低 1/3（偶數代碼 2005-02～2024-12，{len(D)} 個月）\n', f'**{tag}**\n',
         '| 判準 | 高 YoY | 低 YoY | 差 | 判定 |\n|---|---|---|---|---|',
         f'| ① 60 日超額 | {D.h.mean():+.2%} | {D.l.mean():+.2%} | {dm:+.2%}（t {dt:.1f}） | {"✓" if c1 else "✗"} |']
    for n, mm, tt in eras: L.append(f'| ② {n} | | | {mm:+.2%}（t {tt:.1f}） | {"✓" if mm > 0 else "✗"} |')
    L.append(f'| ③ 左尾 | {D.hL.mean():.1%} | {D.lL.mean():.1%} | {dL:+.1%} | |')
    L.append(f'| ③ 右尾 | {D.hR.mean():.1%} | {D.lR.mean():.1%} | {dR:+.1%}（需 ≥ 2 × 左尾增幅） | {"✓" if c3 else "✗"} |')
    L.append(f'| ④ 壞月份 60 日報酬（{len(badm)} 個月） | {bh:+.2%} | {bl:+.2%} | {bh - bl:+.2%} | {"✓" if c4 else "✗"} |')
    return dict(summary='\n'.join(L) + '\n', headline=f'{tag}：差 {dm:+.2%}（t {dt:.1f}）', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
