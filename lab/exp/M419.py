# M-419：保留集（2024-11-25～2026-11-13）驗證 MA20 斜率低者減左尾：A 月線上彎股池、B X 選股。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M416 import setup, xsel


def main():
    B, d, fs = setup(); T = len(d); U, OA = fs.U, fs.OA
    CA = np.asarray(B.get('CAff'), np.float64); TLD = np.asarray(B.get('TLD'), np.float64)
    C = pd.DataFrame(CA); MA = C.rolling(20).mean().to_numpy(); H250 = C.rolling(250).max().to_numpy()
    rows = []
    for i in sorted(fs.rd):
        if not (pd.Timestamp('2024-11-25') <= d[i] <= pd.Timestamp('2026-11-13')) or i + 61 >= T: continue
        t = i - 1; c = CA[t]
        with np.errstate(all='ignore'): slope = MA[t] / MA[t - 5] - 1
        tl = TLD[t]; uu = U[i] & np.isfinite(tl) & np.isfinite(c); tp = np.full(len(c), np.nan); tp[uu] = pd.Series(tl[uu]).rank(pct=True).to_numpy()
        with np.errstate(all='ignore'): P = uu & (tp >= 0.8) & (c > MA[t]) & (MA[t] > MA[t - 5]) & (c >= 0.9 * H250[t]) & (OA[i + 1] > 0)
        Xs = xsel(B, fs, i) & (OA[i + 1] > 0)
        with np.errstate(all='ignore'): dh = c / H250[t] - 1
        Xc = Xs & (dh >= -0.05)
        o = OA[i + 61].copy(); bad = ~(o > 0); o[bad] = CA[i + 61][bad]
        with np.errstate(all='ignore'): r = o / OA[i + 1] - 1
        ok = U[i] & (OA[i + 1] > 0) & np.isfinite(r); x = r - r[ok].mean(); p10 = np.percentile(x[ok], 10)
        for nm, m in (('A 月線上彎股池', P), ('B X 選股', Xs), ('B′ X 主候選（參考）', Xc)):
            js = np.nonzero(m & np.isfinite(slope) & np.isfinite(x))[0]
            if len(js) < 6: continue
            q = pd.Series(slope[js]).rank(pct=True).to_numpy(); lo, hi = js[q <= 1 / 3], js[q > 2 / 3]
            rows.append(dict(t=d[i], g=nm, n=len(js), lo_x=x[lo].mean(), hi_x=x[hi].mean(), lo_L=(x[lo] < p10).mean(), hi_L=(x[hi] < p10).mean(), lo_R=(x[lo] > np.percentile(x[ok], 90)).mean(), hi_R=(x[hi] > np.percentile(x[ok], 90)).mean()))
    D = pd.DataFrame(rows)
    L = ['# M-419：保留集驗證 MA20 斜率低者減左尾（全部代碼，取樣日 2024-11-25～2026-11-13，60 個交易日）\n',
         '| 群 | 月數 | 平均檔數 | 60 日超額 低／高 | 差（低 − 高） | 左尾 低／高 | 左尾差 | 右尾 低／高 | 低組左尾 ≤ 高組的月份 | 判定 |', '|' + '---|' * 10]
    verdict = {}
    for g in D.g.unique():
        s = D[D.g == g]; dx = s.lo_x.mean() - s.hi_x.mean(); dl = s.lo_L.mean() - s.hi_L.mean(); wm = (s.lo_L <= s.hi_L).mean()
        ok = dl <= -0.05 and dx >= -0.01 and wm >= 0.6
        lab = ('一致' if ok else '不一致') if g.startswith('B') else ('支持' if ok else '不支持')
        if g.startswith('B′'): lab = '（參考）' + lab
        verdict[g] = lab
        L.append(f'| {g} | {len(s)} | {s.n.mean():.1f} | {s.lo_x.mean():+.2%}／{s.hi_x.mean():+.2%} | {dx:+.2%} | {s.lo_L.mean():.1%}／{s.hi_L.mean():.1%} | {dl:+.1%} | {s.lo_R.mean():.1%}／{s.hi_R.mean():.1%} | {wm:.0%} | {lab} |')
    head = '；'.join(f'{k}：{v}' for k, v in verdict.items())
    L.insert(1, f'**{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
