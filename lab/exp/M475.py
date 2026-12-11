# M-475：T2 候選中「次熱」（池內 R20 百分位 0.6～0.8）是否較差。判準見 registry_M.md M-475。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base, sig_for
from M403 import nw

END = pd.Timestamp('2024-11-24'); H = 60; COST = 0.0077


def block_ci(x, b=6, n=2000, seed=0):
    x = np.asarray(x); x = x[np.isfinite(x)]; k = int(np.ceil(len(x) / b)); rng = np.random.default_rng(seed)
    st = rng.integers(0, len(x) - b + 1, (n, k)); m = np.array([x[(s[:, None] + np.arange(b)).ravel()[:len(x)]].mean() for s in st])
    return np.quantile(m, [0.05, 0.95])


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
    V = np.asarray(B.F['VALID'], bool); U = np.asarray(B.get('U'), bool) & V; LU = np.asarray(B.get('LUL'), bool)
    CA = np.asarray(B.F['CA'], np.float64); Cf = np.asarray(B.get('CAff'), np.float64); af = np.where(CA > 0, Cf / CA, np.nan)
    OA = np.asarray(B.get('OA'), np.float64); OA = np.where(V & (OA > 0), OA * af, np.nan); OAf = pd.DataFrame(OA).bfill().to_numpy()
    Cv = np.where(V & (Cf > 0), Cf, np.nan)
    odd = pd.Series(np.asarray(B.sid).astype(str)).str[-1].map(lambda c: c.isdigit() and int(c) % 2 == 1).to_numpy()
    s8 = sig_for(B, None); s6 = sig_for(B, {'hot_q': 0.6})
    R8 = np.asarray(s8['RKX']); R6 = np.asarray(s6['RKX']); ATRP = np.asarray(s8['ATRP'], np.float64)
    below = s8['daily']['below'].reindex(d).fillna(True).to_numpy(bool)
    c8 = np.isfinite(R8); c6 = np.isfinite(R6)
    ok_t = (~below) & (d >= '2005-01-01') & (d <= END); ok_t[-(H + 2):] = False
    rows = []
    # 基準：同日 U 等權同窗（固定口徑）
    fw = {h: np.full((T, N), np.nan) for h in (20, H)}
    for h in fw:
        X = np.full((T, N), np.nan); X[:-(h + 1)] = OAf[h + 1:]; E_ = np.full((T, N), np.nan); E_[:-1] = OA[1:]
        with np.errstate(all='ignore'): fw[h] = np.clip(X / E_ - 1, -0.9, 3)
        bad = np.zeros((T, N), bool); bad[:-1] = LU[1:]; fw[h][bad] = np.nan
    bm = {h: np.nanmean(np.where(U, fw[h], np.nan), axis=1) for h in fw}
    for t in np.nonzero(ok_t)[0]:
        js = np.nonzero(c8[t])[0]
        for j in js:
            if not np.isfinite(fw[20][t, j]): continue
            px = OA[t + 1, j]; s = min(max(4 * ATRP[t, j], 0.04), 0.15) if np.isfinite(ATRP[t, j]) else 0.1; hi = Cv[t + 1, j]; ex = None
            for i in range(t + 1, min(T - 1, t + 1 + H)):
                c = Cv[i, j]
                if not np.isfinite(c): continue
                hi = max(hi, c) if np.isfinite(hi) else c
                if c < hi * (1 - s) or (hi >= px * 1.06 and c < px * 1.005): ex = OAf[i + 1, j]; break
            if ex is None: ex = OAf[min(T - 1, t + 1 + H), j]
            rows.append((t, j, 'A 次熱' if not c6[t, j] else 'B 其他', R8[t, j], fw[20][t, j] - bm[20][t], fw[H][t, j] - bm[H][t], fw[H][t, j] - COST, ex / px - 1 - COST))
    D = pd.DataFrame(rows, columns=['t', 'j', 'g', 'rk', 'x20', 'x60', 'r60', 'rs'])
    D['date'] = d[D.t]; D['odd'] = odd[D.j]; D['ys'] = np.where(D.date <= '2015-12-31', '2005–15', '2016–24')
    def agg(g): return pd.Series({'筆數': len(g), '20日超額': g.x20.mean(), '60日超額': g.x60.mean(), '含停損每筆': g.rs.mean(), '含停損中位': g.rs.median(),
                                  '左尾 60日≤−20%': (g.r60 <= -0.2).mean(), '左尾 停損≤−10%': (g.rs <= -0.1).mean(), '右尾 60日≥+30%': (g.r60 >= 0.3).mean(), '右尾 停損≥+20%': (g.rs >= 0.2).mean()})
    def diff(S, col):
        a = S[S.g == 'A 次熱'].groupby(S.date.dt.to_period('M'))[col].mean(); b = S[S.g == 'B 其他'].groupby(S.date.dt.to_period('M'))[col].mean()
        x = (a - b).dropna(); return x.mean(), nw(x.to_numpy(), 3)[1] if len(x) > 10 else np.nan, block_ci(x.to_numpy())
    sets = {'探索：奇數 2005–15': D[D.odd & (D.date <= '2015-12-31')], '確認：偶數 2005–2024-11': D[~D.odd], '奇數 2016–24（附）': D[D.odd & (D.date >= '2016-01-01')],
            '探索子集：前 6 名': D[D.odd & (D.date <= '2015-12-31') & (D.rk <= 6)], '確認子集：前 6 名': D[~D.odd & (D.rk <= 6)]}
    L = ['# M-475：T2 候選中「次熱」（池內 R20 百分位 0.6～0.8）vs 其他（大盤 200 日線上的日子；t＋1 開盤進）\n']
    res = {}
    for nm, S in sets.items():
        tb = S.groupby('g').apply(agg); L += [f'\n## {nm}\n', tb.to_markdown(floatfmt='.4f')]
        dm, tt, ci = diff(S, 'rs'); d60, t60, ci60 = diff(S, 'x60')
        la = S[S.g == 'A 次熱']; lt = (S.rs <= -0.1)
        share = (S.g == 'A 次熱').mean(); lshare = ((S.g == 'A 次熱') & lt).sum() / max(1, lt.sum())
        L.append(f'\n含停損每筆 A − B（月平均差）{dm:+.2%}（NW t {tt:.1f}，90% 區間 [{ci[0]:+.2%}，{ci[1]:+.2%}]）；60 日固定超額 A − B {d60:+.2%}（t {t60:.1f}，[{ci60[0]:+.2%}，{ci60[1]:+.2%}]）；A 占事件 {share:.0%}、占含停損左尾 {lshare:.0%}')
        res[nm] = (tb, dm, ci, d60)
    tb, dm, ci, d60 = res['探索：奇數 2005–15']; A_, B_ = tb.loc['A 次熱'], tb.loc['B 其他']
    lt_up = A_['左尾 停損≤−10%'] - B_['左尾 停損≤−10%']; rt_up = A_['右尾 停損≥+20%'] - B_['右尾 停損≥+20%']
    nom = dm <= -0.01 and lt_up >= 0 and rt_up <= lt_up
    tb, dm2, ci2, d602 = res['確認：偶數 2005–2024-11']; conf = dm2 <= -0.005 and ci2[1] < 0 and d602 < 0
    verdict = ('探索提名、' + ('確認通過 → 可登記 L 系列' if conf else '確認不通過 → 結案')) if nom else '探索不提名 → 結案（確認集仍報告，不據以決策）'
    L.insert(1, f'**結論：{verdict}**（探索 含停損 A − B {dm:+.2%}、左尾增 {lt_up:+.1%}、右尾增 {rt_up:+.1%}；確認 A − B {dm2:+.2%}，區間上界 {ci2[1]:+.2%}）\n')
    out = LAB / 'results/M475'; out.mkdir(parents=True, exist_ok=True); D.to_pickle(LAB / 'cache/M475_events.pkl')
    return dict(summary='\n'.join(L) + '\n', headline=f'T2 次熱剔除：{verdict}', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
