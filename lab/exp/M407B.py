# M-407B：偶數 2005–24 確認「X 選股中連續在營收池 ≥ 4 月」＋營收與股價相關（描述）。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, M120
from M403 import nw

LB = [20, 60, 120, 250]


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T = len(d); sid = np.asarray(B.sid).astype(str); keys = np.asarray(B.keys).astype(str)
    par = np.array([s[-1].isdigit() and int(s[-1]) % 2 == 0 for s in sid])
    fs = full.FullSim(engine.load_spec('x_dh5'), B); U, OA = fs.U, fs.OA
    CA = np.asarray(B.get('CAff'), np.float64); R4 = np.asarray(B.get('R4M'), np.float64); WR = np.asarray(B.get('WR50'), np.float64)
    R2w = M120.rev_factors()['R2 三月年增'].copy(); R2w.columns = R2w.columns.astype(str)
    per = d.to_period('M'); m = np.where(d.day > 10, per - 1, per - 2)
    R2 = R2w.reindex(index=pd.PeriodIndex(m, freq='M')).reindex(columns=pd.Index(keys)).to_numpy(np.float64)
    RDall = sorted(fs.rd); N = R4.shape[1]; pool = {}; streak = {}; prev = np.zeros(N, int)
    for i in RDall:
        ur = U[i] & np.isfinite(R4[i]); rp = np.full(N, np.nan); rp[ur] = pd.Series(R4[i][ur]).rank(pct=True).to_numpy()
        pool[i] = (rp > 0.9) & ur; prev = np.where(pool[i], prev + 1, 0); streak[i] = prev.copy()
    RD = [i for i in RDall if pd.Timestamp('2005-02-01') <= d[i] <= pd.Timestamp('2024-12-31') and i + 61 < T and i >= 251]
    rows = []; cors = {(a, l): [] for a in ('連續月數', 'R4', 'R2 三月年增') for l in LB}; past = {}
    for i in RD:
        ent = OA[i + 1]; o = OA[i + 61].copy(); bad = ~(o > 0); o[bad] = CA[i + 61][bad]
        with np.errstate(all='ignore'): r = o / ent - 1
        ok = U[i] & (ent > 0) & np.isfinite(r); mu = r[ok].mean(); p10 = np.percentile(r[ok], 10)
        xs = pool[i] & (WR[i] < 20) & par & ok
        with np.errstate(all='ignore'): P = {l: CA[i] / CA[i - l] - 1 for l in LB}
        for g, s in (('4+', xs & (streak[i] >= 4)), ('1-3', xs & (streak[i] < 4))):
            if s.any(): rows.append(dict(t=d[i], g=g, x=(r[s] - mu).mean(), raw=r[s].mean(), lo=(r[s] < p10).mean(), n=s.sum(), mkt=mu))
        for b, s in (('1', xs & (streak[i] == 1)), ('2-3', xs & (streak[i] >= 2) & (streak[i] <= 3)), ('4-6', xs & (streak[i] >= 4) & (streak[i] <= 6)), ('7+', xs & (streak[i] >= 7))):
            for l in (120, 250):
                v = P[l][s]; v = v[np.isfinite(v)]
                if len(v): past.setdefault((b, l), []).append(v.mean())
        uu = U[i] & par
        for a, F in (('連續月數', streak[i].astype(float)), ('R4', R4[i]), ('R2 三月年增', R2[i])):
            for l in LB:
                mm = uu & np.isfinite(F) & np.isfinite(P[l])
                if mm.sum() > 50: cors[(a, l)].append(pd.Series(F[mm]).corr(pd.Series(P[l][mm]), method='spearman'))
    D = pd.DataFrame(rows); W = D.pivot(index='t', columns='g', values='x').dropna()
    dm, dt = nw(W['4+'] - W['1-3'])
    eras = []
    for nm, a, b in (('2005–15', '2005', '2015'), ('2016–24', '2016', '2024')):
        w = W.loc[a:b]; eras.append((nm, *nw(w['4+'] - w['1-3']), len(w)))
    lo4, lo1 = D[D.g == '4+'].lo.mean(), D[D.g == '1-3'].lo.mean()
    mk = D.drop_duplicates('t').set_index('t').mkt; bad = mk[mk <= mk.quantile(0.25)].index
    Rw = D.pivot(index='t', columns='g', values='raw').loc[lambda x: x.index.isin(bad)].dropna(); b4, b1 = Rw['4+'].mean(), Rw['1-3'].mean()
    c1 = dm >= 0.015 and dt >= 2; c2 = all(e[1] > 0 for e in eras); c3 = lo4 - lo1 <= 0.01; c4 = b4 - b1 >= -0.01
    ok = c1 and c2 and c3 and c4; tag = '確認通過' if ok else '確認不通過'
    n4, n1 = D[D.g == '4+'].n.sum(), D[D.g == '1-3'].n.sum()
    L = [f'# M-407B：X 選股中連續在營收池 ≥ 4 月（偶數代碼 2005-02～2024-12，{len(RD)} 個月）\n',
         f'**{tag}**：差 {dm:+.2%}（t {dt:.1f}）\n',
         '## 判準\n| 項目 | 連續 ≥ 4 | 連續 1～3 | 差 | 判定 |\n|---|---|---|---|---|',
         f'| ① 60 日超額 | {D[D.g == "4+"].x.mean():+.2%}（{n4:,} 筆） | {D[D.g == "1-3"].x.mean():+.2%}（{n1:,} 筆） | {dm:+.2%}（t {dt:.1f}，{len(W)} 個月兩組都有） | {"✓" if c1 else "✗"} |']
    for nm, mm_, tt, n in eras: L.append(f'| ② {nm} | | | {mm_:+.2%}（t {tt:.1f}，{n} 個月） | {"✓" if mm_ > 0 else "✗"} |')
    L.append(f'| ③ 左尾率 | {lo4:.1%} | {lo1:.1%} | {lo4 - lo1:+.1%} | {"✓" if c3 else "✗"} |')
    L.append(f'| ④ 壞月份 60 日報酬（{len(Rw)} 個月） | {b4:+.2%} | {b1:+.2%} | {b4 - b1:+.2%} | {"✓" if c4 else "✗"} |')
    L.append('\n## 描述：營收與股價（U 內截面 Spearman，取樣日平均）\n| 營收指標 | ' + ' | '.join(f'過去 {l} 日報酬' for l in LB) + ' |\n|' + '---|' * (len(LB) + 1))
    for a in ('連續月數', 'R4', 'R2 三月年增'): L.append(f'| {a} | ' + ' | '.join(f'{np.nanmean(cors[(a, l)]):+.2f}' for l in LB) + ' |')
    L.append('\n## 描述：X 選股各連續月數組的過去報酬（平均）\n| 連續月數 | 過去 120 日 | 過去 250 日 |\n|---|---|---|')
    for b in ('1', '2-3', '4-6', '7+'): L.append(f'| {b} | {np.nanmean(past.get((b, 120), [np.nan])):+.1%} | {np.nanmean(past.get((b, 250), [np.nan])):+.1%} |')
    return dict(summary='\n'.join(L) + '\n', headline=f'{tag}：{dm:+.2%}（t {dt:.1f}）', n_variants=0)
