# M-411：X 選股中重複入選（上月也在 X）與新入選的比較。奇數 2005–15。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
from M403 import nw


def main(parity=1, HI='2015-12-31', tag='M-411'):
    B = Base(); d = pd.DatetimeIndex(B.dates); T = len(d); sid = np.asarray(B.sid).astype(str)
    par = np.array([s[-1].isdigit() and int(s[-1]) % 2 == parity for s in sid])
    fs = full.FullSim(engine.load_spec('x_dh5'), B); U, OA = fs.U, fs.OA
    CA = np.asarray(B.get('CAff'), np.float64); R4 = np.asarray(B.get('R4M'), np.float64); WR = np.asarray(B.get('WR50'), np.float64)
    RDall = sorted(fs.rd); N = CA.shape[1]; xs = {}; xstk = {}; prev = np.zeros(N, int)
    for i in RDall:
        ur = U[i] & np.isfinite(R4[i]); rp = np.full(N, np.nan); rp[ur] = pd.Series(R4[i][ur]).rank(pct=True).to_numpy()
        xs[i] = (rp > 0.9) & ur & (WR[i] < 20); prev = np.where(xs[i], prev + 1, 0); xstk[i] = prev.copy()
    RD = [i for i in RDall if pd.Timestamp('2005-02-01') <= d[i] <= pd.Timestamp(HI) and i + 61 < T and i != RDall[0]]
    G = {'新入選': lambda k: k == 1, '重複（≥ 2 月）': lambda k: k >= 2, '連續 ≥ 3 月': lambda k: k >= 3, '連續 1～2 月': lambda k: k <= 2,
         'X 連續 1': lambda k: k == 1, 'X 連續 2': lambda k: k == 2, 'X 連續 3': lambda k: k == 3, 'X 連續 4+': lambda k: k >= 4}
    acc = {(g, h): [] for g in G for h in (20, 60)}; lt = {g: [] for g in G}; cnt = {g: 0 for g in G}; frac2 = []; frac3 = []
    for i in RD:
        m = xs[i] & par & (OA[i + 1] > 0); js = np.nonzero(m)[0]
        if not len(js): continue
        k = xstk[i][js]; frac2.append((k >= 2).mean()); frac3.append((k >= 3).mean())
        X = {}
        for h in (20, 60):
            o = OA[i + 1 + h].copy(); bad = ~(o > 0); o[bad] = CA[i + 1 + h][bad]
            with np.errstate(all='ignore'): r = o / OA[i + 1] - 1
            ok = U[i] & (OA[i + 1] > 0) & np.isfinite(r); x = r - r[ok].mean(); X[h] = x
            if h == 20: p10 = np.percentile(x[ok], 10)
        for g, f in G.items():
            s = js[f(k)]; cnt[g] += len(s)
            for h in (20, 60):
                v = X[h][s]; v = v[np.isfinite(v)]; acc[(g, h)].append(v.mean() if len(v) else np.nan)
            v = X[20][s]; v = v[np.isfinite(v)]
            if len(v): lt[g].append((v < p10).mean())
    L = [f'# {tag}：X 選股重複入選 vs 新入選（{"奇數" if parity else "偶數"}代碼 2005-02～{HI[:7]}，{len(RD)} 個月；超額＝減同日 U 平均）\n',
         f'重複（上月也在 X）比例 {np.mean(frac2):.0%}；連續 ≥ 3 月比例 {np.mean(frac3):.0%}\n',
         '| 組 | 筆數 | 20 日 | 60 日 | 20 日左尾 |\n|---|---|---|---|---|']
    for g in G: L.append(f'| {g} | {cnt[g]:,} | {np.nanmean(acc[(g, 20)]):+.2%} | {np.nanmean(acc[(g, 60)]):+.2%} | {np.mean(lt[g]):.1%} |')
    nom = []
    L.append('\n## 判準（被剔除組 − 保留組，20 日）\n| 變體 | 差（t） | 左尾 剔除／保留 | 剔除比例 | 提名 |\n|---|---|---|---|---|')
    for nm, a, b, fr in (('剔除重複（≥ 2 月）', '重複（≥ 2 月）', '新入選', np.mean(frac2)), ('剔除連續 ≥ 3 月', '連續 ≥ 3 月', '連續 1～2 月', np.mean(frac3))):
        x, y = np.array(acc[(a, 20)]), np.array(acc[(b, 20)]); ok = np.isfinite(x) & np.isfinite(y); dm, dt = nw(x[ok] - y[ok])
        la, lb = np.mean(lt[a]), np.mean(lt[b]); o = dm <= -0.008 and dt <= -2 and la >= lb and 0.1 <= fr <= 0.6
        if o: nom.append(nm)
        L.append(f'| {nm} | {dm:+.2%}（{dt:.1f}） | {la:.1%}／{lb:.1%} | {fr:.0%} | {"✓" if o else "—"} |')
    head = ('提名：' + '、'.join(nom)) if nom else '兩個變體都不提名'
    L.insert(1, f'**{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
