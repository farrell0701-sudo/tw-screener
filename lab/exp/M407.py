# M-407：營收池持續率、連續月數、出場（掉出營收池）、宣布期反應（驚喜）。奇數 2005–15。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
from M403 import nw

HS = [20, 60, 120]


def main(parity=1, LO='2005-02-01', HI='2015-12-31', tag='M-407'):
    B = Base(); d = pd.DatetimeIndex(B.dates); T = len(d); sid = np.asarray(B.sid).astype(str)
    par = np.array([s[-1].isdigit() and int(s[-1]) % 2 == parity for s in sid])
    fs = full.FullSim(engine.load_spec('x_dh5'), B); U, OA = fs.U, fs.OA
    CA = np.asarray(B.get('CAff'), np.float64); R4 = np.asarray(B.get('R4M'), np.float64); WR = np.asarray(B.get('WR50'), np.float64)
    RDall = sorted(fs.rd); N = R4.shape[1]
    pool, xsel = {}, {}
    for i in RDall:
        ur = U[i] & np.isfinite(R4[i]); rp = np.full(N, np.nan); rp[ur] = pd.Series(R4[i][ur]).rank(pct=True).to_numpy()
        pool[i] = (rp > 0.9) & ur; xsel[i] = pool[i] & (WR[i] < 20)
    streak = {}; prev = np.zeros(N, int)
    for i in RDall: prev = np.where(pool[i], prev + 1, 0); streak[i] = prev.copy()
    RD = [k for k, i in enumerate(RDall) if pd.Timestamp(LO) <= d[i] <= pd.Timestamp(HI) and i + 121 < T and k >= 1]
    def fwd(i, h):
        ent = OA[i + 1]; o = OA[i + 1 + h].copy(); bad = ~(o > 0); o[bad] = CA[i + 1 + h][bad]
        with np.errstate(all='ignore'): r = o / ent - 1
        ok = U[i] & (ent > 0) & np.isfinite(r); x = np.full(N, np.nan); x[ok] = r[ok] - r[ok].mean(); return x
    per = {}  # 持續率
    for k in RD:
        i = RDall[k]; m = pool[i] & par
        for s in (1, 2, 3, 6):
            if k + s < len(RDall): per.setdefault(s, []).append((pool[RDall[k + s]][m]).mean() if m.any() else np.nan)
    SB = [(1, 1), (2, 2), (3, 3), (4, 6), (7, 999)]
    Bres = {(g, b, h): [] for g in ('pool', 'X') for b in range(5) for h in HS}; cnt = {(g, b): 0 for g in ('pool', 'X') for b in range(5)}
    Cres = {(g, h): [] for g in ('stay', 'drop') for h in (20, 60)}; Dres = {(q, h): [] for q in range(3) for h in HS}; Dlo = {q: [] for q in range(3)}
    Dfade = []; rho = []; sdist = []
    for k in RD:
        i = RDall[k]; ip = RDall[k - 1]; X = {h: fwd(i, h) for h in HS}
        m = pool[i] & par; sdist += list(streak[i][m])
        for g, mm in (('pool', m), ('X', xsel[i] & par)):
            for b, (a, z) in enumerate(SB):
                s = mm & (streak[i] >= a) & (streak[i] <= z); cnt[(g, b)] += s.sum()
                for h in HS:
                    v = X[h][s]; v = v[np.isfinite(v)]
                    if len(v): Bres[(g, b, h)].append(v.mean())
        held = xsel[ip] & par
        for g, s in (('stay', held & pool[i]), ('drop', held & ~pool[i])):
            for h in (20, 60):
                v = X[h][s]; v = v[np.isfinite(v)]; Cres[(g, h)].append(v.mean() if len(v) else np.nan)
        # 宣布期反應：上月最後交易日 → 本月換股日
        t0 = d.searchsorted(d[i].replace(day=1)) - 1
        with np.errstate(all='ignore'): rr = CA[i] / CA[t0] - 1
        okr = U[i] & np.isfinite(rr); rx = np.full(N, np.nan); rx[okr] = rr[okr] - rr[okr].mean()
        mm = m & np.isfinite(rx) & np.isfinite(X[60])
        if mm.sum() >= 9:
            q = pd.Series(rx[mm]).rank(pct=True).to_numpy(); tq = np.minimum((q * 3).astype(int), 2); js = np.nonzero(mm)[0]
            r60 = X[60][js]; p10 = np.nanpercentile(X[60][U[i] & np.isfinite(X[60])], 10)
            for qq in range(3):
                for h in HS:
                    v = X[h][js[tq == qq]]; v = v[np.isfinite(v)]
                    if len(v): Dres[(qq, h)].append(v.mean())
                Dlo[qq].append((r60[tq == qq] < p10).mean())
            f = (tq == 0) & (streak[i][js] >= 2)
            if f.any(): Dfade.append(r60[f].mean() - r60[~f].mean())
            w = WR[i][js]; okw = np.isfinite(w)
            if okw.sum() > 5: rho.append(pd.Series(rx[js][okw]).corr(pd.Series(w[okw]), method='spearman'))
    L = [f'# {tag}：營收池持續率、連續月數、出場與宣布期反應（{"奇數" if parity else "偶數"}代碼 {LO[:7]}～{HI[:7]}，{len(RD)} 個月）\n']
    sd = pd.Series(sdist).clip(upper=7).value_counts(normalize=True).sort_index()
    L.append('## A 持續率\n| 幾個月後 | 1 | 2 | 3 | 6 |\n|---|---|---|---|---|\n| 仍在營收池 | ' + ' | '.join(f'{np.nanmean(per[s]):.0%}' for s in (1, 2, 3, 6)) + ' |')
    L.append('\n連續在池月數分布：' + '、'.join(f'{"7+" if k == 7 else k} 個月 {v:.0%}' for k, v in sd.items()) + '\n')
    L.append('## B 連續月數 × 後續超額\n| 組 | 連續月數 | 筆數 | 20 日 | 60 日 | 120 日 |\n|---|---|---|---|---|---|')
    for g in ('pool', 'X'):
        for b, (a, z) in enumerate(SB):
            lab = f'{a}' if a == z else (f'{a}～{z}' if z < 999 else f'{a}+')
            L.append(f'| {"營收池" if g == "pool" else "X 選股"} | {lab} | {cnt[(g, b)]:,} | ' + ' | '.join(f'{np.nanmean(Bres[(g, b, h)]):+.2%}' for h in HS) + ' |')
    L.append('\n## C 出場：上月 X 持股，本月仍在／掉出營收池\n| 組 | 20 日 | 60 日 |\n|---|---|---|')
    for g in ('stay', 'drop'): L.append(f'| {"仍在" if g == "stay" else "掉出"} | ' + ' | '.join(f'{np.nanmean(Cres[(g, h)]):+.2%}' for h in (20, 60)) + ' |')
    dd = np.array(Cres[('drop', 60)]) - np.array(Cres[('stay', 60)]); cm, ct = nw(dd)
    c_nom = cm <= -0.015 and ct <= -2
    L.append(f'\n掉出 − 仍在（60 日）：{cm:+.2%}（t {ct:.1f}）→ **{"提名出場訊號" if c_nom else "不提名"}**\n')
    L.append('## D 宣布期反應（營收池內三分位）\n| 反應 | 20 日 | 60 日 | 120 日 | 60 日左尾率 |\n|---|---|---|---|---|')
    for qq, nm in enumerate(('最低 1/3', '中 1/3', '最高 1/3')):
        L.append(f'| {nm} | ' + ' | '.join(f'{np.nanmean(Dres[(qq, h)]):+.2%}' for h in HS) + f' | {np.nanmean(Dlo[qq]):.1%} |')
    n = min(len(Dres[(0, 60)]), len(Dres[(2, 60)])); dq = np.array(Dres[(0, 60)][:n]) - np.array(Dres[(2, 60)][:n]); dm, dt = nw(dq)
    d_nom = dm <= -0.015 and dt <= -2 and np.nanmean(Dlo[0]) > np.nanmean(Dlo[2])
    fm, ft = nw(Dfade)
    L.append(f'\n最低 − 最高（60 日）：{dm:+.2%}（t {dt:.1f}）→ **{"提名" if d_nom else "不提名"}**；「驚喜消失」（連續 ≥ 2 月且反應最低 1/3）相對其他營收池成員：{fm:+.2%}（t {ft:.1f}）；反應與 W%R50 相關 {np.nanmean(rho):+.2f}\n')
    head = f'C 出場 {"提名" if c_nom else "不提名"}（{cm:+.2%}，t {ct:.1f}）；D 驚喜 {"提名" if d_nom else "不提名"}（{dm:+.2%}，t {dt:.1f}）'
    L.insert(1, f'**{head}**\n')
    return dict(summary='\n'.join(L), headline=head, n_variants=0)
