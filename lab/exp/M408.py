# M-408：RSI14／W%R14／ROC12／MA20 乖離 在日、週、月 K 的預測力；日 K 5 倍根數對照週 K。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
from M403 import nw

HS = [5, 20, 60, 120]


def ind(C, H, L, n_rsi, n_wr, n_roc, n_ma):
    d = C.diff(); up = d.clip(lower=0); dn = (-d).clip(lower=0)
    au = up.ewm(alpha=1 / n_rsi, adjust=False, min_periods=n_rsi).mean(); ad = dn.ewm(alpha=1 / n_rsi, adjust=False, min_periods=n_rsi).mean()
    rsi = 100 - 100 / (1 + au / ad)
    hh = H.rolling(n_wr, min_periods=n_wr).max(); ll = L.rolling(n_wr, min_periods=n_wr).min(); wr = 100 * (C - ll) / (hh - ll).where(hh > ll)
    roc = C / C.shift(n_roc) - 1; ma = C / C.rolling(n_ma, min_periods=n_ma).mean() - 1
    return {'RSI': rsi, 'W%R': wr, 'ROC': roc, '乖離': ma}


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T = len(d)
    fs = full.FullSim(engine.load_spec('x_dh5'), B); U, OA = fs.U, fs.OA
    V = np.asarray(B.F['VALID'], bool)
    C = pd.DataFrame(np.asarray(B.get('CAff'), np.float64), index=d)
    H = pd.DataFrame(np.where(V, np.asarray(B.F['HA'], np.float64), np.nan), index=d); L_ = pd.DataFrame(np.where(V, np.asarray(B.F['LA'], np.float64), np.nan), index=d)
    Cv = C.where(V)
    out = {}
    out['日'] = ind(Cv.ffill(), H.ffill(), L_.ffill(), 14, 14, 12, 20)
    out['日×5'] = ind(Cv.ffill(), H.ffill(), L_.ffill(), 70, 70, 60, 100)
    for nm, rule in (('週', 'W-FRI'), ('月', 'ME')):
        c = Cv.resample(rule).last().ffill(); h = H.resample(rule).max().ffill(); l = L_.resample(rule).min().ffill()
        out[nm] = ind(c, h, l, 14, 14, 12, 20)
    RD = [i for i in sorted(fs.rd) if pd.Timestamp('2005-02-01') <= d[i] <= pd.Timestamp('2024-12-31') and i + 121 < T]
    acc = {}
    for i in RD:
        t0 = d[i]
        fx = {}
        for h in HS:
            o = OA[i + 1 + h].copy(); bad = ~(o > 0); o[bad] = C.values[i + 1 + h][bad]
            with np.errstate(all='ignore'): r = o / OA[i + 1] - 1
            ok = U[i] & (OA[i + 1] > 0) & np.isfinite(r); x = np.full(len(r), np.nan); x[ok] = r[ok] - r[ok].mean(); fx[h] = x
        for fr, D in out.items():
            if fr in ('日', '日×5'): row = {k: v.iloc[i - 1].to_numpy() for k, v in D.items()}   # 前一交易日收盤
            else:
                any_ = next(iter(D.values())); idx = any_.index[any_.index < t0.normalize() - (pd.Timedelta(days=0) if fr == '月' else pd.Timedelta(days=0))]
                # 只用已完成的 K：週＝取樣日前最後一個「週五 < 取樣日」；月＝取樣日前的月底
                k = idx[-1] if fr == '月' else idx[idx <= t0 - pd.Timedelta(days=1)][-1]
                if fr == '週' and k >= t0 - pd.Timedelta(days=t0.weekday() + 1) + pd.Timedelta(days=0) and t0.weekday() < 4: k = idx[idx < k][-1]
                row = {kk: v.loc[k].to_numpy() for kk, v in D.items()}
            for nm, f in row.items():
                for h in HS:
                    m = np.isfinite(f) & np.isfinite(fx[h])
                    if m.sum() < 100: continue
                    a = pd.Series(f[m]).rank(pct=True).to_numpy(); y = fx[h][m]
                    ic = pd.Series(a).corr(pd.Series(y), method='spearman')
                    acc.setdefault((nm, fr, h), []).append((ic, y[a > 0.8].mean() - y[a <= 0.2].mean()))
    names = ['RSI', 'W%R', 'ROC', '乖離']; frs = ['日', '週', '月', '日×5']
    Lx = ['# M-408：同一指標在日／週／月 K 的預測力（U 內全部代碼，2005-02～2024-12，每月取樣）\n',
          '日、週、月＝RSI14、W%R14、ROC12、MA20 乖離（同根數）；日×5＝日 K 用 5 倍根數（RSI70、W%R70、ROC60、MA100），對照週 K 的回看長度。\n',
          '## IC（Spearman 平均，括號為 t）\n| 指標 | 持有 | ' + ' | '.join(frs) + ' | 最強 |\n|' + '---|' * (len(frs) + 3)]
    S = {}
    for nm in names:
        for h in HS:
            cells = []; best = None
            for fr in frs:
                v = np.array(acc[(nm, fr, h)]); m, t = nw(v[:, 0]); S[(nm, fr, h)] = (m, t, np.nanmean(v[:, 1]))
                cells.append(f'{m:+.3f}（{t:.1f}）')
            cand = {fr: S[(nm, fr, h)] for fr in ('日', '週', '月')}
            bf = max(cand, key=lambda k: abs(cand[k][0]))
            Lx.append(f'| {nm} | {h} 日 | ' + ' | '.join(cells) + f' | {bf} |')
    Lx.append('\n## 前 1/5 − 後 1/5 超額\n| 指標 | 持有 | ' + ' | '.join(frs) + ' |\n|' + '---|' * (len(frs) + 2))
    for nm in names:
        for h in HS: Lx.append(f'| {nm} | {h} 日 | ' + ' | '.join(f'{S[(nm, fr, h)][2]:+.2%}' for fr in frs) + ' |')
    # 判讀
    J = []
    for nm in names:
        for h in HS:
            dd, ww, mm, d5 = (S[(nm, f, h)] for f in frs)
            hi = [f for f, v in (('週', ww), ('月', mm)) if abs(v[0]) - abs(dd[0]) >= 0.01 and abs(v[1]) >= 2]
            same = abs(abs(d5[0]) - abs(ww[0])) < 0.01
            J.append(f'| {nm} | {h} 日 | {"、".join(hi) or "否"} | {"是" if same else "否"}（日×5 {d5[0]:+.3f} vs 週 {ww[0]:+.3f}） |')
    Lx.append('\n## 判讀\n| 指標 | 持有 | 週／月比日強（|IC| 高 ≥ 0.01 且 |t| ≥ 2） | 差別來自回看長度（日×5 ≈ 週） |\n|---|---|---|---|')
    Lx += J
    return dict(summary='\n'.join(Lx) + '\n', headline='日／週／月 K 技術因子比較', n_variants=0)
