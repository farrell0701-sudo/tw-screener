# M-277：X 持股強弱——過去資訊對比、週線、月線特徵（描述性＋訊號提名；奇數代碼 2005–2024；方法同 M-276）。
# 執行：python lab/core/run.py M-277
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import M272, M120
from M271 import auc
from M276 import block_p

FN = {'z20': '20 日報酬 z 值（相對自身 250 日）', 'atr_rel': 'ATR% ÷ 自身 250 日中位數', 'amt_rel': '20 日成交額 ÷ 自身 250 日中位數',
      'bbw_rel': '布林帶寬 ÷ 自身 250 日中位數', 'r3': 'R3 營收年增加速', 'prevpk': '收盤 ÷ 前一波高點（前 250～500 日最高）',
      'w10': '上週收盤 ÷ 10 週均線', 'w20': '上週收盤 ÷ 20 週均線', 'wup': '連續上漲週數', 'wbody': '上週實體 ÷ 週振幅', 'wush': '上週上影線 ÷ 週振幅',
      'w4h': '上週收盤 ÷ 前 4 週最高', 'mturn': '收盤 ÷ 個股正常轉折線（月）', 'mbody': '上月實體 ÷ 月振幅', 'mush': '上月上影線 ÷ 月振幅',
      'mup': '連續上漲月數', 'm5': '上月收盤 ÷ 5 個月均線', 'm10': '上月收盤 ÷ 10 個月均線', 'mh': '收盤 ÷ 上月最高'}


def agg(B, freq):
    """還原日 K → 週／月 K；回傳 (各期 O,H,L,C 陣列, 每日所屬期別序號)。"""
    d = B.dates; per = d.to_period(freq); codes = pd.factorize(per)[0]
    V = np.asarray(B.F['VALID'], bool); out = {}
    for k in ('OA', 'HA', 'LA', 'CA'):
        X = pd.DataFrame(np.where(V, np.asarray(B.F[k], np.float64), np.nan)); g = X.groupby(codes)
        out[k] = (g.first() if k == 'OA' else g.max() if k == 'HA' else g.min() if k == 'LA' else g.last()).to_numpy()
    return out, codes


def main():
    C = M272.Ctx(); S, d, B = C.S, C.d, C.B
    Z, _ = M272.collect(C, C.odd, 2005, 2024); Z = Z[Z.g == 'X'].dropna(subset=['e1']).copy()
    CA = np.asarray(B.F['CA'], np.float64); HA = np.asarray(B.F['HA'], np.float64); ATR = np.asarray(B.F['ATR'], np.float64)
    AMT20 = np.asarray(B.F['AMT20V'], np.float64)
    df = pd.DataFrame(CA); r20 = (df / df.shift(20) - 1)
    z20 = ((r20 - r20.rolling(250, min_periods=120).mean()) / r20.rolling(250, min_periods=120).std()).to_numpy()
    atrp = pd.DataFrame(ATR / CA); atr_rel = (atrp / atrp.rolling(250, min_periods=120).median()).to_numpy()
    am = pd.DataFrame(AMT20); amt_rel = (am / am.rolling(250, min_periods=120).median()).to_numpy()
    bb = df.rolling(20, min_periods=14).std() / df.rolling(20, min_periods=14).mean(); bbw_rel = (bb / bb.rolling(250, min_periods=120).median()).to_numpy()
    R3 = M120.rev_factors()['R3 年增加速']; R3.columns = R3.columns.astype(str)
    W, wc = agg(B, 'W'); M, mc = agg(B, 'M')
    Wc = pd.DataFrame(W['CA']); W10 = Wc.rolling(10, min_periods=8).mean().to_numpy(); W20 = Wc.rolling(20, min_periods=16).mean().to_numpy()
    Mc = pd.DataFrame(M['CA']); M5 = Mc.rolling(5, min_periods=4).mean().to_numpy(); M10 = Mc.rolling(10, min_periods=8).mean().to_numpy()
    def consec_up(X, k, j):
        out = np.zeros(len(j))
        for q, jj in enumerate(j):
            n = 0; i = k
            while i >= 1 and np.isfinite(X[i, jj]) and np.isfinite(X[i - 1, jj]) and X[i, jj] > X[i - 1, jj]: n += 1; i -= 1
            out[q] = n
        return out
    feats = []
    with np.errstate(all='ignore'):
        for t_date, g in Z.groupby('t'):
            t = d.get_loc(t_date); j = g.j.to_numpy(); c = CA[t, j]
            mo = t_date.to_period('M') - 1
            r3 = R3.loc[mo].reindex(B.keys[j]).to_numpy(np.float64) if mo in R3.index else np.full(len(j), np.nan)
            pk = np.nanmax(HA[max(0, t - 499):t - 249, j], 0) if t >= 260 else np.full(len(j), np.nan)
            kw = wc[t] - 1; km = mc[t] - 1                                     # 上一個完整週／月
            wr = W['HA'][kw, j] - W['LA'][kw, j]; mr = M['HA'][km, j] - M['LA'][km, j]
            line = (np.fmax(M['HA'][km, j], M['HA'][km - 1, j]) + np.fmin(M['LA'][km, j], M['LA'][km - 1, j])) / 2
            f = dict(z20=z20[t, j], atr_rel=atr_rel[t, j], amt_rel=amt_rel[t, j], bbw_rel=bbw_rel[t, j], r3=r3, prevpk=c / pk,
                     w10=W['CA'][kw, j] / W10[kw, j], w20=W['CA'][kw, j] / W20[kw, j], wup=consec_up(W['CA'], kw, j),
                     wbody=np.where(wr > 0, (W['CA'][kw, j] - W['OA'][kw, j]) / wr, 0),
                     wush=np.where(wr > 0, (W['HA'][kw, j] - np.fmax(W['OA'][kw, j], W['CA'][kw, j])) / wr, 0),
                     w4h=W['CA'][kw, j] / np.nanmax(W['HA'][kw - 4:kw, j], 0),
                     mturn=c / line, mbody=np.where(mr > 0, (M['CA'][km, j] - M['OA'][km, j]) / mr, 0),
                     mush=np.where(mr > 0, (M['HA'][km, j] - np.fmax(M['OA'][km, j], M['CA'][km, j])) / mr, 0),
                     mup=consec_up(M['CA'], km, j), m5=M['CA'][km, j] / M5[km, j], m10=M['CA'][km, j] / M10[km, j], mh=c / M['HA'][km, j])
            feats.append(pd.DataFrame(f, index=g.index))
    Z = Z.join(pd.concat(feats)); Z['yr'] = Z.t.dt.year; Z['strong'] = Z.e1 > 0
    for f in FN: Z[f + '_p'] = Z.groupby('t')[f].rank(pct=True)
    L = ['# M-277：X 持股強弱——過去資訊對比、週線、月線特徵（奇數代碼 2005–2024；方法同 M-276）\n']
    L.append(f'- 持股月 {len(Z):,} 筆；強勢 {Z.strong.mean():.0%}。週、月只用換股日之前已完成的週、月。\n')
    L.append('| 特徵 | 強 中位數 | 弱 中位數 | AUC | 逐年同向 | 有利三分位 − 不利三分位 | P | 左尾 有利／不利 | 右尾 有利／不利 | 判讀 |')
    L.append('|' + '---|' * 10)
    nom = []; y = Z.strong.to_numpy()
    for f, nm in FN.items():
        x = Z[f + '_p'].to_numpy(); A = auc(y, x)
        if not np.isfinite(A): L.append(f'| {nm} | 無資料 | | | | | | | | |'); continue
        dir_ = 1 if A >= 0.5 else -1
        yrs = [np.sign(np.nanmedian(g[g.strong][f + '_p']) - np.nanmedian(g[~g.strong][f + '_p'])) == dir_ for _, g in Z.groupby('yr') if g.strong.sum() >= 10 and (~g.strong).sum() >= 10]
        sh = float(np.mean(yrs)) if yrs else np.nan
        tri = np.where(Z[f + '_p'] > 2 / 3, 2, np.where(Z[f + '_p'] <= 1 / 3, 0, 1)); fav, unf = (2, 0) if dir_ > 0 else (0, 2)
        Zt = Z.assign(tri=tri)
        ser = Zt.groupby('t').apply(lambda g: g[g.tri == fav].e1.mean() - g[g.tri == unf].e1.mean() if (g.tri == fav).any() and (g.tri == unf).any() else np.nan).dropna()
        spr = ser.mean(); p = block_p(ser.values)
        F_, U_ = Zt[Zt.tri == fav], Zt[Zt.tri == unf]
        lt1, lt0 = (F_.r1 <= -0.15).mean(), (U_.r1 <= -0.15).mean(); rt1, rt0 = (F_.r1 >= 0.20).mean(), (U_.r1 >= 0.20).mean()
        ok = abs(A - 0.5) >= 0.05 and sh >= 0.7 and spr >= 0.02 and p >= 0.8 and lt1 <= lt0
        if ok: nom.append((spr, nm, dir_))
        L.append(f'| {nm} | {np.nanmedian(Z[Z.strong][f]):.2f} | {np.nanmedian(Z[~Z.strong][f]):.2f} | {A:.2f} | {sh:.0%} | {spr * 100:+.2f}pt（{"高" if dir_ > 0 else "低"}者有利） | {p:.2f} | '
                 f'{lt1:.1%}／{lt0:.1%} | {rt1:.1%}／{rt0:.1%} | {"✓ 提名" if ok else ""} |')
    nom = sorted(nom, reverse=True)[:2]
    head = '提名：' + ('、'.join(f'{nm}（{"高" if dr > 0 else "低"}者有利，三分位差 {s * 100:+.1f}pt）' for s, nm, dr in nom) if nom else '無')
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
