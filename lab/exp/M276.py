# M-276：月換股 X 持股中強勢／弱勢比例與選入時技術特徵（描述性＋訊號提名；奇數代碼 2005–2024）。
# 執行：python lab/core/run.py M-276
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import M272
from M271 import auc

FN = {'ma20': '收盤 ÷ 20 日均線', 'ma60': '收盤 ÷ 60 日均線', 'ma200': '收盤 ÷ 200 日均線', 'sl20': '20 日均線 5 日斜率', 'align': '均線多頭排列',
      'r5': '5 日報酬', 'r20': '20 日報酬', 'r60': '60 日報酬', 'r120': '120 日報酬', 'rsi': 'RSI14',
      'wr': 'W%R50（低＝貼高）', 'h250': '收盤 ÷ 250 日最高', 'nh': '創 250 日新高', 'streak': '連續貼高天數', 'ru': '距 200 日低點漲幅',
      'atrp': 'ATR%', 'atrc': 'ATR 收縮', 'bbw': '布林帶寬', 'body': 'K 棒實體 ÷ ATR', 'ush': '上影線 ÷ ATR', 'cl': '收盤在當日區間位置',
      'v1': '當日成交額 ÷ 20 日平均', 'v20': '20 日 ÷ 120 日成交額', 'amt': '成交額規模', 'mdd60': '前 60 日最大回撤', 'gap': '進場跳空（進場時才知）'}


def block_p(x, nb=2000, blk=12, seed=276):
    x = np.asarray(x); n = len(x); rng = np.random.default_rng(seed); k = int(np.ceil(n / blk)); out = []
    for _ in range(nb):
        st = rng.integers(0, n - blk + 1, k); idx = np.concatenate([np.arange(s, s + blk) for s in st])[:n]; out.append(x[idx].mean())
    return float((np.array(out) > 0).mean())


def main():
    C = M272.Ctx(); S, d, B = C.S, C.d, C.B
    Z, _ = M272.collect(C, C.odd, 2005, 2024); Z = Z[Z.g == 'X'].dropna(subset=['e1']).copy()
    OA, HA, LA, CA = (np.asarray(B.F[k], np.float64) for k in ('OA', 'HA', 'LA', 'CA'))
    ATR = np.asarray(B.F['ATR'], np.float64); AMT = np.asarray(B.P['AMT'], np.float64); AMT20 = np.asarray(B.F['AMT20V'], np.float64)
    df = pd.DataFrame(CA); MA = {w: df.rolling(w, min_periods=int(w * 0.7)).mean().to_numpy() for w in (5, 20, 60, 200)}
    SD20 = df.rolling(20, min_periods=14).std().to_numpy()
    dlt = df.diff(); up = dlt.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(); dn = (-dlt.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    RSI = (100 - 100 / (1 + up / dn)).to_numpy()
    A20 = pd.DataFrame(AMT).rolling(20, min_periods=10).mean().to_numpy(); A120 = pd.DataFrame(AMT).rolling(120, min_periods=60).mean().to_numpy()
    feats = []
    with np.errstate(all='ignore'):
        for t_date, g in Z.groupby('t'):
            t = d.get_loc(t_date); j = g.j.to_numpy(); c = CA[t, j]
            w = CA[t - 199:t + 1, j]; Wr = S.W[t - 120:t + 1, j]
            stk = np.array([int(np.argmax(~(Wr[::-1, q] < 20))) if (~(Wr[::-1, q] < 20)).any() else 121 for q in range(len(j))], float)
            rng_ = HA[t, j] - LA[t, j]
            f = dict(ma20=c / MA[20][t, j], ma60=c / MA[60][t, j], ma200=c / MA[200][t, j], sl20=MA[20][t, j] / MA[20][t - 5, j] - 1,
                     align=((MA[5][t, j] > MA[20][t, j]) & (MA[20][t, j] > MA[60][t, j])).astype(float),
                     r5=c / CA[t - 5, j] - 1, r20=c / CA[t - 20, j] - 1, r60=c / CA[t - 60, j] - 1, r120=c / CA[t - 120, j] - 1, rsi=RSI[t, j],
                     wr=S.W[t, j].astype(float), h250=c / np.nanmax(HA[t - 249:t + 1, j], 0), nh=(c >= np.nanmax(CA[t - 249:t + 1, j], 0)).astype(float),
                     streak=stk, ru=c / np.nanmin(w, 0) - 1, atrp=ATR[t, j] / c, atrc=ATR[t, j] / ATR[t - 20, j], bbw=SD20[t, j] / MA[20][t, j],
                     body=(c - OA[t, j]) / ATR[t, j], ush=(HA[t, j] - np.maximum(OA[t, j], c)) / ATR[t, j], cl=np.where(rng_ > 0, (c - LA[t, j]) / rng_, 0.5),
                     v1=AMT[t, j] / A20[t, j], v20=A20[t, j] / A120[t, j], amt=AMT20[t, j],
                     mdd60=np.nanmin(CA[t - 59:t + 1, j] / np.fmax.accumulate(np.nan_to_num(CA[t - 59:t + 1, j]), 0) - 1, 0),
                     gap=OA[t + 1, j] / c - 1)
            feats.append(pd.DataFrame(f, index=g.index))
    Z = Z.join(pd.concat(feats)); Z['yr'] = Z.t.dt.year; Z['strong'] = Z.e1 > 0
    for f in FN: Z[f + '_p'] = Z.groupby('t')[f].rank(pct=True)
    L = ['# M-276：月換股 X 持股的強弱比例與選入時技術特徵（奇數代碼 2005–2024）\n']
    L.append('強勢＝1 個月超額（相對 U 等權）> 0；弱勢＝< 0。特徵轉為同月 X 候選內百分位。\n')
    n = len(Z); st = Z.strong.mean()
    L.append(f'## 一、強弱比例\n\n- 持股月 {n:,} 筆、{Z.t.nunique()} 個月（奇數代碼每月中位數 {Z.groupby("t").size().median():.0f} 檔；全部代碼約為兩倍）')
    L.append(f'- **強勢 {st:.0%}、弱勢 {1 - st:.0%}**；1 個月超額平均 {Z.e1.mean() * 100:+.2f}pt、中位數 {Z.e1.median() * 100:+.2f}pt；原始報酬 > 0 的比例 {(Z.r1 > 0).mean():.0%}')
    yr = Z.groupby('yr').strong.mean()
    L.append(f'- 逐年強勢比例：最低 {yr.min():.0%}（{yr.idxmin()}）、最高 {yr.max():.0%}（{yr.idxmax()}）、中位數 {yr.median():.0%}')
    bins = [-np.inf, -0.15, -0.05, 0.05, 0.15, np.inf]; lab = ['≤ −15pt', '−15～−5', '−5～+5', '+5～+15', '≥ +15pt']
    ct = pd.cut(Z.e1, bins, labels=lab).value_counts(normalize=True).reindex(lab)
    L.append('\n| 1 個月超額 | ' + ' | '.join(lab) + ' |'); L.append('|' + '---|' * 6); L.append('| 比例 | ' + ' | '.join(f'{x:.0%}' for x in ct) + ' |')
    pos = Z.e1.clip(lower=0); top = Z.e1 >= Z.e1.quantile(0.9)
    L.append(f'\n- 超額最高 10% 的持股，貢獻了全部正超額的 {pos[top].sum() / pos.sum():.0%}；全部超額總和中，最高 10% 占 {Z.e1[top].sum() / Z.e1.sum():.0%}')
    # 特徵
    L.append('\n## 二、選入時技術特徵（強對弱）\n')
    L.append('| 特徵 | 強 中位數 | 弱 中位數 | AUC | 逐年同向 | 有利三分位 − 不利三分位 | P | 左尾 有利／不利 | 右尾 有利／不利 | 判讀 |')
    L.append('|' + '---|' * 10)
    nom = []; y = Z.strong.to_numpy()
    for f, nm in FN.items():
        x = Z[f + '_p'].to_numpy(); A = auc(y, x)
        if not np.isfinite(A): continue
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
        fmt = (lambda v: f'{v:+.1%}') if f in ('r5', 'r20', 'r60', 'r120', 'ru', 'mdd60', 'gap', 'sl20') else (lambda v: f'{v:.2f}' if abs(v) < 1e5 else f'{v / 1e6:.0f}M')
        L.append(f'| {nm} | {fmt(np.nanmedian(Z[Z.strong][f]))} | {fmt(np.nanmedian(Z[~Z.strong][f]))} | {A:.2f} | {sh:.0%} | {spr * 100:+.2f}pt（{"高" if dir_ > 0 else "低"}者有利） | {p:.2f} | '
                 f'{lt1:.1%}／{lt0:.1%} | {rt1:.1%}／{rt0:.1%} | {"✓ 提名" if ok else ""} |')
    nom = sorted(nom, reverse=True)[:2]
    head = f'強勢 {st:.0%}／弱勢 {1 - st:.0%}；提名：' + ('、'.join(f'{nm}（{"高" if dr > 0 else "低"}者有利，三分位差 {s * 100:+.1f}pt）' for s, nm, dr in nom) if nom else '無')
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
