# M-483：X1 主候選健康檢查——單一路徑分布重算門檻並定監控規則。判準見 registry_M.md M-483。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full

END = '2026-11-13'; RES = pd.Timestamp('2024-12-31'); NP = 100; NDET = 20; NST = 200


def roll(ex, n):
    """滾動 n 日連乘超額（numpy，日報酬 → 累計）。"""
    c = np.concatenate([[0.0], np.cumsum(np.log1p(ex))]); out = np.full(len(ex), np.nan)
    out[n - 1:] = np.expm1(c[n:] - c[:-n]); return out


def fire(v, thr, N, cool_m=6):
    """v：月底值序列；低於 thr 連續 N 次 → 觸發，之後冷卻 cool_m 個月。回傳觸發的月序號。"""
    c = 0; hits = []; cool = -1
    for i, x in enumerate(v):
        c = c + 1 if (np.isfinite(x) and x < thr) else 0
        if c >= N and i > cool: hits.append(i); cool = i + cool_m; c = 0
    return hits


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates)
    xs = full.FullSim(engine.load_spec('x_dh5'), B)
    PX = [xs.path(p, 1000, end=END)[0] for p in range(NP)]
    LG = xs.path(0, 1000, end=END, skip=0.0, offset=False)[0]          # 帳本口徑（skip 0、不錯開）
    idx = LG.index
    tr = B.P['index']['TAIEX_TR'].reindex(d).ffill().pct_change().reindex(idx).fillna(0).to_numpy()
    ser = {'帳本': LG.reindex(idx).fillna(0).to_numpy()}
    for p, s in enumerate(PX): ser[f'p{p}'] = s.reindex(idx).fillna(0).to_numpy()
    EX = {k: v - tr for k, v in ser.items()}
    mpos = pd.Series(np.arange(len(idx)), index=idx).groupby(idx.to_period('M')).last().to_numpy()
    mdates = idx[mpos]; resm = mdates <= RES
    R12 = {k: roll(v, 252)[mpos] for k, v in EX.items()}; R6 = {k: roll(v, 126)[mpos] for k, v in EX.items()}
    paths = [f'p{p}' for p in range(NP)]

    def pooled(R, q): return np.nanquantile(np.concatenate([R[k][resm] for k in paths]), q)
    thr5, thr10 = pooled(R12, .05), pooled(R12, .10); w5 = pooled(R6, .05)
    per = np.array([np.nanquantile(R12[k][resm], .05) for k in paths]); led5 = np.nanquantile(R12['帳本'][resm], .05)

    # 誤報（研究期）
    def fa(k, thr, N): return fire(R12[k][resm], thr, N)
    tab = []
    for pq, thr in (('5%', thr5), ('10%', thr10)):
        for N in (1, 2, 3):
            hl = fa('帳本', thr, N); hp = [len(fa(k, thr, N)) for k in paths]
            aft = []
            for i in hl:
                t0 = mpos[i]; a = np.prod(1 + ser['帳本'][t0 + 1:t0 + 127]) - 1; b = np.prod(1 + EX['帳本'][t0 + 1:t0 + 127]) - 1; aft.append((a, b))
            tab.append(dict(門檻=f'第 {pq}（{thr:+.1%}）', 連續=N, 帳本觸發=len(hl), 帳本觸發月='、'.join(str(mdates[i])[:7] for i in hl) or '—',
                            觸發後6月報酬=np.mean([a for a, b in aft]) if aft else np.nan, 觸發後6月超額=np.mean([b for a, b in aft]) if aft else np.nan,
                            路徑觸發中位=np.median(hp), 路徑觸發P90=np.quantile(hp, .9), 路徑零觸發比例=np.mean(np.array(hp) == 0)))
    FA = pd.DataFrame(tab)

    # 偵測力：alpha 歸零（每條序列扣自己研究期平均日超額）
    rng = np.random.default_rng(3); nres = int((idx <= RES).sum())
    starts = rng.choice(np.arange(300, nres - 520), NST)
    det_keys = ['帳本'] + paths[:NDET]; dt = []
    for pq, thr in (('5%', thr5), ('10%', thr10)):
        for N in (1, 2, 3):
            res = {}
            for k in det_keys:
                e = EX[k]; al = e[:nres][e[:nres] != 0].mean() if k != '帳本' else e[:nres].mean(); lags = []
                for s0 in starts:
                    e2 = e.copy(); e2[s0:] -= al; v = roll(e2, 252)[mpos]
                    mi = np.where(mpos > s0)[0][:24]; h = fire(v[mi], thr, N)
                    lags.append((mpos[mi[h[0]]] - s0) / 21 if h else np.nan)
                res[k] = np.array(lags)
            lp = np.concatenate([res[k] for k in paths[:NDET]])
            dt.append(dict(門檻=pq, 連續=N, 帳本偵測率=np.isfinite(res['帳本']).mean(), 帳本延遲中位=np.nanmedian(res['帳本']),
                           路徑偵測率=np.isfinite(lp).mean(), 路徑延遲中位=np.nanmedian(lp)))
    DT = pd.DataFrame(dt)

    m = FA[(FA.門檻.str.startswith('第 5%')) & (FA.連續 == 3)].iloc[0]; dm = DT[(DT.門檻 == '5%') & (DT.連續 == 3)].iloc[0]
    c1 = m.帳本觸發 <= 2 and m.路徑觸發中位 <= 2; c2 = dm.帳本偵測率 >= .8 and dm.路徑偵測率 >= .8; ok = c1 and c2

    def now(R, k, when): return R[k][np.where(mdates <= pd.Timestamp(when))[0][-1]]
    lastv = {k: roll(EX[k], 252)[-1] for k in ['帳本'] + paths}
    L = [f'# M-483：X1 主候選健康檢查——單一路徑門檻（12 個月超額、月底、連續 3 次、冷卻 6 個月）\n',
         f'**結論：{"通過，定為監控規則" if ok else "不通過"}**（①誤報 {"✓" if c1 else "✗"} ②偵測 {"✓" if c2 else "✗"}）\n',
         f'- 門檻（② 100 條路徑月底值合併，研究期 2005～2024）：第 5 百分位 **{thr5:+.1%}**、第 10 百分位 {thr10:+.1%}（O-094 平均路徑 −2.2%）',
         f'- 各路徑自身第 5 百分位：中位 {np.median(per):+.1%}、範圍 {per.min():+.1%}～{per.max():+.1%}；帳本自身 {led5:+.1%}',
         f'- 6 個月超額「回撤警示」門檻（只標記）：{w5:+.1%}（O-094 −5.5%）',
         f'- ① 誤報：帳本 {m.帳本觸發} 次（{m.帳本觸發月}）、路徑中位 {m.路徑觸發中位:.0f} 次（P90 {m.路徑觸發P90:.0f}）；判準 ≤ 2',
         f'- ② 偵測（alpha 歸零後 24 個月）：帳本 {dm.帳本偵測率:.0%}（延遲中位 {dm.帳本延遲中位:.1f} 月）、路徑 {dm.路徑偵測率:.0%}（{dm.路徑延遲中位:.1f} 月）；判準 ≥ 80%',
         f'- 目前：帳本 12 月超額 2026-10 月底 {now(R12, "帳本", "2026-10-31"):+.1%}、2026-11-13 {lastv["帳本"]:+.1%}；路徑中位 {np.median([lastv[k] for k in paths]):+.1%}。'
         f'帳本 6 月超額 2026-10 月底 {now(R6, "帳本", "2026-10-31"):+.1%}',
         '\n## 誤報（研究期 2005～2024）', FA.to_markdown(index=False, floatfmt='+.3f'),
         f'\n## 偵測力（{NST} 個起點；路徑取前 {NDET} 條）', DT.to_markdown(index=False, floatfmt='.2f')]
    rec = mdates >= pd.Timestamp('2025-06-01')
    cur = pd.DataFrame({'帳本 12月超額': R12['帳本'][rec], '路徑中位 12月超額': np.nanmedian(np.vstack([R12[k][rec] for k in paths]), 0),
                        '帳本 6月超額': R6['帳本'][rec], '路徑中位 6月超額': np.nanmedian(np.vstack([R6[k][rec] for k in paths]), 0)},
                       index=[str(x)[:10] for x in mdates[rec]])
    L += ['\n## 近期月底（2025-06 起；2026-11 為 11-13 的部分月）', cur.to_markdown(floatfmt='+.3f')]
    yr = pd.Series(R12['帳本'][resm], index=mdates[resm]).groupby(mdates[resm].year).min()
    L += ['\n## 帳本 12 月超額 每年最低月底值（研究期）', ' '.join(f'{y}: {v:+.1%}' for y, v in yr.dropna().items())]
    series = {'帳本12月超額': pd.Series(R12['帳本'], index=mdates), '路徑中位12月超額': pd.Series(np.nanmedian(np.vstack([R12[k] for k in paths]), 0), index=mdates)}
    return dict(summary='\n'.join(L) + '\n', series=series, n_variants=0,
                headline=('通過' if ok else '不通過') + f'（門檻 {thr5:+.1%}；帳本誤報 {m.帳本觸發}、偵測 {dm.帳本偵測率:.0%}）')


if __name__ == '__main__':
    print(main()['summary'])
