# M-404／M-404B：T_ld 中段層 × E4 股池——十分位形狀、時間分布、與 X 重疊。描述性。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
import M130
from M403 import nw

HS = [5, 10, 20, 40, 60, 120]


def main(parity=1, confirm=False):
    LO = pd.Timestamp('2005-02-01'); HI = pd.Timestamp('2024-12-31' if confirm else '2015-12-31')
    eras = [('2005–15', LO, pd.Timestamp('2015-12-31')), ('2016–24', pd.Timestamp('2016-01-01'), HI)] if confirm else \
           [('2005–09', LO, pd.Timestamp('2009-12-31')), ('2010–15', pd.Timestamp('2010-01-01'), HI)]
    B = Base(); d = pd.DatetimeIndex(B.dates); T = len(d); keys = np.asarray(B.keys).astype(str); sid = np.asarray(B.sid).astype(str)
    par = np.array([s[-1].isdigit() and int(s[-1]) % 2 == parity for s in sid])
    fs = full.FullSim(engine.load_spec('x_dh5'), B); U, OA = fs.U, fs.OA
    CA = np.asarray(B.get('CAff'), np.float64); TLD = np.asarray(B.get('TLD'), np.float64)
    R4M = np.asarray(B.get('R4M'), np.float64); WR = np.asarray(B.get('WR50'), np.float64)
    E4 = M130.ext_factors(d)['E4 穩定成長']; E4.columns = E4.columns.astype(str)
    RD = [i for i in sorted(fs.rd) if LO <= d[i] <= HI and i + 1 + max(HS) < T]
    dec_x = {k: [] for k in range(10)}; dec_lo = {k: [] for k in range(10)}; dec_hi = {k: [] for k in range(10)}
    P_month = []  # (date, mean excess 60, left, right, path dict, overlap pool, overlap X)
    for i in RD:
        p = d[i].to_period('M') - 1
        if p not in E4.index: continue
        e = E4.loc[p].reindex(keys).to_numpy(np.float64)
        ent = OA[i + 1]
        tl = TLD[i]; uu = U[i] & np.isfinite(tl); tp = np.full(len(keys), np.nan); tp[uu] = pd.Series(tl[uu]).rank(pct=True).to_numpy()
        # X 營收池：U 內上月 R4 前 10%
        r4 = R4M[i]; ur = U[i] & np.isfinite(r4); rp = np.full(len(keys), np.nan); rp[ur] = pd.Series(r4[ur]).rank(pct=True).to_numpy()
        xpool = rp > 0.9; xsel = xpool & (WR[i] < 20)
        m = uu & par & (tp >= 0.3) & (tp <= 0.7) & np.isfinite(e) & (ent > 0)
        js = np.nonzero(m)[0]
        if len(js) < 50: continue
        ex = {}
        for h in HS:
            o = OA[i + 1 + h][js].copy(); bad = ~(o > 0); o[bad] = CA[i + 1 + h][js][bad]
            with np.errstate(all='ignore'): ex[h] = o / ent[js] - 1
        ok = np.isfinite(ex[60]); js = js[ok]; ex = {h: v[ok] for h, v in ex.items()}
        x = ex[60] - ex[60].mean(); p10, p90 = np.percentile(ex[60], [10, 90]); lo, hi = ex[60] < p10, ex[60] > p90
        q = pd.Series(e[js]).rank(pct=True).to_numpy(); dec = np.minimum((q * 10).astype(int) - (q * 10 == np.floor(q * 10)).astype(int), 9).clip(0)
        for k in range(10):
            s = dec == k
            if s.any(): dec_x[k].append(x[s].mean()); dec_lo[k].append(lo[s].mean()); dec_hi[k].append(hi[s].mean())
        top = q > 0.8
        path = {h: np.nanmean(ex[h][top]) - np.nanmean(ex[h]) for h in HS}
        P_month.append(dict(t=d[i], x=x[top].mean(), lo=lo[top].mean(), hi=hi[top].mean(), path=path, n=top.sum(),
                            ovp=xpool[js][top].mean(), ovx=xsel[js][top].mean()))
    DX = np.array([np.mean(dec_x[k]) for k in range(10)]); mid = DX[3:7].mean()
    rho = pd.Series(DX).corr(pd.Series(np.arange(10)), method='spearman')
    U_ = DX[0] - mid >= 0.01 and DX[9] - mid >= 0.01; J_ = DX[9] - DX[8] >= 0.01 and DX[9] - mid >= 0.02
    shape = 'U 型' if U_ else 'J 型（頂端凸起）' if J_ else '單調平滑' if rho >= 0.8 else '平坦／雜亂'
    PM = pd.DataFrame(P_month); m60, t60 = nw(PM.x)
    era_v = []
    for nm, a, b in eras:
        s = PM[(PM.t >= a) & (PM.t <= b)]; era_v.append((nm, *nw(s.x), len(s)))
    lt, rt = PM.lo.mean(), PM.hi.mean(); ovp, ovx = PM.ovp.mean(), PM.ovx.mean()
    path = {h: np.mean([r[h] for r in PM.path]) for h in HS}; front = path[20] / path[60] if path[60] > 0 else np.nan
    passed = m60 >= 0.015 and t60 >= 2 and all(v[1] > 0 for v in era_v) and lt <= 0.12 and ovp <= 0.5
    tag = ('確認' if confirm else '提名') + ('通過' if passed else '不通過')
    L = [f"# M-404{'B' if confirm else ''}：T_ld 中段 × E4 股池（{'偶數' if parity == 0 else '奇數'}代碼 {LO:%Y-%m}～{HI:%Y-%m}）\n",
         f"**{tag}**：P 60 日超額 {m60:+.2%}（t {t60:.1f}）、左尾 {lt:.1%}、右尾 {rt:.1%}、與 X 營收池重疊 {ovp:.1%}；形狀＝{shape}\n",
         f'取樣 {len(PM)} 個月；P 平均每月 {PM.n.mean():.0f} 檔。\n',
         '## 十分位形狀（中段層，60 日超額）\n| 十分位 | 超額 | 左尾 | 右尾 |\n|---|---|---|---|']
    for k in range(10): L.append(f'| D{k + 1} | {DX[k]:+.2%} | {np.mean(dec_lo[k]):.1%} | {np.mean(dec_hi[k]):.1%} |')
    L.append(f'\nD4～D7 平均 {mid:+.2%}；D1 − 中段 {DX[0] - mid:+.2%}；D10 − 中段 {DX[9] - mid:+.2%}；D10 − D9 {DX[9] - DX[8]:+.2%}；Spearman {rho:+.2f} → **{shape}**\n')
    L.append('## 時間分布（P 相對同層平均的累積超額）\n| 日 | ' + ' | '.join(map(str, HS)) + ' |\n|' + '---|' * (len(HS) + 1))
    L.append('| 超額 | ' + ' | '.join(f'{path[h]:+.2%}' for h in HS) + ' |')
    L.append(f'\n第 20 日／第 60 日 = {front:.0%}（≥ 60% 為前段集中）\n')
    L.append(f'## 分期\n| 期間 | P 60 日超額 | t | 月數 |\n|---|---|---|---|')
    for nm, mm, tt, n in era_v: L.append(f'| {nm} | {mm:+.2%} | {tt:.1f} | {n} |')
    L.append(f'\n## 與 X 重疊\nP 成員屬於 X 營收池（R4 前 10%）{ovp:.1%}；屬於 X 選股（∩ W%R50 < 20）{ovx:.1%}\n')
    return dict(summary='\n'.join(L), headline=f'{tag}：{m60:+.2%}（t {t60:.1f}），{shape}，重疊 {ovp:.0%}', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
