# M-454：X2 觀察——A 散戶資料時點、B 持股長相、C 因子貢獻、D 與 X1 重疊。判準見 registry_M.md M-454。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
from M127 import _staged

END = pd.Timestamp('2024-11-24')


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
    V = np.asarray(B.F['VALID'], bool); U = np.asarray(B.get('U'), bool) & V
    R4 = np.asarray(B.get('R4M'), np.float64); DH = np.asarray(B.get('DHC250'), np.float64)
    B4 = np.load(LAB / 'cache' / 'M244' / 'B4.npy', mmap_mode='r')
    CA = np.asarray(B.F['CA'], np.float64); Cf = np.asarray(B.get('CAff'), np.float64); af = np.where(CA > 0, Cf / CA, np.nan)
    OA = np.asarray(B.get('OA'), np.float64); OA = np.where(V & (OA > 0), OA * af, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy()
    AMT = np.asarray(B.F['AMT20'], np.float64); odd = (pd.Series(B.sid).str[-1].astype(int) % 2 == 1).to_numpy()
    xs = full.FullSim(engine.load_spec('x_dh5'), B); rd = [t for t in xs.rd if pd.Timestamp('2010-01-01') <= d[t] <= END]
    L = ['# M-454：X2 觀察（2010～2024-11-24）\n']
    # ---- A 時點
    raw = _staged('TaiwanStockHoldingSharesPer', ['date', 'stock_id', 'HoldingSharesLevel', 'people', 'percent'])
    obs = pd.DatetimeIndex(sorted(pd.to_datetime(raw['date'].unique()))); del raw
    wd = pd.Series(obs.dayofweek).value_counts().sort_index()
    gaps = []
    for t in rd:
        lim = d[t - 2]; o = obs[obs <= lim]
        if len(o): gaps.append((t - d.searchsorted(o[-1])))
    gaps = np.array(gaps)
    L += ['## A 散戶資料時點', '集保資料日期星期分布（0＝週一）：' + '、'.join(f'{k}: {v}' for k, v in wd.items()),
          f'換股日與所用最新資料日期的落差（交易日）：最小 {gaps.min()}、中位數 {np.median(gaps):.0f}、最大 {gaps.max()}（所用資料日期一律 ≤ 換股日前 2 個交易日）']
    B4L = np.vstack([np.full((22, N), np.nan, np.float32), np.asarray(B4[:-22])])   # 再延後約一個月（22 交易日）
    t0 = int(d.searchsorted(pd.Timestamp('2010-03-01'))); t1 = int(d.searchsorted(END, side='right')) - 121
    rows = []
    for t in range(t0, t1, 5):
        jj = np.nonzero(U[t])[0]
        f = pd.DataFrame({'r4': R4[t, jj], 'dh': DH[t, jj], 'b4': -np.asarray(B4[t, jj], np.float64), 'b4l': -B4L[t, jj].astype(np.float64)})
        ok = f.notna().all(axis=1).to_numpy(); jj = jj[ok]; f = f[ok].reset_index(drop=True)
        if len(jj) < 200: continue
        pr = f.rank(pct=True); top = lambda cols: (pr[cols].mean(axis=1).rank(pct=True) > 0.9).to_numpy()
        e0 = t + 1; r = np.clip(OAf[min(e0 + 60, T - 1)] / OA[e0] - 1, -0.5, 0.5); bm = np.nanmean(r[U[t] & np.isfinite(OA[e0])])
        rows.append(pd.DataFrame({'t': d[t], 'odd': odd[jj], 'e': r[jj] - bm, 'full': top(['r4', 'dh', 'b4']), 'lag': top(['r4', 'dh', 'b4l']),
                                  'rd': top(['r4', 'dh']), 'rb': top(['r4', 'b4']), 'db': top(['dh', 'b4'])}))
    D = pd.concat(rows, ignore_index=True).dropna(subset=['e'])
    sets = {'探索：奇數 2010–15': D[D.odd & (D.t <= '2015-12-31')], '確認：偶數 2010–2024-11': D[~D.odd], '全部 2010–2024-11': D}
    L += ['', '| 資料集 | 原版最高十分位 60 日 | 散戶再延後一個月 | 差 |', '|---|---|---|---|']
    for sn, S in sets.items(): L.append(f'| {sn} | {S[S.full].e.mean():+.2%} | {S[S.lag].e.mean():+.2%} | {S[S.lag].e.mean() - S[S.full].e.mean():+.2%} |')
    # ---- C 因子貢獻
    L += ['\n## C 因子貢獻（最高十分位 60 日超額，相對 U 等權）', '| 資料集 | 三因子 | 營收＋距高 | 營收＋散戶 | 距高＋散戶 | 三因子左尾／右尾 | 營收＋距高 左尾／右尾 |', '|---|---|---|---|---|---|---|']
    tl = lambda s: f'{(s.e <= -0.2).mean():.1%}／{(s.e >= 0.3).mean():.1%}'
    for sn, S in sets.items():
        L.append(f'| {sn} | {S[S.full].e.mean():+.2%} | {S[S.rd].e.mean():+.2%} | {S[S.rb].e.mean():+.2%} | {S[S.db].e.mean():+.2%} | {tl(S[S.full])} | {tl(S[S.rd])} |')
    # ---- B 持股長相、D 重疊
    ind = B.P['meta']['industry'].to_numpy(); prev = set(); runs = {}; turn = []; hold_len = []; Brow = []; Drow = []; inds = []
    for a, b in zip(rd[:-1], rd[1:]):
        jj = np.nonzero(U[a])[0]; f = pd.DataFrame({'a': R4[a, jj], 'b': DH[a, jj], 'c': -np.asarray(B4[a, jj], np.float64)}); ok = f.notna().all(axis=1).to_numpy()
        if ok.sum() < 200: continue
        comp = f[ok].rank(pct=True).mean(axis=1).to_numpy(); top = jj[ok][np.argsort(-comp)[:10]]; xl = xs.lists(a)
        ap = pd.Series(AMT[a, jj]).rank(pct=True).to_numpy(); amp = dict(zip(jj, ap))
        for lab, S_ in (('X2 前 10', top), ('X1 主候選', xl)):
            for j in S_: Brow.append((lab, amp.get(j, np.nan), CA[a, j]))
        for j in jj[::7]: Brow.append(('U 全體（抽樣）', amp[j], CA[a, j]))
        inds += list(ind[top]); cur = set(top.tolist())
        if prev: turn.append(len(cur - prev) / 10)
        for j in prev - cur: hold_len.append(runs.pop(j))
        for j in cur: runs[j] = runs.get(j, 0) + 1
        prev = cur
        e0, e1 = a + 1, b + 1; r = np.clip(OAf[e1] / OA[e0] - 1, -0.5, 0.5); bm = np.nanmean(r[U[a] & np.isfinite(OA[e0])]); sx = set(xl.tolist())
        for j in cur | sx:
            g = '兩者皆選' if (j in cur and j in sx) else ('只 X2' if j in cur else '只 X1')
            Drow.append((d[a], g, r[j] - bm))
    Bd = pd.DataFrame(Brow, columns=['g', 'amtp', 'px'])
    L += ['\n## B 持股長相（換股日，無略過）', '| 組 | 成交金額 U 內百分位 中位數 | 低於 20 百分位比例 | 股價中位數 |', '|---|---|---|---|']
    for g, s in Bd.groupby('g'): L.append(f'| {g} | {s.amtp.median():.0%} | {(s.amtp < 0.2).mean():.1%} | {s.px.median():.1f} |')
    ic = pd.Series(inds).value_counts(normalize=True).head(5)
    L.append('產業前 5 名（現況標籤，非時點）：' + '、'.join(f'{k} {v:.0%}' for k, v in ic.items()))
    L.append(f'每月換股比例 平均 {np.mean(turn):.0%}；平均連續持有 {np.mean(hold_len):.1f} 個月（中位數 {np.median(hold_len):.0f}）')
    Dd = pd.DataFrame(Drow, columns=['t', 'g', 'e']).dropna(); nmon = Dd.t.nunique()
    L += ['\n## D 與 X1 主候選重疊（下月開盤 → 開盤超額）', '| 組 | 每月平均檔數 | 平均超額 | 中位數 | 左尾 ≤ −20% | 右尾 ≥ +30% |', '|---|---|---|---|---|---|']
    for g in ('兩者皆選', '只 X2', '只 X1'):
        s = Dd[Dd.g == g]; L.append(f'| {g} | {len(s) / nmon:.1f} | {s.e.mean():+.2%} | {s.e.median():+.2%} | {(s.e <= -0.2).mean():.1%} | {(s.e >= 0.3).mean():.1%} |')
    return dict(summary='\n'.join(L) + '\n', headline='X2 觀察（描述）', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
