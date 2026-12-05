# M-439：X 近年相對變弱——台積電權重 vs 擁擠。判準見 registry_M.md M-439。
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E
from panel import twdata_path

START, END = pd.Timestamp('2005-01-01'), pd.Timestamp('2024-12-31')
PER = (('2005–15', '2005', '2015'), ('2016–20', '2016', '2020'), ('2021–24', '2021', '2024'))


def ols(y, x):
    X = np.column_stack([np.ones(len(x)), x]); b, *_ = np.linalg.lstsq(X, y, rcond=None); e = y - X @ b
    s2 = e @ e / (len(y) - 2); se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X))); return b[0], b[0] / se[0], b[1]


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); dd = d[(d >= START) & (d <= END)]
    sim = full.FullSim(engine.load_spec('x_dh5'), B)
    X = E.path_mean(sim.run(100, seed_base=1000, end=str(END.date()))['paths']).reindex(dd).fillna(0.0)
    tr = B.P['index']['TAIEX_TR'].reindex(d).ffill(); trr = tr.pct_change()
    V = np.asarray(B.F['VALID'], bool); CA = pd.DataFrame(np.where(V, np.asarray(B.get('CAff'), np.float64), np.nan), index=d)
    sid = pd.Series(B.sid); j2330 = int(np.nonzero(sid.values == '2330')[0][0])
    r2330 = CA[j2330].pct_change(fill_method=None).fillna(0.0)
    m = pd.read_parquet(twdata_path() / 'derived' / 'security_master.parquet'); twse = set(m.loc[m.market_current == 'twse', 'stock_id'].astype(str))
    fs = [f for f in sorted(glob.glob(str(twdata_path() / 'staged' / 'TaiwanStockMarketValue' / '*.parquet'))) if 2004 <= int(Path(f).stem) <= 2024]
    mv = pd.concat([pd.read_parquet(f) for f in fs]); mv['date'] = pd.to_datetime(mv['date']); mv['stock_id'] = mv['stock_id'].astype(str)
    mv = mv[mv.stock_id.isin(twse)]; tot = mv.groupby('date')['market_value'].sum(); w = (mv[mv.stock_id == '2330'].set_index('date')['market_value'] / tot).reindex(d).ffill()
    rex = (trr - w.shift(1) * r2330) / (1 - w.shift(1))
    U = np.asarray(B.get('U'), bool); ew = CA.pct_change(fill_method=None).where(U).clip(-0.5, 0.5).mean(axis=1)
    R4 = np.asarray(B.get('R4M'), np.float64); rp = []; rd = [i for i in sim.rd if START <= d[i] <= END]
    lr = CA.pct_change(fill_method=None).clip(-0.5, 0.5); pool = pd.Series(np.nan, index=d)
    for a, b in zip(rd, rd[1:] + [len(d) - 1]):
        ur = U[a] & np.isfinite(R4[a]); q = np.full(B.N, False)
        if ur.sum() > 50: q[ur] = pd.Series(R4[a][ur]).rank(pct=True).to_numpy() > 0.9
        pool.iloc[a + 1:b + 1] = lr.iloc[a + 1:b + 1].loc[:, q].mean(axis=1).values
    S = pd.DataFrame({'X': X, '加權報酬': trr, '扣台積電': rex, 'U 等權': ew, '營收股池等權': pool}).reindex(dd).fillna(0.0)
    M = (1 + S).resample('ME').prod() - 1
    L = [f'# M-439：X 對各基準的 alpha（月報酬迴歸，年化＝月 alpha × 12）（{M.index[0]:%Y-%m}～{M.index[-1]:%Y-%m}）\n',
         '台積電權重（上市市值占比，期末）：' + '、'.join(f'{y} {w.loc[:f"{y}-12-31"].dropna().iloc[-1]:.0%}' for y in (2005, 2010, 2015, 2020, 2024)) + '\n',
         '| 基準 | 段 | 基準年化 | alpha 年化 | t | beta |', '|---|---|---|---|---|---|']
    for bm in ('加權報酬', '扣台積電', 'U 等權', '營收股池等權'):
        for nm, a, b in PER:
            mm = M.loc[a:b]; al, t, be = ols(mm['X'].values, mm[bm].values)
            cg = (1 + mm[bm]).prod() ** (12 / len(mm)) - 1
            L.append(f'| {bm} | {nm} | {cg:+.1%} | {al * 12:+.1%} | {t:+.2f} | {be:.2f} |')
    L += ['\n## 逐年：滾動 24 個月（對 U 等權 alpha 年化／beta；與營收股池等權、與 U 等權的相關）；台積電貢獻＝加權報酬 − 扣台積電（當年）',
          '| 年底 | alpha | beta | 與營收股池相關 | 與 U 等權相關 | 台積電貢獻 |', '|---|---|---|---|---|---|']
    for y in range(2006, 2025):
        mm = M.loc[f'{y - 1}-01':f'{y}-12']; al, t, be = ols(mm['X'].values, mm['U 等權'].values)
        yy = M.loc[str(y)]; contrib = (1 + yy['加權報酬']).prod() - (1 + yy['扣台積電']).prod()
        L.append(f'| {y} | {al * 12:+.1%} | {be:.2f} | {mm["X"].corr(mm["營收股池等權"]):.2f} | {mm["X"].corr(mm["U 等權"]):.2f} | {contrib:+.1%} |')
    L.append('\n（扣台積電指數以上市市值權重近似、上市別用主檔現況；t 未做自相關調整。）')
    return dict(summary='\n'.join(L) + '\n', headline='台積電權重 vs 擁擠', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
