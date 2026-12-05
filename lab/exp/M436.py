# M-436：市場資金指標與 X 超額報酬的同步與領先關係。判準見 registry_M.md M-436。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E
from panel import twdata_path

START, END = pd.Timestamp('2005-01-01'), pd.Timestamp('2024-12-31')
HALVES = (('2005–15', '2005', '2015'), ('2016–24', '2016', '2024'), ('全期', '2005', '2024'))


def xseries(B, end=END):
    d = pd.DatetimeIndex(B.dates); dd = d[(d >= START) & (d <= end)]
    sim = full.FullSim(engine.load_spec('x_dh5'), B)
    return sim, E.path_mean(sim.run(100, seed_base=1000, end=str(end.date()))['paths']).reindex(dd).fillna(0.0)


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates)
    _, X = xseries(B); dd = X.index
    tr = B.P['index']['TAIEX_TR'].reindex(d).ffill(); trr = tr.pct_change()
    st = twdata_path() / 'staged'
    mg = pd.read_parquet(st / 'TaiwanStockTotalMarginPurchaseShortSale' / 'all.parquet').query("name == 'MarginPurchaseMoney'")
    mg['date'] = pd.to_datetime(mg['date']); mg = mg.set_index('date')['TodayBalance'].astype(float).reindex(d).ffill(limit=5)
    ins = pd.read_parquet(st / 'TaiwanStockTotalInstitutionalInvestors' / 'all.parquet').query("name == 'total'")
    ins['date'] = pd.to_datetime(ins['date']); ins = (ins.set_index('date')['buy'].astype(float) - ins.set_index('date')['sell'].astype(float)).reindex(d).fillna(0.0)
    V = np.asarray(B.F['VALID'], bool); amt = pd.Series(np.nansum(np.where(V, np.asarray(B.F['AMT20'], np.float64), np.nan), axis=1), index=d)
    CA = pd.DataFrame(np.where(V, np.asarray(B.F['CA'], np.float64), np.nan), index=d); U = np.asarray(B.get('U'), bool)
    ew = CA.pct_change(fill_method=None).where(U).clip(-0.5, 0.5).mean(axis=1)
    F = pd.DataFrame({'F1 融資 1 月變化': mg.pct_change(21), 'F2 融資 3 月變化': mg.pct_change(63),
                      'F3 成交熱度': amt / amt.shift(1).rolling(250, min_periods=200).mean(),
                      'F4 法人 20 日淨買': ins.rolling(20).sum() / (amt * 20),
                      'F5 大型股輪動（加權−等權 60 日）': (1 + trr).rolling(60).apply(np.prod, raw=True) - (1 + ew).rolling(60).apply(np.prod, raw=True)})
    me = lambda s: s.loc[START:END].resample('ME').last()
    Fm = F.apply(me); xm = (1 + X).resample('ME').prod() - 1; mm = (1 + trr.loc[START:END]).resample('ME').prod() - 1
    ex = (xm - mm).reindex(Fm.index)
    nxt1 = ex.shift(-1); nxt3 = ex.shift(-1).rolling(3).sum().shift(-2)
    L = [f'# M-436：資金指標與 X 月超額（X − 加權報酬指數；{Fm.index[0]:%Y-%m}～{Fm.index[-1]:%Y-%m}，{len(Fm)} 個月）\n',
         '| 指標 | 段 | 同月 r | 下 1 月 r | 之後 3 月 r | 最高 20% 月之後 3 月超額 | 最低 20% 月之後 3 月超額 |', '|---|---|---|---|---|---|---|']
    for c in Fm.columns:
        for nm, a, b in HALVES:
            f = Fm[c].loc[a:b]; e0, e1, e3 = ex.loc[a:b], nxt1.loc[a:b], nxt3.loc[a:b]
            hi, lo = f >= f.quantile(0.8), f <= f.quantile(0.2)
            L.append(f'| {c} | {nm} | {f.corr(e0):+.2f} | {f.corr(e1):+.2f} | {f.corr(e3):+.2f} | {e3[hi].mean():+.1%} | {e3[lo].mean():+.1%} |')
    L.append(f'\n（全期 X 之後 3 月超額平均 {nxt3.mean():+.1%}；月數重疊，相關只作描述。|r| ≈ 0.18 在 120 個月約為 5% 顯著門檻、0.13 在 240 個月。）')
    return dict(summary='\n'.join(L) + '\n', headline='資金指標與 X 超額', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
