# M-433：五種放空台指期條件的成本與保護力（台指期空單獨立策略方向第 1 筆）。判準見 registry_M.md M-433。
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine
from panel import twdata_path
from M426 import episodes
from M432 import stock_sleeve, stats
from L155 import bull_line

START, END = pd.Timestamp('2005-01-01'), pd.Timestamp('2024-11-24'); COST = 0.0005; W = 0.2
DEEP = ['2008-05', '2015-07', '2020-01', '2021-12', '2024-07']


def cond3(tr):
    v = tr.to_numpy(); n = len(v); hi = tr.rolling(60, min_periods=20).max().to_numpy(); ma = tr.rolling(20).mean().to_numpy()
    on = np.zeros(n, bool); armed = True; short = False; i = 0
    while i < n:
        if short:
            if v[i] > ma[i]: short = False
            on[i] = short; i += 1; continue
        dd = v[i] / hi[i] - 1 if np.isfinite(hi[i]) else 0
        if dd > -0.03: armed = True
        elif armed:
            armed = False
            if i + 5 < n and v[i + 5] < v[i]:
                on[i + 1:i + 5] = False; i += 5; short = True; on[i] = True; i += 1; continue
        i += 1
    return on                                          # 第 t 日收盤後的狀態；用時再 shift 1


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); dd = d[(d >= START) & (d <= END)]
    tr = B.P['index']['TAIEX_TR'].reindex(d).ffill(); px = B.P['index']['TAIEX_P'].reindex(d).ffill(); trr = tr.pct_change()
    C = {}
    C['①60日線'] = (tr < tr.rolling(60).mean()).to_numpy()
    C['②多空點'] = bull_line(px.to_numpy(), d)
    C['③跌3%未回升'] = cond3(tr)
    m = pd.read_parquet(twdata_path() / 'staged' / 'TaiwanTotalExchangeMarginMaintenance' / 'all.parquet')
    m['date'] = pd.to_datetime(m['date']); m = m.set_index('date')['TotalExchangeMarginMaintenance'].reindex(d).ffill(limit=5)
    q20 = m.shift(1).rolling(250, min_periods=200).quantile(0.2); C['④融資維持率低'] = (m < q20).to_numpy()
    fs = [f for f in sorted(glob.glob(str(twdata_path() / 'staged' / 'TaiwanFuturesOpenInterestLargeTraders' / '*.parquet'))) if int(Path(f).stem) <= 2024]
    lt = pd.concat([pd.read_parquet(f).query("futures_id == 'TX' and contract_type == 'all'") for f in fs])
    lt['date'] = pd.to_datetime(lt['date']); lt = lt.set_index('date').sort_index()
    ns = ((lt['sell_top10_specific_open_interest'] - lt['buy_top10_specific_open_interest']) / lt['market_open_interest']).reindex(d).ffill(limit=5)
    mu = ns.shift(1).rolling(250, min_periods=200).mean(); sd = ns.shift(1).rolling(250, min_periods=200).std()
    C['⑤大額淨空單'] = (ns > mu + sd).to_numpy()

    X = stock_sleeve(B, engine.load_spec('x_dh5'), END).reindex(dd).fillna(0.0)
    ep, _ = episodes(X); ep = [(s, min(t, END)) for s, t, _, _ in ep]
    L = [f'# M-433：五種放空台指期條件（{dd[0].date()}～{dd[-1].date()}；放空 1 倍、前一日訊號、成本 0.05%／邊；X 主候選壞期 {len(ep)} 段）\n',
         f'X 主候選單獨：全期 {stats(X)[0]:+.1%}／{stats(X)[1]:.1%}／Calmar {stats(X)[2]:.2f}；'
         + '；'.join(f'{a}～{b}: {stats(X.loc[a:b])[2]:.2f}' for a, b in (('2005', '2015'), ('2016', '2020'), ('2021', '2024-11-24'))) + '\n',
         '| 條件 | 放空時間 | 空單段數／虧損段比例 | 空單單獨 年化／回撤 | X 壞期 空單平均／擋住段數 | 五段深跌空單報酬（08／15／20／22／24-07） | X＋20% 空單 Calmar 全期｜05–15｜16–20｜21–24/11 |',
         '|' + '---|' * 7]
    for nm, raw in C.items():
        pos = pd.Series(np.where(raw, -1.0, 0.0), index=d).shift(1).fillna(0.0)
        if nm.startswith('⑤'): pos[d < pd.Timestamp('2007-01-01')] = 0.0
        r = (pos * trr - pos.diff().abs().fillna(0) * COST).reindex(dd).fillna(0.0)
        on = (pos.reindex(dd) != 0); grp = (on != on.shift()).cumsum()[on]
        segs = [(1 + r[g.index]).prod() - 1 for _, g in grp.groupby(grp)]
        epr = [(1 + r.loc[s:t].iloc[1:]).prod() - 1 for s, t in ep]
        deep = []
        for k in DEEP:
            hit = [(s, t) for s, t in ep if f'{s:%Y-%m}' == k]
            deep.append(f'{(1 + r.loc[hit[0][0]:hit[0][1]].iloc[1:]).prod() - 1:+.0%}' if hit else '—')
        ov = X + W * r; st = stats(r)
        L.append(f'| {nm} | {on.mean():.0%} | {len(segs)}／{np.mean(np.array(segs) < 0):.0%} | {st[0]:+.1%}／{st[1]:.1%} | {np.mean(epr):+.1%}／{sum(e > 0 for e in epr)}/{len(epr)} | '
                 + '／'.join(deep) + f' | {stats(ov)[2]:.2f}｜' + '｜'.join(f'{stats(ov.loc[a:b])[2]:.2f}' for a, b in (('2005', '2015'), ('2016', '2020'), ('2021', '2024-11-24'))) + ' |')
    L.append('\n（疊加＝X 日報酬 + 0.2 × 空單日報酬，保證金另放、未計現金利息；不判定、不提名。）')
    return dict(summary='\n'.join(L) + '\n', headline='台指期空單條件比較', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
