# M-434：多空點 ∪ 大額交易人淨空單（z 高原 0.5／1.0／1.5），含空單段浮盈與回吐描述。判準見 registry_M.md M-434。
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
DEEP = ['2008-05', '2015-07', '2020-01', '2021-12', '2024-07']; SEGS = (('2005', '2015'), ('2016', '2020'), ('2021', '2024-11-24'))


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); dd = d[(d >= START) & (d <= END)]
    tr = B.P['index']['TAIEX_TR'].reindex(d).ffill(); px = B.P['index']['TAIEX_P'].reindex(d).ffill(); trr = tr.pct_change()
    c2 = pd.Series(bull_line(px.to_numpy(), d), index=d)
    fs = [f for f in sorted(glob.glob(str(twdata_path() / 'staged' / 'TaiwanFuturesOpenInterestLargeTraders' / '*.parquet'))) if int(Path(f).stem) <= 2024]
    lt = pd.concat([pd.read_parquet(f).query("futures_id == 'TX' and contract_type == 'all'") for f in fs])
    lt['date'] = pd.to_datetime(lt['date']); lt = lt.set_index('date').sort_index()
    ns = ((lt['sell_top10_specific_open_interest'] - lt['buy_top10_specific_open_interest']) / lt['market_open_interest']).reindex(d).ffill(limit=5)
    mu = ns.shift(1).rolling(250, min_periods=200).mean(); sd = ns.shift(1).rolling(250, min_periods=200).std()
    c5 = lambda z: (ns > mu + z * sd) & (d >= pd.Timestamp('2007-01-01'))
    C = {'② 多空點（對照）': c2, '⑤ z=1（對照）': c5(1.0)}
    for z in (0.5, 1.0, 1.5): C[f'②∪⑤ z={z}' + ('（主）' if z == 1.0 else '')] = c2 | c5(z)

    X = stock_sleeve(B, engine.load_spec('x_dh5'), END).reindex(dd).fillna(0.0)
    ep, _ = episodes(X); ep = [(s, min(t, END)) for s, t, _, _ in ep]
    both = (c2 & c5(1.0)).reindex(dd).mean(); any_ = (c2 | c5(1.0)).reindex(dd).mean()
    L = [f'# M-434：多空點 ∪ 大額交易人淨空單（{dd[0].date()}～{dd[-1].date()}；放空 1 倍、前一日訊號；X 壞期 {len(ep)} 段）\n',
         f'X 單獨 Calmar：全期 {stats(X)[2]:.2f}｜' + '｜'.join(f'{a}～{b} {stats(X.loc[a:b])[2]:.2f}' for a, b in SEGS)
         + f'；②、⑤(z=1) 同時成立天數 ÷ 任一成立 = {both / any_:.0%}\n',
         '| 條件 | 放空時間 | 空單段數／虧損比例 | 空單單獨 年化／回撤 | X 壞期 平均／擋住 | 五段深跌（08／15／20／22／24-07） | X＋20% Calmar 全期｜05–15｜16–20｜21–24/11 |', '|' + '---|' * 7]
    D2 = []
    for nm, raw in C.items():
        pos = pd.Series(np.where(raw, -1.0, 0.0), index=d).shift(1).fillna(0.0)
        r = (pos * trr - pos.diff().abs().fillna(0) * COST).reindex(dd).fillna(0.0)
        on = (pos.reindex(dd) != 0); grp = (on != on.shift()).cumsum()[on]
        fin, mfe, ln = [], [], []
        for _, g in grp.groupby(grp):
            e = (1 + r[g.index]).cumprod(); fin.append(e.iloc[-1] - 1); mfe.append(max(e.max() - 1, 0)); ln.append(len(g))
        fin, mfe, ln = map(np.array, (fin, mfe, ln))
        epr = [(1 + r.loc[s:t].iloc[1:]).prod() - 1 for s, t in ep]
        deep = []
        for k in DEEP:
            h = [(s, t) for s, t in ep if f'{s:%Y-%m}' == k]
            deep.append(f'{(1 + r.loc[h[0][0]:h[0][1]].iloc[1:]).prod() - 1:+.0%}' if h else '—')
        ov = X + W * r; st = stats(r)
        L.append(f'| {nm} | {on.mean():.0%} | {len(fin)}／{np.mean(fin < 0):.0%} | {st[0]:+.1%}／{st[1]:.1%} | {np.mean(epr):+.1%}／{sum(e > 0 for e in epr)}/{len(epr)} | '
                 + '／'.join(deep) + f' | {stats(ov)[2]:.2f}｜' + '｜'.join(f'{stats(ov.loc[a:b])[2]:.2f}' for a, b in SEGS) + ' |')
        big = mfe >= 0.05
        D2.append(f'| {nm} | {np.median(ln):.0f} | {np.median(fin):+.1%} | {np.median(mfe):+.1%} | {np.median(mfe - fin):.1%} | {big.sum()} | '
                  + (f'{np.median(fin[big]):+.1%}／{np.median(mfe[big]):+.1%}／{np.median((mfe - fin)[big]):.1%}' if big.any() else '—') + ' |')
    L += ['\n## 空單段的浮盈與回吐（供 A 案停利、再進場設計參考）',
          '| 條件 | 段長中位數（交易日） | 最終報酬中位數 | 最大浮盈中位數 | 回吐中位數 | 浮盈曾 ≥ 5% 的段數 | 這些段 最終／浮盈／回吐 中位數 |', '|' + '---|' * 7] + D2
    L.append('\n（疊加＝X 日報酬 + 0.2 × 空單日報酬，保證金另放、未計現金利息；不判定、不提名。）')
    return dict(summary='\n'.join(L) + '\n', headline='多空點∪大額淨空單', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
