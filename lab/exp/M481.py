# M-481：X1 主候選（x_dh5）× 定版合併 兩帳戶並行（描述性）。見 registry_M.md M-481。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
import evalu as E

END = '2026-11-13'
SG = {'2005–15': ('2005-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'), '2021–24-11': ('2021-01-01', '2024-11-24'), '2024-11～26-11': ('2024-11-25', END)}


def mix(a, b, freq):
    a, b = a.align(b, join='inner'); a = a.fillna(0); b = b.fillna(0)
    if freq is None:
        ea, eb = (1 + a).cumprod(), (1 + b).cumprod(); e = 0.5 * ea + 0.5 * eb; return e.pct_change().fillna(e.iloc[0] - 1)
    key = a.index.to_period(freq); out = []
    for _, idx in pd.Series(range(len(a)), index=a.index).groupby(key):
        sa, sb = a.iloc[idx.values], b.iloc[idx.values]; e = 0.5 * (1 + sa).cumprod() + 0.5 * (1 + sb).cumprod()
        out.append(e.pct_change().fillna(e.iloc[0] - 1))
    return pd.concat(out)


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates)
    xs = full.FullSim(engine.load_spec('x_dh5'), B); X = E.path_mean([xs.path(p, 1000, end=END)[0] for p in range(100)])
    cb = engine.make_sim('small_combo', B).run(100)['mean']
    X, cb = X.loc['2005-01-01':END], cb.loc['2005-01-01':END]
    trp = pd.Series(B.get('TAIEX_TR_RET'), index=d)
    MX = {'X1 主候選': X, '定版合併': cb, '50／50 每月再平衡': mix(X, cb, 'M'), '50／50 每年再平衡': mix(X, cb, 'Y'), '50／50 不再平衡': mix(X, cb, None), '加權報酬指數': trp.loc['2005-01-01':END]}
    L = ['# M-481：X1 主候選 × 定版合併 兩帳戶並行（描述性）\n', '| 組合 | ' + ' | '.join(SG) + ' |', '|' + '---|' * (len(SG) + 1)]
    met = {}
    for k, s in MX.items():
        met[k] = {g: E.met(s.loc[lo:hi])[:3] for g, (lo, hi) in SG.items()}
        L.append(f'| {k} | ' + ' | '.join('{:+.1%}／{:.1%}／{:.2f}'.format(*met[k][g]) for g in SG) + ' |')
    L.append('\n格式：年化／最大回撤／Calmar。')
    a, b = X.align(cb, join='inner'); ma = (1 + a).resample('ME').prod() - 1; mb = (1 + b).resample('ME').prod() - 1
    L.append('\n## 相關\n| 期間 | 日報酬 | 月報酬 | 兩者同月虧損比例 |\n|---|---|---|---|')
    for g, (lo, hi) in SG.items():
        x, y = ma.loc[lo:hi], mb.loc[lo:hi]
        L.append(f'| {g} | {a.loc[lo:hi].corr(b.loc[lo:hi]):.2f} | {x.corr(y):.2f} | {((x < 0) & (y < 0)).mean():.0%}（各自虧損月 {(x < 0).mean():.0%}／{(y < 0).mean():.0%}） |')
    rc = a.rolling(252).corr(b).dropna(); L.append(f'\n滾動 1 年日報酬相關：中位 {rc.median():.2f}、10～90 百分位 {rc.quantile(.1):.2f}～{rc.quantile(.9):.2f}、最高 {rc.max():.2f}（{rc.idxmax().date()}）')
    def dds(s, k=5):
        e = (1 + s).cumprod(); out = []; mask = pd.Series(False, index=e.index)
        for _ in range(k):
            ee = e.where(~mask); pk = ee.cummax(); dd = ee / pk - 1
            if dd.min() > -0.03 or dd.isna().all(): break
            tr = dd.idxmin(); p = ee.loc[:tr].idxmax(); rec = e.loc[tr:][e.loc[tr:] >= e.loc[p]]; endd = rec.index[0] if len(rec) else e.index[-1]
            out.append((p, tr, dd.min())); mask.loc[p:endd] = True
        return out
    for nm, s, o, onm in (('X1 主候選', a, b, '定版合併'), ('定版合併', b, a, 'X1 主候選')):
        L.append(f'\n## {nm} 最深 5 段回撤，{onm}同期\n| 期間 | {nm} | {onm} | 50／50 每月 |\n|---|---|---|---|')
        for p, tr, dd in dds(s):
            L.append(f'| {p.date()}→{tr.date()} | {dd:.1%} | {(1 + o.loc[p:tr]).prod() - 1:+.1%} | {(1 + MX["50／50 每月再平衡"].loc[p:tr]).prod() - 1:+.1%} |')
    yr = lambda s: s.groupby(s.index.year).apply(lambda x: (1 + x).prod() - 1)
    Y = pd.DataFrame({k: yr(MX[k]) for k in ('X1 主候選', '定版合併', '50／50 每月再平衡', '加權報酬指數')})
    L += ['\n## 年度', Y.to_markdown(floatfmt='+.1%')]
    g3 = ['2005–15', '2016–20', '2021–24-11']; k = '50／50 每月再平衡'
    c1 = sum(met[k][g][2] >= max(met['X1 主候選'][g][2], met['定版合併'][g][2]) - 0.15 for g in g3) >= 2
    full_ = {kk: E.met(MX[kk].loc['2005-01-01':'2024-11-24'])[1] for kk in ('X1 主候選', '定版合併', k)}
    c2 = full_[k] >= max(full_['X1 主候選'], full_['定版合併']) - 0.03
    v = '互補' if c1 and c2 else '只是平均'
    L.insert(1, f'**判讀：{v}**（Calmar 條件 {"✓" if c1 else "✗"}；2005～2024-11 最大回撤 50／50 {full_[k]:.1%} vs X1 {full_["X1 主候選"]:.1%}／定版 {full_["定版合併"]:.1%} {"✓" if c2 else "✗"}）\n')
    return dict(summary='\n'.join(L) + '\n', headline=v, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
