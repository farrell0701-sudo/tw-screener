# M-443：合併版的分散效果——V4.1 的現金時機 vs 選股。判準見 registry_M.md M-443。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, evalu as E

SG = {'2005–15': ('2005-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'), '2021–24-11': ('2021-01-01', '2024-11-24')}


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates)
    ov = engine.make_sim('v41', B).run(100); ox = engine.make_sim('x1', B).run(100); oc = engine.make_sim('small_combo', B).run(100)
    rv, rx, rc = ov['mean'], ox['mean'], oc['mean']
    e = pd.concat(ov['expo'], axis=1).mean(axis=1).reindex(rv.index).fillna(0).shift(1).fillna(0)
    tr = pd.Series(B.get('TAIEX_TR_RET'), index=d).reindex(rv.index).fillna(0)
    V = np.asarray(B.F['VALID'], bool); U = np.asarray(B.get('U'), bool); C = np.where(V, np.asarray(B.get('CAff'), np.float64), np.nan)
    rr = pd.DataFrame(C).pct_change(fill_method=None).to_numpy(); m = np.vstack([np.zeros((1, B.N), bool), U[:-1]]) & np.isfinite(rr)
    ue = pd.Series(np.nanmean(np.where(m, np.clip(rr, -0.5, 0.5), np.nan), axis=1), index=d).reindex(rv.index).fillna(0)
    S = {'實際（每日 60／40）': 0.6 * rx + 0.4 * rv, '實際合併版（每月再平衡，參考）': rc,
         '只有現金時機 ①報酬指數': 0.6 * rx + 0.4 * e * tr, '只有現金時機 ②U 等權': 0.6 * rx + 0.4 * e * ue,
         '永遠滿倉大盤': 0.6 * rx + 0.4 * tr, 'X1 單獨': rx, 'V4.1 單獨': rv}
    cal = {k: {s: E.met(v.loc[lo:hi])[2] for s, (lo, hi) in SG.items()} for k, v in S.items()}
    L = ['# M-443：合併版分散來源（路徑平均日報酬合成；2005-01～2024-11-24）\n', '註：表中為路徑平均序列的 Calmar（非 100 路徑中位數），各列可互相比較，與基準表數字不同。\n',
         '| 組合 | ' + ' | '.join(SG) + ' |', '|' + '---|' * (len(SG) + 1)]
    for k, v in S.items():
        L.append(f'| {k} | ' + ' | '.join('{:+.1%}／{:.1%}／{:.2f}'.format(*E.met(v.loc[lo:hi])[:3]) for lo, hi in SG.values()) + ' |')
    L += ['\n格式：年化／回撤／Calmar。\n', '| 段 | 解釋比例 ① | ② | 採用 |', '|---|---|---|---|']; shares = []
    for s in SG:
        b, a = cal['永遠滿倉大盤'][s], cal['實際（每日 60／40）'][s]
        sh = [(cal[k][s] - b) / (a - b) if a != b else np.nan for k in ('只有現金時機 ①報酬指數', '只有現金時機 ②U 等權')]
        mx = np.nanmax(sh); shares.append(mx); L.append(f'| {s} | {sh[0]:.0%} | {sh[1]:.0%} | {mx:.0%} |')
    n70 = sum(x >= 0.7 for x in shares); n30 = sum(x <= 0.3 for x in shares)
    verdict = '現金是主要來源' if n70 >= 2 else '選股是主要來源' if n30 >= 2 else '兩者都有'
    L.append(f'\n**判讀：{verdict}**\n')
    full = e >= 0.9; pu = (rv / e).where(e >= 0.2)
    L += ['| V4.1 vs X1 日報酬相關 | ' + ' | '.join(SG) + ' |', '|' + '---|' * (len(SG) + 1)]
    for lab, a, mk in (('全部日', rv, None), ('V4.1 持股 ≥ 90% 的日子', rv, full), ('每單位持股報酬（持股 ≥ 20%）', pu, None)):
        cells = []
        for lo, hi in SG.values():
            x, y = a.loc[lo:hi], rx.loc[lo:hi]
            if mk is not None: k = mk.loc[lo:hi]; x, y = x[k], y[k]
            cells.append(f'{x.corr(y):.2f}')
        L.append(f'| {lab} | ' + ' | '.join(cells) + ' |')
    L.append('\nV4.1 持股 ≥ 90% 的日子比例：' + '、'.join(f'{s} {full.loc[lo:hi].mean():.0%}' for s, (lo, hi) in SG.items()))
    return dict(summary='\n'.join(L) + '\n', headline=f'分散來源：{verdict}', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
