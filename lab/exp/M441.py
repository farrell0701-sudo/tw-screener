# M-441：V4.1 健檢——角色、交易品質、執行面。判準見 registry_M.md M-441。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E

SG = {'2005–15': ('2005-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'), '2021–24': ('2021-01-01', '2024-12-31'), '2025–26*': ('2025-01-01', '2026-11-13')}


def med(paths, lo, hi):
    M = np.array([E.met(p.loc[lo:hi]) for p in paths]); return np.nanmedian(M[:, 0]), np.nanmedian(M[:, 1]), np.nanmedian(M[:, 2])


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); trp = pd.Series(B.get('TAIEX_TR_RET'), index=d)
    out = {}
    for nm in ('v41', 'x1', 'small_combo'): out[nm] = engine.make_sim(nm, B).run(100)
    xs = full.FullSim(engine.load_spec('x_dh5'), B); xd = E.path_mean([xs.path(p, 1000)[0] for p in range(100)])
    L = ['# M-441：V4.1 健檢（種子 1000 × 100 路徑；2025–26* 只作一致性描述）\n', '## 1. 角色', '| 版本 | ' + ' | '.join(SG) + ' |', '|' + '---|' * (len(SG) + 1)]
    for nm, lab in (('v41', 'V4.1 單獨'), ('x1', 'X1 單獨'), ('small_combo', '合併版')):
        L.append(f'| {lab} | ' + ' | '.join('{:+.1%}／{:.1%}／{:.2f}'.format(*med(out[nm]['paths'], lo, hi)) for lo, hi in SG.values()) + ' |')
    v = out['v41']['mean']; x1 = out['x1']['mean']
    L += ['\n格式：年化／回撤／Calmar。\n', '| 日報酬相關（路徑平均） | ' + ' | '.join(SG) + ' |', '|' + '---|' * (len(SG) + 1)]
    for nm, s in (('X1', x1), ('x_dh5', xd), ('加權報酬指數', trp)):
        L.append(f'| V4.1 vs {nm} | ' + ' | '.join(f'{v.loc[lo:hi].corr(s.reindex(v.index).loc[lo:hi]):.2f}' for lo, hi in SG.values()) + ' |')
    ex = pd.concat(out['v41']['expo'], axis=1).mean(axis=1)
    L.append(f"\nV4.1 平均持股比例：" + '、'.join(f'{k} {ex.loc[lo:hi].mean():.0%}' for k, (lo, hi) in SG.items()))
    # 2. 交易品質
    T = pd.DataFrame([t for tr in out['v41']['trades'] for t in tr], columns=['code', 'd0', 'd1', 'w', 'ret', 'hold', 'why', 'st', 'lk'])
    T['seg'] = pd.cut(T.d0, [pd.Timestamp(lo) for lo, _ in SG.values()] + [pd.Timestamp('2026-11-14')], labels=list(SG), right=False)
    L += ['\n## 2. 交易品質（全部路徑）', '| 段 | 筆數 | 平均 | 中位數 | 勝率 | 左尾 ≤ −10% | 右尾 ≥ +15% | 平均持有日 |', '|---|---|---|---|---|---|---|---|']
    for k in list(SG) + ['全期']:
        s = T if k == '全期' else T[T.seg == k]
        L.append(f'| {k} | {len(s)} | {s.ret.mean():+.2%} | {s.ret.median():+.2%} | {(s.ret > 0).mean():.0%} | {(s.ret <= -0.1).mean():.1%} | {(s.ret >= 0.15).mean():.1%} | {s.hold.mean():.1f} |')
    L += ['\n| 出場原因 | 占比 | 平均 | 中位數 | 2016–24 平均 |', '|---|---|---|---|---|']
    for w, s in T.groupby('why'):
        s2 = s[(s.d0 >= '2016-01-01') & (s.d0 <= '2024-12-31')]
        L.append(f'| {w} | {len(s) / len(T):.1%} | {s.ret.mean():+.2%} | {s.ret.median():+.2%} | {s2.ret.mean():+.2%} |')
    # 3. 執行面
    cix = {c: i for i, c in enumerate(B.keys)}; J = T.code.map(cix).to_numpy(); I0 = d.get_indexer(T.d0)
    CA = np.asarray(B.get('CA'), np.float64); AMT = np.asarray(B.F['AMT20'], np.float64)
    OV = np.asarray(B.get('OA'), np.float64)
    T['gap'] = OV[I0, J] / CA[I0 - 1, J] - 1; T['amt'] = AMT[I0 - 1, J]
    G = T[np.isfinite(T.gap) & (T.gap.abs() < 0.11)]
    L += ['\n## 3. 執行面', f'進場跳空（開盤 ÷ 訊號日收盤 − 1）：平均 {G.gap.mean():+.2%}、中位數 {G.gap.median():+.2%}；> +3% 的比例 {(G.gap > 0.03).mean():.1%}', '| 跳空三分位 | 平均跳空 | 平均報酬 | 勝率 |', '|---|---|---|---|']
    q = pd.qcut(G.gap.rank(method='first'), 3, labels=['小', '中', '大'])
    for k, s in G.groupby(q, observed=True): L.append(f'| {k} | {s.gap.mean():+.2%} | {s.ret.mean():+.2%} | {(s.ret > 0).mean():.0%} |')
    C = T[T.amt > 0]
    L += ['\n| 合併版帳戶（每檔 10%） | 中位數 | 95 百分位 | 99 百分位 | > 5% 比例 |', '|---|---|---|---|---|']
    for A in (1e6, 3e6, 1e7):
        r = 0.1 * A / C.amt; L.append(f'| {A / 1e4:,.0f} 萬 | {r.median():.2%} | {r.quantile(0.95):.2%} | {r.quantile(0.99):.2%} | {(r > 0.05).mean():.1%} |')
    return dict(summary='\n'.join(L) + '\n', headline='V4.1 健檢（描述）', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
