# L-302：X2 兩因子版（營收＋距高）前 10 檔月換股（研究期）。判準見 registry_L.md L-302。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E
from L191 import CapSim

END = pd.Timestamp('2024-11-24'); SEEDS = (1000, 2000, 3000); NP = 100
SG = {'2010–15': ('2010-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'), '2021–24-11': ('2021-01-01', '2024-11-24')}


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
    S = dict(engine.load_spec('x_dh5'), start='2010-01-01', filters=[], pool={'factor': 'R4M', 'top_pct': 0.10, 'min_universe': 50},
             costs={'fee': 0.00085, 'tax': 0.003, 'slip': 0.0015})
    sim = CapSim(S, B, 10)
    U = sim.U; R4 = np.asarray(B.get('R4M'), np.float64); DH = np.asarray(B.get('DHC250'), np.float64)
    B4 = np.load(LAB / 'cache' / 'M244' / 'B4.npy', mmap_mode='r'); COMP = np.full((T, N), np.nan)
    for t in sim.rd:
        jj = np.nonzero(U[t])[0]; f = pd.DataFrame({'a': R4[t, jj], 'b': DH[t, jj], 'c': -np.asarray(B4[t, jj], np.float64)})
        ok = f.notna().all(axis=1).to_numpy()
        if ok.sum() < 200: continue
        COMP[t, jj[ok]] = f[ok].rank(pct=True).mean(axis=1).to_numpy()
    COMP3 = COMP.copy(); COMP = np.full((T, N), np.nan)
    for t in sim.rd:
        jj = np.nonzero(U[t])[0]; f = pd.DataFrame({'a': R4[t, jj], 'b': DH[t, jj]})
        ok = f.notna().all(axis=1).to_numpy()
        if ok.sum() < 200: continue
        COMP[t, jj[ok]] = f[ok].rank(pct=True).mean(axis=1).to_numpy()
    sim.PF = COMP; sim._lists = {}
    s3 = CapSim(S, B, 10); s3.PF = COMP3; s3._lists = {}

    def runs(sm, sb): return [sm.path(p, sb, end=str(END.date()))[0] for p in range(NP)]
    P = {sb: runs(sim, sb) for sb in SEEDS}; ALL = [x for sb in SEEDS for x in P[sb]]
    st = [s for s in sim.stat]; stat = pd.DataFrame(st, columns=['t', 'n0', 'n', 'bind'])
    trp = pd.Series(B.get('TAIEX_TR_RET'), index=d)
    X3 = E.path_mean([s3.path(p, 1000, end=str(END.date()))[0] for p in range(100)])
    xs = full.FullSim(engine.load_spec('x_dh5'), B); X = E.path_mean([xs.path(p, 1000, end=str(END.date()))[0] for p in range(100)])
    cb = engine.make_sim('small_combo', B).run(100)['mean']
    med = lambda PP, lo, hi: np.nanmedian(np.array([E.met(p.loc[lo:hi]) for p in PP]), axis=0)
    L = ['# L-302：X2 兩因子版（營收＋距高）前 10 檔月換股（獨立策略；3 種子 × 100 路徑中位數；2010～2024-11-24）\n',
         '| 版本 | ' + ' | '.join(SG) + ' |', '|' + '---|' * (len(SG) + 1)]
    M_ = {s: med(ALL, lo, hi) for s, (lo, hi) in SG.items()}
    L.append('| **X2 兩因子** | ' + ' | '.join(f'{M_[s][0]:+.1%}／{M_[s][1]:.1%}／{M_[s][2]:.2f}' for s in SG) + ' |')
    for lab, ser in (('X2 原版（三因子，種子 1000）', X3), ('加權報酬指數', trp), ('x_dh5（參考）', X), ('定版合併（參考）', cb)):
        L.append(f'| {lab} | ' + ' | '.join('{:+.1%}／{:.1%}／{:.2f}'.format(*E.met(ser.loc[lo:hi])[:3]) for lo, hi in SG.values()) + ' |')
    L.append('\n格式：年化／最大回撤／Calmar。\n')
    ok = True; L += ['| 種子 | 2016–20 年化超額／Calmar | 2021–24-11 年化超額／Calmar | 達標 |', '|---|---|---|---|']
    for sb in SEEDS:
        cells = []; okk = True
        for s in ('2016–20', '2021–24-11'):
            lo, hi = SG[s]; m = med(P[sb], lo, hi); exr = m[0] - E.met(trp.loc[lo:hi])[0]; cells.append(f'{exr:+.1%}／{m[2]:.2f}'); okk &= exr >= 0.05 and m[2] >= 1.0
        ok &= okk; L.append(f'| {sb} | {cells[0]} | {cells[1]} | {"✓" if okk else "✗"} |')
    pm = E.path_mean(ALL)
    L += ['\n| 日報酬相關 | ' + ' | '.join(SG) + ' |', '|' + '---|' * (len(SG) + 1)]
    for lab, ser in (('vs X2 原版', X3), ('vs x_dh5', X), ('vs 定版合併', cb), ('vs 加權報酬指數', trp)):
        L.append(f'| {lab} | ' + ' | '.join(f'{pm.loc[lo:hi].corr(ser.reindex(pm.index).loc[lo:hi]):.2f}' for lo, hi in SG.values()) + ' |')
    ov = []
    for t in sim.rd:
        if d[t] < pd.Timestamp('2010-01-01') or d[t] > END: continue
        c = np.nonzero(np.isfinite(COMP[t]))[0]
        if not len(c): continue
        top = c[np.argsort(-COMP[t, c])[:10]]; xl = xs.lists(t)
        if len(xl): ov.append(len(set(top) & set(xl)) / 10)
    L.append(f'\n平均持股 {stat.n.mean():.1f} 檔；與 x_dh5 名單重疊（無略過的前 10）平均 {np.mean(ov):.0%}')
    yr = lambda s: s.groupby(s.index.year).apply(lambda x: (1 + x).prod() - 1)
    Y = pd.DataFrame({'兩因子': yr(pm.loc['2010':]), '原版': yr(X3.loc['2010':]), 'x_dh5': yr(X.loc['2010':]), '加權報酬指數': yr(trp.loc['2010':'2024-11-24'])})
    L += ['\n## 年度報酬（路徑平均）', '| 年 | 兩因子 | 原版 | x_dh5 | 加權報酬指數 |', '|---|---|---|---|---|'] + [f'| {y} | {r.iloc[0]:+.1%} | {r.iloc[1]:+.1%} | {r.iloc[2]:+.1%} | {r.iloc[3]:+.1%} |' for y, r in Y.iterrows()]
    var = 0.26 ** 2 / 252; m = pm.loc['2010':]
    L.append(f'\nDSR：本線 N=1 —｜血緣 N=1 —｜全域 N=848 {E.dsr(m, 848, var):.3f}（N=1 無多重檢定）')
    tx = pd.Series(B.get('TAIEX_TR'), index=d) if 'TAIEX_TR' in getattr(B, 'F', {}) else (1 + trp.fillna(0)).cumprod()
    below = tx.shift(1) < tx.shift(1).rolling(200).mean()
    L.append('\n## 各段最大回撤（路徑平均）與大盤 200 日線')
    for s_, (lo, hi) in SG.items():
        e = (1 + pm.loc[lo:hi]).cumprod(); dd = e / e.cummax() - 1; tt = dd.idxmin(); pk = e.loc[:tt].idxmax()
        L.append(f'- {s_}：{dd.min():.1%}（{pk.date()}→{tt.date()}），期間大盤在 200 日線下的天數比例 {below.loc[pk:tt].mean():.0%}、同期加權報酬指數 {(1 + trp.loc[pk:tt]).prod() - 1:+.1%}')
    ex = pd.Series(np.where(below.reindex(pm.index).to_numpy(), 1, 0), index=pm.index)
    for nm_, v in (('200 日線下', 1), ('200 日線上', 0)):
        r_ = pm.loc['2010':][ex.loc['2010':] == v]; L.append(f'- 大盤{nm_}的日子（{len(r_)} 天）：兩因子年化 {(1 + r_).prod() ** (252 / max(len(r_), 1)) - 1:+.1%}、加權報酬指數 {(1 + trp.reindex(r_.index)).prod() ** (252 / max(len(r_), 1)) - 1:+.1%}')
    head = f"{'通過（依使用者指示暫停，先討論大盤保護）' if ok else '不通過'}（Calmar {M_['2016–20'][2]:.2f}／{M_['2021–24-11'][2]:.2f}）"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=1)


if __name__ == '__main__':
    print(main()['summary'])
