# L-303：X2 兩因子版延伸到 2005–09（一致性檢查；含 2008）。判準見 registry_L.md L-303。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E
from L191 import CapSim

END = pd.Timestamp('2024-11-24'); SEEDS = (1000, 2000, 3000); NP = 100
SG = {'2005–09': ('2005-01-01', '2009-12-31'), '2008 危機（2007-10～2009-02）': ('2007-10-01', '2009-02-28'), '2005–15': ('2005-01-01', '2015-12-31'), '2010–15': ('2010-01-01', '2015-12-31')}


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
    S = dict(engine.load_spec('x_dh5'), start='2005-01-01', filters=[], pool={'factor': 'R4M', 'top_pct': 0.10, 'min_universe': 50},
             costs={'fee': 0.00085, 'tax': 0.003, 'slip': 0.0015})
    sim = CapSim(S, B, 10)
    U = sim.U; R4 = np.asarray(B.get('R4M'), np.float64); DH = np.asarray(B.get('DHC250'), np.float64); COMP = np.full((T, N), np.nan)
    for t in sim.rd:
        jj = np.nonzero(U[t])[0]; f = pd.DataFrame({'a': R4[t, jj], 'b': DH[t, jj]})
        ok = f.notna().all(axis=1).to_numpy()
        if ok.sum() < 200: continue
        COMP[t, jj[ok]] = f[ok].rank(pct=True).mean(axis=1).to_numpy()
    sim.PF = COMP; sim._lists = {}
    E2 = '2015-12-31'
    def runs(sm, sb): return [sm.path(p, sb, end=E2)[0] for p in range(NP)]
    P = {sb: runs(sim, sb) for sb in SEEDS}; ALL = [x for sb in SEEDS for x in P[sb]]
    stat = pd.DataFrame(sim.stat, columns=['t', 'n0', 'n', 'bind'])
    trp = pd.Series(B.get('TAIEX_TR_RET'), index=d)
    xs = full.FullSim(engine.load_spec('x_dh5'), B); X = E.path_mean([xs.path(p, 1000, end=E2)[0] for p in range(100)])
    cb = engine.make_sim('small_combo', B).run(100)['mean']
    med = lambda PP, lo, hi: np.nanmedian(np.array([E.met(p.loc[lo:hi]) for p in PP]), axis=0)
    L = ['# L-303：X2 兩因子版延伸到 2005–09（3 種子 × 100 路徑中位數；2005～2015）\n', '| 版本 | ' + ' | '.join(SG) + ' |', '|' + '---|' * (len(SG) + 1)]
    M_ = {s: med(ALL, lo, hi) for s, (lo, hi) in SG.items()}
    L.append('| **X2 兩因子** | ' + ' | '.join(f'{M_[s][0]:+.1%}／{M_[s][1]:.1%}／{M_[s][2]:.2f}' for s in SG) + ' |')
    for lab, ser in (('加權報酬指數', trp), ('x_dh5（參考）', X), ('定版合併（參考）', cb)):
        L.append(f'| {lab} | ' + ' | '.join('{:+.1%}／{:.1%}／{:.2f}'.format(*E.met(ser.loc[lo:hi])[:3]) for lo, hi in SG.values()) + ' |')
    L.append('\n格式：年化／最大回撤／Calmar（2008 危機段為該段年化／回撤）。\n')
    ok = True; L += ['| 種子 | 2005–09 年化超額／Calmar／回撤 | 一致 |', '|---|---|---|']
    for sb in SEEDS:
        lo, hi = SG['2005–09']; m = med(P[sb], lo, hi); exr = m[0] - E.met(trp.loc[lo:hi])[0]; okk = exr >= 0.05 and m[2] >= 1.0
        ok &= okk; L.append(f'| {sb} | {exr:+.1%}／{m[2]:.2f}／{m[1]:.1%} | {"✓" if okk else "✗"} |')
    pm = E.path_mean(ALL)
    L += ['\n| 日報酬相關 | ' + ' | '.join(SG) + ' |', '|' + '---|' * (len(SG) + 1)]
    for lab, ser in (('vs x_dh5', X), ('vs 定版合併', cb), ('vs 加權報酬指數', trp)):
        L.append(f'| {lab} | ' + ' | '.join(f'{pm.loc[lo:hi].corr(ser.reindex(pm.index).loc[lo:hi]):.2f}' for lo, hi in SG.values()) + ' |')
    ov = []
    for t in sim.rd:
        if d[t] > pd.Timestamp('2009-12-31'): continue
        c = np.nonzero(np.isfinite(COMP[t]))[0]
        if not len(c): continue
        top = c[np.argsort(-COMP[t, c])[:10]]; xl = xs.lists(t)
        if len(xl): ov.append(len(set(top) & set(xl)) / 10)
    L.append(f'\n2005–09 與 x_dh5 名單重疊（無略過前 10）平均 {np.mean(ov):.0%}；平均持股 {stat.n.mean():.1f} 檔')
    yr = lambda s: s.groupby(s.index.year).apply(lambda x: (1 + x).prod() - 1)
    Y = pd.DataFrame({'兩因子': yr(pm.loc['2005':E2]), 'x_dh5': yr(X.loc['2005':E2]), '定版合併': yr(cb.loc['2005':E2]), '加權報酬指數': yr(trp.loc['2005':E2])})
    L += ['\n## 年度報酬（路徑平均）', '| 年 | 兩因子 | x_dh5 | 定版合併 | 加權報酬指數 |', '|---|---|---|---|---|'] + [f'| {y} | ' + ' | '.join(f'{v:+.1%}' for v in r) + ' |' for y, r in Y.iterrows()]
    m6 = pm.loc['2008-01-01':'2009-12-31']; mo = (1 + m6).groupby(m6.index.to_period('M')).prod() - 1; mt = (1 + trp.loc[m6.index]).groupby(m6.index.to_period('M')).prod() - 1
    L += ['\n## 2008–09 逐月（兩因子／加權報酬指數）', ' '.join(f'{k}: {a:+.1%}／{b:+.1%}' for k, a, b in zip(mo.index.astype(str), mo, mt))]
    tx = (1 + trp.fillna(0)).cumprod(); below = tx.shift(1) < tx.shift(1).rolling(200).mean()
    e = (1 + pm.loc['2005':'2009']).cumprod(); dd_ = e / e.cummax() - 1; tt = dd_.idxmin(); pk = e.loc[:tt].idxmax(); rec = e.loc[tt:][e.loc[tt:] >= e.loc[pk]]
    L.append(f'\n2005–09 最大回撤（路徑平均）{dd_.min():.1%}：{pk.date()}→{tt.date()}，回到前高 {rec.index[0].date() if len(rec) else "2009 年底前未回"}；期間大盤 200 日線下 {below.loc[pk:tt].mean():.0%}、加權報酬指數 {(1 + trp.loc[pk:tt]).prod() - 1:+.1%}')
    ex = below.reindex(pm.index).fillna(False).to_numpy()
    for nm_, v in (('200 日線下', True), ('200 日線上', False)):
        r_ = pm.loc['2005':'2009'][ex[(pm.index >= '2005-01-01') & (pm.index <= '2009-12-31')] == v]
        L.append(f'- 2005–09 大盤{nm_}（{len(r_)} 天）：兩因子年化 {(1 + r_).prod() ** (252 / max(len(r_), 1)) - 1:+.1%}、加權 {(1 + trp.reindex(r_.index)).prod() ** (252 / max(len(r_), 1)) - 1:+.1%}')
    mdd = M_['2005–09'][1]
    act = 'A（大盤保護）值得登記 M 系列' if mdd < -0.45 else ('不需要大盤保護，直接做保留集驗收' if mdd >= -0.35 else '介於 −35%～−45%：交使用者決定')
    head = f"{'一致' if ok else '不一致'}（2005–09 Calmar {M_['2005–09'][2]:.2f}、回撤 {mdd:.1%}）→ 依事前規則：{act}"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
