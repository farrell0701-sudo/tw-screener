# L-195：X2 加距高門檻（不足 10 檔留現金）＋X2 回檔與大盤／等權大盤關係描述。判準見 registry_L.md L-195。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, evalu as E
from L191 import CapSim
from M263 import episodes

END = pd.Timestamp('2024-11-24'); SEEDS = (1000, 2000, 3000); NP = 100
SG = {'2010–15': ('2010-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'), '2021–24-11': ('2021-01-01', '2024-11-24')}


def make(B, k, COMP=None):
    S = dict(engine.load_spec('x_dh5'), start='2010-01-01', pool={'factor': 'R4M', 'top_pct': 0.10, 'min_universe': 50},
             costs={'fee': 0.00085, 'tax': 0.003, 'slip': 0.0015}, filters=[] if k is None else [{'kind': 'ge', 'factor': 'DHC250', 'value': -k}])
    sim = CapSim(S, B, 10)
    if COMP is None:
        T, N = len(B.dates), B.N; U = sim.U; R4 = np.asarray(B.get('R4M'), np.float64); DH = np.asarray(B.get('DHC250'), np.float64)
        B4 = np.load(LAB / 'cache' / 'M244' / 'B4.npy', mmap_mode='r'); COMP = np.full((T, N), np.nan)
        for t in sim.rd:
            jj = np.nonzero(U[t])[0]; f = pd.DataFrame({'a': R4[t, jj], 'b': DH[t, jj], 'c': -np.asarray(B4[t, jj], np.float64)}); ok = f.notna().all(axis=1).to_numpy()
            if ok.sum() >= 200: COMP[t, jj[ok]] = f[ok].rank(pct=True).mean(axis=1).to_numpy()
    sim.PF = COMP; sim._lists = {}; return sim, COMP


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); med = lambda PP, lo, hi: np.nanmedian(np.array([E.met(p.loc[lo:hi]) for p in PP]), axis=0)
    base, COMP = make(B, None); R = {}; STAT = {}
    for lab, k in (('X2 原版', None), ('k＝5%（主）', 0.05), ('k＝10%', 0.10), ('k＝15%', 0.15)):
        sim = base if k is None else make(B, k, COMP)[0]; sim.stat = []
        R[lab] = {sb: [sim.path(p, sb, end=str(END.date()))[0] for p in range(NP)] for sb in SEEDS}; STAT[lab] = pd.DataFrame(sim.stat, columns=['t', 'n0', 'n', 'b'])
    trp = pd.Series(B.get('TAIEX_TR_RET'), index=d)
    V = np.asarray(B.F['VALID'], bool); U = np.asarray(B.get('U'), bool); C = np.where(V, np.asarray(B.get('CAff'), np.float64), np.nan)
    rr = pd.DataFrame(C).pct_change(fill_method=None).to_numpy(); m = np.vstack([np.zeros((1, B.N), bool), U[:-1]]) & np.isfinite(rr)
    ew = pd.Series(np.nanmean(np.where(m, np.clip(rr, -0.5, 0.5), np.nan), axis=1), index=d).fillna(0)
    L = ['# L-195：X2 加距高門檻（不足 10 檔留現金）（3 種子 × 100 路徑中位數；2010～2024-11-24）\n', '| 版本 | ' + ' | '.join(SG) + ' | 平均持股 |', '|' + '---|' * (len(SG) + 2)]
    T_ = {lab: {s: med([x for sb in SEEDS for x in R[lab][sb]], lo, hi) for s, (lo, hi) in SG.items()} for lab in R}
    for lab in R: L.append(f'| {lab} | ' + ' | '.join(f'{T_[lab][s][0]:+.1%}／{T_[lab][s][1]:.1%}／{T_[lab][s][2]:.2f}' for s in SG) + f' | {STAT[lab].n.mean():.1f} |')
    for lab, ser in (('加權報酬指數', trp), ('U 等權', ew)):
        L.append(f'| {lab} | ' + ' | '.join('{:+.1%}／{:.1%}／{:.2f}'.format(*E.met(ser.loc[lo:hi])[:3]) for lo, hi in SG.values()) + ' | — |')
    L += ['\n格式：年化／回撤／Calmar。\n', '| 版本 | ΔCalmar 2010–15 | 2016–20 | 2021–24-11 | 種子方向（10–15／16–20／21–24 是否達標） | 判定 |', '|---|---|---|---|---|---|']
    ok_ = {}
    for lab in ('k＝5%（主）', 'k＝10%', 'k＝15%'):
        dc = {s: T_[lab][s][2] - T_['X2 原版'][s][2] for s in SG}; sd = []
        for sb in SEEDS:
            a = {s: med(R[lab][sb], *SG[s])[2] - med(R['X2 原版'][sb], *SG[s])[2] for s in SG}
            sd.append(('+' if a['2010–15'] >= 0.15 else '−') + ('+' if a['2016–20'] >= -0.15 else '−') + ('+' if a['2021–24-11'] >= -0.15 else '−'))
        ok = dc['2010–15'] >= 0.15 and dc['2016–20'] >= -0.15 and dc['2021–24-11'] >= -0.15 and len(set(sd)) == 1 and sd[0] == '+++'; ok_[lab] = ok
        L.append(f"| {lab} | {dc['2010–15']:+.2f} | {dc['2016–20']:+.2f} | {dc['2021–24-11']:+.2f} | {' '.join(sd)} | {'過' if ok else '不過'} |")
    passed = ok_['k＝5%（主）'] and ok_['k＝10%'] and ok_['k＝15%']
    L.append(f"\n**判準：{'通過（主版本與高原皆成立）→ 加防禦版進入保留集驗收' if passed else '不通過'}**")
    # 描述：回檔與大盤關係
    for lab in ('X2 原版', 'k＝5%（主）'):
        pm = E.path_mean([x for sb in SEEDS for x in R[lab][sb]]).loc['2010-01-01':END]
        L += [f'\n## {lab}：最大 6 段回撤與同期大盤', '| 前高 → 谷底 | 深度 | 收復 | 加權報酬指數同期 | U 等權同期 |', '|---|---|---|---|---|']
        f = lambda s, a, b: (1 + s.loc[a:b].iloc[1:]).prod() - 1
        for e in sorted(episodes(pm), key=lambda e: e['depth'])[:6]:
            rec = f"{e['rec']:%Y-%m-%d}" if e['rec'] is not None else '未收復'
            L.append(f"| {e['peak']:%Y-%m-%d} → {e['trough']:%Y-%m-%d} | {e['depth']:.1%} | {rec} | {f(trp, e['peak'], e['trough']):+.1%} | {f(ew, e['peak'], e['trough']):+.1%} |")
        mo = lambda s: (1 + s).groupby(s.index.to_period('M')).prod() - 1
        y = mo(pm); L += ['', '| 基準 | 月 alpha 年化（t） | beta | 上漲月捕獲 | 下跌月捕獲 | 相關 |', '|---|---|---|---|---|---|']
        for bl, ser in (('加權報酬指數', trp), ('U 等權', ew)):
            x = mo(ser.loc['2010-01-01':END]).reindex(y.index); X = np.column_stack([np.ones(len(x)), x.values]); b, *_ = np.linalg.lstsq(X, y.values, rcond=None)
            e_ = y.values - X @ b; se = np.sqrt(np.diag(e_ @ e_ / (len(y) - 2) * np.linalg.inv(X.T @ X)))
            up, dn = x > 0, x < 0
            L.append(f'| {bl} | {b[0]*12:+.1%}（{b[0]/se[0]:.2f}） | {b[1]:.2f} | {y[up].mean()/x[up].mean():.0%} | {y[dn].mean()/x[dn].mean():.0%} | {np.corrcoef(x, y)[0,1]:.2f} |')
        rc = y.rolling(12).corr(mo(ew.loc['2010-01-01':END]).reindex(y.index)); rt = y.rolling(12).corr(mo(trp.loc['2010-01-01':END]).reindex(y.index))
        yrs = pd.DataFrame({'vsEW': rc, 'vsTR': rt}); yrs = yrs.groupby(yrs.index.year).mean()
        L.append('\n滾動 12 個月相關（年平均，vs U 等權／vs 加權）：' + '、'.join(f'{yy} {r.vsEW:.2f}／{r.vsTR:.2f}' for yy, r in yrs.dropna().iterrows()))
        st = STAT[lab].assign(y=d[STAT[lab].t].year).groupby('y').n.mean()
        L.append('平均持股（逐年）：' + '、'.join(f'{yy} {v:.1f}' for yy, v in st.items() if yy >= 2010))
    head = f"{'通過' if passed else '不通過'}（主版本 ΔCalmar {T_['k＝5%（主）']['2010–15'][2]-T_['X2 原版']['2010–15'][2]:+.2f}／{T_['k＝5%（主）']['2016–20'][2]-T_['X2 原版']['2016–20'][2]:+.2f}／{T_['k＝5%（主）']['2021–24-11'][2]-T_['X2 原版']['2021–24-11'][2]:+.2f}）"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=3)


if __name__ == '__main__':
    print(main()['summary'])
