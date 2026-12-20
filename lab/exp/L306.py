# L-306：定版合併版——T1 閒置現金每週借給 T2 持股（W_ALL／W_200／W_200H）。判準見 registry_L.md L-306。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E
from rank import RankSim, mix_series

SEEDS = (1000, 2000, 3000); NP = 100; END = '2026-11-13'
SG = {'2005–15': ('2005-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'), '2021–26': ('2021-01-01', END)}
HO = ('2024-11-25', END)
BUY, SELL = 0.00085 + 0.0015, 0.00085 + 0.003 + 0.0015
DB = 0.05
VAR = {'W_ALL': (False, 1.0), 'W_200': (True, 1.0), 'W_200H': (True, 0.5)}


def lend(r1, e1, r2, e2, below, gate, frac):
    """回傳 T1 子帳戶新日報酬、每日借出比例 f、每日成本。"""
    idx = r1.index; e1 = e1.reindex(idx).ffill().fillna(1.0).to_numpy(); e2 = e2.reindex(idx).ffill().fillna(0.0).to_numpy()
    r1v = r1.to_numpy(); r2v = r2.reindex(idx).fillna(0).to_numpy(); bl = below.reindex(idx).fillna(False).to_numpy()
    wk = idx.to_period('W'); last = np.r_[wk[1:] != wk[:-1], True]   # 每週最後一個交易日
    n = len(idx); f = np.zeros(n); cost = np.zeros(n); fw = 0.0
    for t in range(1, n):
        ft = f[t - 1]; cash = max(0.0, 1 - e1[t - 1])
        if last[t - 1]:
            fw = 0.0 if (gate and bl[t - 1]) else cash * frac
            if abs(fw - ft) >= DB or fw == 0.0: ft = fw
        if ft > cash + DB: ft = cash                                   # T1 買股：先賣回借出部分（< DB 視為市值漂移，不交易）
        d_ = ft - f[t - 1]
        cost[t] = d_ * BUY if d_ > 0 else -d_ * SELL
        f[t] = ft
    h2 = np.where(np.r_[0, e2[:-1]] >= 0.05, r2v / np.maximum(np.r_[1, e2[:-1]], 1e-9), 0.0)
    return pd.Series(r1v + f * h2 - cost, index=idx), pd.Series(f, index=idx), pd.Series(cost, index=idx)


def main():
    B = Base(); s1 = RankSim(engine.load_spec('v41'), B); s2 = RankSim(engine.load_spec('x1'), B)
    d = pd.DatetimeIndex(B.dates); below = pd.Series(np.asarray(s2.block, bool), index=d)
    P1 = {sb: [s1.path(p, seed_base=sb) for p in range(NP)] for sb in SEEDS}
    P2 = {sb: [s2.path(p, seed_base=sb) for p in range(NP)] for sb in SEEDS}
    M = {'基準': {}, **{k: {} for k in VAR}}; FX = {k: [] for k in VAR}; CX = {k: [] for k in VAR}
    for sb in SEEDS:
        M['基準'][sb] = []; [M[k].__setitem__(sb, []) for k in VAR]
        for i in range(NP):
            r1, _, e1 = P1[sb][i]; r2, _, e2 = P2[sb][i]
            M['基準'][sb].append(mix_series([r2, r1], [0.6, 0.4]))
            for k, (g, fr) in VAR.items():
                nr1, f, c = lend(r1, e1, r2, e2, below, g, fr)
                M[k][sb].append(mix_series([r2, nr1], [0.6, 0.4]))
                if sb == SEEDS[0]: FX[k].append(f); CX[k].append(c)
    allp = lambda D: [x for sb in SEEDS for x in D[sb]]
    med = lambda PP, lo, hi: np.nanmedian(np.array([E.met(p.loc[lo:hi]) for p in PP]), axis=0)
    T_ = {c: {s: med(allp(M[c]), lo, hi) for s, (lo, hi) in SG.items()} for c in M}
    H_ = {c: med(allp(M[c]), *HO) for c in M}
    L = ['# L-306：定版合併版——T1 閒置現金每週借給 T2 持股（3 種子 × 100 路徑中位數）\n', '格式：年化／回撤／Calmar\n',
         '| 版本 | ' + ' | '.join(SG) + ' | 2024-11-25～2026-11-13（一致性） |', '|' + '---|' * (len(SG) + 2)]
    for c in M: L.append(f'| {c} | ' + ' | '.join(f'{T_[c][s][0]:+.1%}／{T_[c][s][1]:.1%}／{T_[c][s][2]:.2f}' for s in SG) + f' | {H_[c][0]:+.1%}／{H_[c][1]:.1%}／{H_[c][2]:.2f} |')
    base = E.path_mean(allp(M['基準'])); res = {}
    for c in VAR:
        dC = {s: T_[c][s][2] - T_['基準'][s][2] for s in SG}; dd = T_[c]['2005–15'][1] - T_['基準']['2005–15'][1]
        pv = E.boot_p(E.path_mean(allp(M[c])), base, lo='2016-01-01', hi=END)
        sd = [''.join('+' if med(M[c][sb], *SG[s])[2] - med(M['基準'][sb], *SG[s])[2] > 0 else '−' for s in SG) for sb in SEEDS]
        res[c] = dict(dC=dC, dd=dd, pv=pv, sd=sd, c1=dC['2016–20'] >= .15 and dC['2021–26'] >= .15, c2=pv >= .8, c3=dd >= -.05,
                      c4=sum(1 for x in sd if x[1] == '+' and x[2] == '+') >= 2)
    for c in VAR: res[c]['c5'] = res['W_200H']['dC']['2016–20'] >= 0 and res['W_200H']['dC']['2021–26'] >= 0 if c == 'W_200' else None
    veto = all(res[c]['dC']['2005–15'] < 0 for c in VAR)
    def verdict(c):
        r = res[c]
        if veto: return '否決（L-104：全部變體 2005–15 變差）'
        ok5 = r['c5'] if r['c5'] is not None else True
        if r['c1'] and r['c2'] and r['c3'] and r['c4'] and ok5: return '候選採用（須獨立複核）'
        if r['c3'] and all(abs(v) < .15 for v in (r['dC']['2016–20'], r['dC']['2021–26'])): return '無差別（不採用）'
        return '不採用'
    L += ['\n## 判定（相對定版）', '| 變體 | ΔCalmar 2005–15 | 2016–20 | 2021–26 | Δ回撤 2005–15 | P（2016–26） | 種子方向（三段×3） | 高原 | 判定 |', '|---|---|---|---|---|---|---|---|---|']
    for c in VAR:
        r = res[c]
        L.append(f"| {c} | {r['dC']['2005–15']:+.2f} | {r['dC']['2016–20']:+.2f} | {r['dC']['2021–26']:+.2f} | {r['dd'] * 100:+.1f}pt | {r['pv']:.2f} | {' '.join(r['sd'])} | "
                 f"{'—' if r['c5'] is None else ('✓' if r['c5'] else '✗')} | {verdict(c)} |")
    # 必報
    e1m = pd.concat([x[2] for x in P1[SEEDS[0]]], axis=1).mean(1); e2m = pd.concat([x[2] for x in P2[SEEDS[0]]], axis=1).mean(1)
    L += ['\n## 必報（種子 1000，100 路徑平均；2005-01～2026-11-13）', '| 變體 | 平均借出（T1 子帳戶） | T2 有效權重 平均／最高 | 總持股比例 平均 | 每年調整成本（占合併版） |', '|---|---|---|---|---|']
    L.append(f'| 基準 | 0% | 60%／60% | {(0.6 * e2m + 0.4 * e1m).loc[:END].mean():.0%} | 0 |')
    for c in VAR:
        f = pd.concat(FX[c], axis=1).mean(1).loc[:END]; cs = pd.concat(CX[c], axis=1).mean(1).loc[:END]
        ew = 0.6 + 0.4 * f; tot = 0.6 * e2m.reindex(f.index) + 0.4 * (e1m.reindex(f.index) + f)
        L.append(f'| {c} | {f.mean():.0%} | {ew.mean():.0%}／{ew.max():.0%} | {tot.mean():.0%} | {cs.groupby(cs.index.year).sum().mean() * 0.4:.2%} |')
    yr = lambda s: s.groupby(s.index.year).apply(lambda x: (1 + x).prod() - 1)
    Y = pd.DataFrame({c: yr(E.path_mean(allp(M[c])).loc[:END]) for c in M})
    L += ['\n## 年度（300 路徑平均日報酬）', Y.to_markdown(floatfmt='+.1%')]
    xs = full.FullSim(engine.load_spec('x_dh5'), B); X = E.path_mean([xs.path(p, 1000, end=END)[0] for p in range(20)])
    L.append('\n## 與 X1 主候選（20 路徑）日報酬相關：' + '、'.join(f'{c} {E.path_mean(allp(M[c])).loc["2005":END].corr(X.loc["2005":END]):.2f}' for c in M))
    var = 0.26 ** 2 / 252
    L.append('\nDSR（全域 N＝859）：' + '、'.join(f"{c} {E.dsr(E.path_mean(allp(M[c])).loc['2005':END], 859, var):.3f}" for c in VAR))
    L.insert(1, '**結論：' + '；'.join(f'{c} {verdict(c)}' for c in VAR) + '**\n')
    return dict(summary='\n'.join(L) + '\n', headline='；'.join(f'{c} {verdict(c)}' for c in VAR), n_variants=3)


if __name__ == '__main__':
    print(main()['summary'])
