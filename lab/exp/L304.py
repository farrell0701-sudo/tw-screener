# L-304：X2 兩因子版＋波動目標（每月 w＝min(1, 3 年中位波動／近期波動)）。判準見 registry_L.md L-304。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
import evalu as E
from L191 import CapSim

SEEDS = (1000, 2000, 3000); NP = 100; END = '2024-11-24'; HALF = 0.00385
SG = {'2005–09': ('2005-01-01', '2009-12-31'), '2010–15': ('2010-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'), '2021–24-11': ('2021-01-01', END)}
VAR = {'V1': ('own', 63, 1.0), 'V2': ('own', 126, 1.0), 'V3': ('mkt', 63, 1.0), 'V4': ('mkt', 126, 1.0), 'V5': ('own', 63, 0.8)}


def weights(src, lb, mult, rdd):
    vol = src.rolling(lb, min_periods=int(lb * .8)).std() * np.sqrt(252)
    tgt = vol.rolling(756, min_periods=252).median() * mult
    w = (tgt / vol).clip(upper=1.0).shift(1)                       # 換股日用前一日以前資料
    wm = w.reindex(rdd).fillna(1.0)
    return wm


def scale(r, wm):
    """r：日報酬；wm：換股日的 w（從換股日次日起適用到下個換股日）"""
    w = pd.Series(np.nan, index=r.index); w.loc[wm.index.intersection(r.index)] = wm.reindex(wm.index.intersection(r.index)).to_numpy()
    w = w.shift(1).ffill().fillna(1.0)
    dw = w.diff().abs().fillna(0)
    return w * r - dw * HALF, w


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
    S = dict(engine.load_spec('x_dh5'), start='2005-01-01', filters=[], pool={'factor': 'R4M', 'top_pct': 0.10, 'min_universe': 50},
             costs={'fee': 0.00085, 'tax': 0.003, 'slip': 0.0015})
    sim = CapSim(S, B, 10); U = sim.U
    R4 = np.asarray(B.get('R4M'), np.float64); DH = np.asarray(B.get('DHC250'), np.float64); COMP = np.full((T, N), np.nan)
    for t in sim.rd:
        jj = np.nonzero(U[t])[0]; f = pd.DataFrame({'a': R4[t, jj], 'b': DH[t, jj]})
        ok = f.notna().all(axis=1).to_numpy()
        if ok.sum() < 200: continue
        COMP[t, jj[ok]] = f[ok].rank(pct=True).mean(axis=1).to_numpy()
    sim.PF = COMP; sim._lists = {}
    rdd = pd.DatetimeIndex([d[t] for t in sim.rd])
    trp = pd.Series(B.get('TAIEX_TR_RET'), index=d).fillna(0)
    P = {sb: [sim.path(p, sb, end=END)[0] for p in range(NP)] for sb in SEEDS}
    out = {'未縮放': P}; W = {}
    wm_mkt = {lb: weights(trp, lb, 1.0, rdd) for lb in (63, 126)}
    for v, (src, lb, mult) in VAR.items():
        out[v] = {}; ws = []
        for sb in SEEDS:
            lst = []
            for r in P[sb]:
                r = r.fillna(0)
                wm = weights(r, lb, mult, rdd) if src == 'own' else wm_mkt[lb]
                s, w = scale(r, wm); lst.append(s); ws.append(w)
            out[v][sb] = lst
        W[v] = pd.concat(ws, axis=1).mean(axis=1)
    med = lambda PP, lo, hi: np.nanmedian(np.array([E.met(p.loc[lo:hi]) for p in PP]), axis=0)
    M = {k: {sb: {g: med(out[k][sb], lo, hi) for g, (lo, hi) in SG.items()} for sb in SEEDS} for k in out}
    MA = {k: {g: med([x for sb in SEEDS for x in out[k][sb]], lo, hi) for g, (lo, hi) in SG.items()} for k in out}
    L = ['# L-304：X2 兩因子版＋波動目標（3 種子 × 100 路徑中位數；2005～2024-11-24）\n', '| 版本 | ' + ' | '.join(SG) + ' | 平均 w |', '|' + '---|' * (len(SG) + 2)]
    for k in out:
        L.append(f'| {k} | ' + ' | '.join('{:+.1%}／{:.1%}／{:.2f}'.format(*MA[k][g][:3]) for g in SG) + f' | {W[k].loc[:END].mean():.2f} |' if k in W else f'| {k} | ' + ' | '.join('{:+.1%}／{:.1%}／{:.2f}'.format(*MA[k][g][:3]) for g in SG) + ' | 1.00 |')
    L.append('\n格式：年化／最大回撤／Calmar。')
    def ok12(k, sb=None):
        m = M[k][sb] if sb else MA[k]; b = M['未縮放'][sb] if sb else MA['未縮放']
        c1 = (m['2005–09'][1] - b['2005–09'][1] >= 0.15) and m['2005–09'][2] >= 1.0
        c2 = all(m[g][2] >= b[g][2] - 0.15 for g in ('2010–15', '2016–20', '2021–24-11'))
        return c1, c2
    L += ['\n| 變體 | Δ回撤 2005–09 | ΔCalmar 2005–09／2010–15／2016–20／2021–24 | ①② | 種子 ①②（1000／2000／3000） |', '|---|---|---|---|---|']
    res = {}
    for k in VAR:
        c1, c2 = ok12(k); sd = [all(ok12(k, sb)) for sb in SEEDS]; res[k] = (c1, c2, sum(sd) >= 2)
        dC = '／'.join(f'{MA[k][g][2] - MA["未縮放"][g][2]:+.2f}' for g in SG)
        L.append(f'| {k} | {MA[k]["2005–09"][1] - MA["未縮放"]["2005–09"][1]:+.1%} | {dC} | {"✓" if c1 else "✗"}{"✓" if c2 else "✗"} | {"".join("✓" if x else "✗" for x in sd)} |')
    nb = sum(res[k][0] and res[k][1] for k in ('V2', 'V3', 'V5'))
    passV1 = res['V1'][0] and res['V1'][1] and res['V1'][2] and nb >= 2
    L.append(f'\n高原：V1 鄰居（V2、V3、V5）符合 ①② 的有 {nb} 個（需 ≥2）')
    yw = pd.DataFrame({k: W[k].loc[:END].groupby(W[k].loc[:END].index.year).mean() for k in VAR})
    L += ['\n## 各年平均持股比例 w', yw.to_markdown(floatfmt='.2f')]
    w08 = W['V1'].loc['2007-06-01':'2009-12-31']; mw = w08.groupby(w08.index.to_period('M')).mean()
    L += ['\n## V1 2007-06～2009-12 逐月 w', ' '.join(f'{k}: {v:.2f}' for k, v in mw.items())]
    yr = lambda s: s.groupby(s.index.year).apply(lambda x: (1 + x).prod() - 1)
    pm = {k: E.path_mean([x for sb in SEEDS for x in out[k][sb]]) for k in ('未縮放', 'V1', 'V3')}
    Y = pd.DataFrame({k: yr(v) for k, v in pm.items()}); L += ['\n## 年度（路徑平均）', Y.to_markdown(floatfmt='+.1%')]
    xs = full.FullSim(engine.load_spec('x_dh5'), B); X = E.path_mean([xs.path(p, 1000, end=END)[0] for p in range(100)])
    cb = engine.make_sim('small_combo', B).run(100)['mean']
    L.append(f"\n相關（2005～2024-11，V1）：vs x_dh5 {pm['V1'].corr(X.reindex(pm['V1'].index)):.2f}、vs 定版 {pm['V1'].corr(cb.reindex(pm['V1'].index)):.2f}")
    for k in ('未縮放', 'V1'):
        e = (1 + pm[k]).cumprod(); dd = e / e.cummax() - 1; tt = dd.idxmin(); pk = e.loc[:tt].idxmax(); L.append(f'- {k} 全期最大回撤（路徑平均）{dd.min():.1%}：{pk.date()}→{tt.date()}')
    head = ('V1 候選採用（下一步 L-305 保留集驗收）' if passV1 else 'V1 不通過') + f"（2005–09 回撤 {MA['未縮放']['2005–09'][1]:.1%}→{MA['V1']['2005–09'][1]:.1%}、Calmar {MA['V1']['2005–09'][2]:.2f}；①{'✓' if res['V1'][0] else '✗'}②{'✓' if res['V1'][1] else '✗'}③{'✓' if res['V1'][2] else '✗'}④{'✓' if nb >= 2 else '✗'}）"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=5)


if __name__ == '__main__':
    print(main()['summary'])
