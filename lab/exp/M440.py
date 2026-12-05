# M-440：營收股池 G1（突破 250 日高）檔數的擇時力（開盤口徑、奇偶交叉）＋G1 優先排序觀察。判準見 registry_M.md M-440。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E
from M438 import END

PER = (('2005–15', '2005-01-01', '2015-12-31'), ('2016–24', '2016-01-01', '2024-12-31'))


def ols(y, X):
    X = np.column_stack([np.ones(len(y)), X]); b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b; s2 = e @ e / (len(y) - X.shape[1]); se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return b[1:], (b / se)[1:]


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates)
    sim = full.FullSim(engine.load_spec('x_dh5'), B)
    V = np.asarray(B.F['VALID'], bool); C = pd.DataFrame(np.where(V, np.asarray(B.get('CAff'), np.float64), np.nan))
    prevmax = C.apply(lambda s: s.dropna().shift(1).rolling(250, min_periods=200).max().reindex(s.index)).ffill().to_numpy()
    c = C.to_numpy()
    OA = np.asarray(B.get('OA'), np.float64); OA = np.where(V & (OA > 0), OA, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy()
    LU = np.asarray(B.get('LUL'), bool); U = np.asarray(B.get('U'), bool); R4 = np.asarray(B.get('R4M'), np.float64)
    odd = (pd.Series(B.sid).str[-1].astype(int) % 2 == 1).to_numpy()
    rd = [i for i in sim.rd if d[i] <= END and i + 1 < len(d)]; rows = []
    for a, b in zip(rd[:-1], rd[1:]):
        e0, e1 = a + 1, b + 1
        ur = U[a] & np.isfinite(R4[a]); rp = np.full(B.N, np.nan); rp[ur] = pd.Series(R4[a][ur]).rank(pct=True).to_numpy()
        pool = np.nonzero((rp > 0.9) & np.isfinite(c[a]) & np.isfinite(prevmax[a]))[0]
        D = np.full(B.N, np.nan); D[pool] = c[a, pool] / prevmax[a, pool] - 1
        g1 = np.zeros(B.N, bool); g1[pool] = D[pool] > 0
        xl = np.zeros(B.N, bool); xl[sim.lists(a)] = True
        ok = np.isfinite(OA[e0]) & ~LU[e0]; r = np.clip(OAf[e1] / OA[e0] - 1, -0.9, 5)
        rec = dict(t=d[a], g1_all=int(g1.sum()), x_all=int(xl.sum()))
        for nm, m in (('o', odd), ('e', ~odd)):
            rec[f'g1_{nm}'] = int((g1 & m).sum()); rec[f'x_{nm}'] = int((xl & m).sum())
            sel = xl & m & ok; rec[f'tx_{nm}'] = r[sel].mean() if sel.any() else np.nan
        # B：G1 優先取 10 檔 vs 全部名單等權（只在名單 > 10 檔）
        jj = np.nonzero(xl)[0]
        if len(jj) > 10:
            key = sorted(jj, key=lambda j: (not g1[j], -R4[a, j])); top = [j for j in key[:10]]
            ra = r[jj][ok[jj]]; rt = r[top][ok[top]]
            rec['ord_gain'] = (rt.mean() if len(rt) else 0) - (ra.mean() if len(ra) else 0)
        rows.append(rec)
    R = pd.DataFrame(rows).set_index('t')
    L = [f'# M-440：G1 檔數擇時（開盤口徑、奇偶交叉；{R.index.min():%Y-%m}～{R.index.max():%Y-%m}，{len(R)} 個月）\n',
         f"G1 檔數（全部代碼）平均 {R.g1_all.mean():.1f}、中位數 {R.g1_all.median():.0f}；X 名單平均 {R.x_all.mean():.1f}；"
         f"相關 G1 檔數 vs X 檔數：全部 {R.g1_all.corr(R.x_all):.2f}、奇數 {R.g1_o.corr(R.x_o):.2f}、偶數 {R.g1_e.corr(R.x_e):.2f}\n",
         '## A. 三分位（訊號一側代碼 → 另一側 X 名單等權月報酬）', '| 期間 | 方向 | 低 | 中 | 高 | 高 − 低 |', '|---|---|---|---|---|---|']
    spreads = {}
    for pn, s0, s1 in PER:
        S = R.loc[s0:s1]; sp = []
        for sig, tg, lab in (('g1_o', 'tx_e', '奇 → 偶'), ('g1_e', 'tx_o', '偶 → 奇')):
            T = S[[sig, tg]].dropna(); q = pd.qcut(T[sig].rank(method='first'), 3, labels=['低', '中', '高'])
            m = T.groupby(q, observed=True)[tg].mean(); sp.append(m['高'] - m['低'])
            L.append(f"| {pn} | {lab} | {m['低']:+.2%} | {m['中']:+.2%} | {m['高']:+.2%} | {sp[-1]:+.2%} |")
        spreads[pn] = np.mean(sp); L.append(f'| {pn} | 兩方向平均 | | | | **{spreads[pn]:+.2%}** |')
    st = []
    for sig, xc, tg in (('g1_o', 'x_o', 'tx_e'), ('g1_e', 'x_e', 'tx_o')):
        T = R[[sig, xc, tg]].dropna(); z = (T[[sig, xc]] - T[[sig, xc]].mean()) / T[[sig, xc]].std(); st.append(pd.DataFrame({'y': T[tg], 'g': z[sig], 'x': z[xc]}))
    st = pd.concat(st); bb, tt = ols(st.y.to_numpy(), st[['g', 'x']].to_numpy()); b1, t1 = ols(st.y.to_numpy(), st[['g']].to_numpy())
    L += ['', f'疊合迴歸（2005–24，n={len(st)}）：只放 G1 → 係數 {b1[0]:+.2%}／1 SD（t {t1[0]:.2f}）；控制 X 檔數 → G1 {bb[0]:+.2%}（t {tt[0]:.2f}）、X 檔數 {bb[1]:+.2%}（t {tt[1]:.2f}）']
    s1, s2 = spreads['2005–15'], spreads['2016–24']
    ok = abs(s1) >= 0.015 and abs(s2) >= 0.015 and np.sign(s1) == np.sign(s2) and abs(tt[0]) >= 2 and np.sign(bb[0]) == np.sign(s1)
    L.append(f"\n**判準：{'通過（可登記 L-191）' if ok else '不通過（G1 廣度擇時結案）'}**\n")
    # 補充：X 主候選組合月報酬
    X = E.path_mean(sim.run(100, seed_base=1000, end=str(END.date()))['paths'])
    idx = list(R.index) + [d[rd[-1]]]; xm = [(1 + X.loc[(X.index > idx[k]) & (X.index <= idx[k + 1])]).prod() - 1 for k in range(len(R))]
    R['xm'] = xm; L += ['## 補充（不判準）：X 主候選組合月報酬 × 全部代碼 G1 檔數三分位', '| 期間 | 低 | 中 | 高 | 高 − 低 |', '|---|---|---|---|---|']
    for pn, s0, s1_ in PER + (('全期', '2005', '2024'),):
        S = R.loc[s0:s1_]; q = pd.qcut(S.g1_all.rank(method='first'), 3, labels=['低', '中', '高']); m = S.groupby(q, observed=True).xm.mean()
        L.append(f"| {pn} | {m['低']:+.2%} | {m['中']:+.2%} | {m['高']:+.2%} | {m['高'] - m['低']:+.2%} |")
    L += ['', '## B. G1 優先排序（觀察）：名單 > 10 檔月份，G1 優先取 10 檔 − 全部名單等權', '| 期間 | 月數 | > 10 檔月份比例 | 平均差（該等月份） | 攤到全部月份 | t |', '|---|---|---|---|---|---|']
    for pn, s0, s1_ in PER:
        S = R.loc[s0:s1_]; o = S.ord_gain.dropna(); t = o.mean() / o.std() * np.sqrt(len(o)) if len(o) > 2 else np.nan
        L.append(f'| {pn} | {len(S)} | {len(o) / len(S):.0%} | {o.mean():+.2%} | {o.sum() / len(S):+.2%} | {t:.2f} |')
    return dict(summary='\n'.join(L) + '\n', headline=f"G1 廣度擇時{'通過' if ok else '不通過'}（{s1:+.2%}／{s2:+.2%}、t {tt[0]:.2f}）", n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
