# M-486：X1 主候選下跌月拆解——曝險（持股比例 × 持股 beta × 大盤）vs 殘差。判準見 registry_M.md M-486。資料止於 2026-10-30。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full

END = pd.Timestamp('2026-10-31'); REC = pd.Period('2025-01', 'M'); W = 120; NB = 10000


def pc(x, d=1): return '—' if x is None or not np.isfinite(x) else f'{x * 100:+.{d}f}%'


def main():
    B = Base(); sim = full.FullSim(engine.load_spec('x_dh5'), B); d = sim.dates; T = int(d.searchsorted(END, side='right'))
    V = sim.V; C = np.where(V, sim.CA, np.nan)
    m = np.asarray(B.get('TAIEX_TR_RET'), np.float64); Cf = sim.Cf
    with np.errstate(all='ignore'): R = Cf[1:] / Cf[:-1] - 1
    R = np.vstack([np.full(sim.N, np.nan), R]); R[~V] = np.nan; R[~np.isfinite(R)] = np.nan
    beta = np.full(sim.N, np.nan); co = np.zeros((sim.N, 3)); sd = np.nan
    i0 = int(d.searchsorted(pd.Timestamp('2005-01-01'))); A = full.Account(sim, 1.0, 0.0, np.random.default_rng(0)); rows = []
    pw = np.zeros(sim.N); fillb = 0
    for i in range(i0, T):
        r = A.step(i, i0)
        ex = float(pw.sum()); h = pw > 0; eb = float((pw[h] * beta[h]).sum()) if h.any() else 0.0
        rows.append((d[i], r, m[i], ex, eb, eb * m[i], sd if h.any() else 0.0))
        if i in sim.RD:                                   # 換股日收盤：更新名單個股的事前 beta
            L = sim.lists(i); a = i - W + 1; X = np.column_stack([np.ones(W), m[a:i + 1], m[a - 1:i]])
            for j in L:
                y = R[a:i + 1, j]; ok = np.isfinite(y)
                if ok.sum() >= 60: c = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]; co[j] = c; beta[j] = c[1] + c[2]
                else: beta[j] = np.nan
            bad = [j for j in L if not np.isfinite(beta[j])]; fillb += len(bad)
            if bad:
                md = np.nanmedian(beta[L]) if len(bad) < len(L) else 1.0
                for j in bad: beta[j] = md; co[j] = (0, md, 0)
        eq = A.eqp; pw = np.where(A.sh > 0, A.sh * Cf[i] / eq, 0.0)
        if (i - 1) in sim.RD and (pw > 0).any():          # 換股執行日收盤：以新持股回算過去 120 日殘差波動
            t = i - 1; a = t - W + 1; X = np.column_stack([np.ones(W), m[a:t + 1], m[a - 1:t]]); J = np.nonzero(pw)[0]
            E = np.nan_to_num(R[a:t + 1][:, J] - X @ co[J].T); sd = float((E @ pw[J]).std(ddof=1))
    D = pd.DataFrame(rows, columns=['d', 'x', 'm', 'ex', 'eb', 'exp', 'sd']).set_index('d')
    D['var'] = D.sd ** 2; g = D.index.to_period('M')
    M = pd.DataFrame({'大盤': D.m.groupby(g).sum(), 'X1': D.x.groupby(g).sum(), '持股比例': D.ex.groupby(g).mean(), '曝險倍數': D.eb.groupby(g).mean(), '曝險預期': D.exp.groupby(g).sum(), 'v': D['var'].groupby(g).sum()})
    M['持股beta'] = M.曝險倍數 / M.持股比例.where(M.持股比例 > .02); M['殘差'] = M.X1 - M.曝險預期; M['z'] = M.殘差 / np.sqrt(M.v.where(M.v > 0))
    M['大盤月報酬'] = (1 + D.m).groupby(g).prod() - 1
    U = np.vstack([np.zeros((1, sim.N), bool), sim.U[:-1]]); ew = pd.Series([np.nanmean(R[i][U[i]]) if U[i].any() else 0 for i in range(i0, T)], index=D.index); M['股池等權'] = ew.groupby(g).sum()
    M = M[M.index >= pd.Period('2005-03', 'M')]          # 2005-02 才第一次換股
    rng = np.random.default_rng(7)

    def comp(mask, hist=None):
        S = M[mask & M.z.notna()]; H = S[S.index < REC] if hist is None else S[(S.index >= hist[0]) & (S.index <= hist[1])]; N = S[S.index >= REC]
        if len(N) == 0 or len(H) == 0: return None
        ix = rng.integers(0, len(H), (NB, len(N))) if len(N) > len(H) else np.array([rng.choice(len(H), len(N), replace=False) for _ in range(NB)])
        bz = H.z.to_numpy()[ix].mean(1); be = H.曝險倍數.to_numpy()[ix].mean(1)
        return dict(歷史月數=len(H), 近期月數=len(N), z歷史=H.z.mean(), z近期=N.z.mean(), z百分位=(bz <= N.z.mean()).mean(), 倍數歷史=H.曝險倍數.mean(), 倍數近期=N.曝險倍數.mean(),
                    倍數比=N.曝險倍數.mean() / H.曝險倍數.mean(), 倍數百分位=(be <= N.曝險倍數.mean()).mean(), 持股歷史=H.持股比例.mean(), 持股近期=N.持股比例.mean(), beta歷史=H.持股beta.mean(), beta近期=N.持股beta.mean(),
                    X歷史=H.X1.mean(), X近期=N.X1.mean(), m歷史=H.大盤.mean(), m近期=N.大盤.mean(), e歷史=H.曝險預期.mean(), e近期=N.曝險預期.mean(), r歷史=H.殘差.mean(), r近期=N.殘差.mean())
    dn = M.大盤月報酬 <= -.03; up = M.大盤月報酬 >= .03; c = comp(dn); u = comp(up)
    Aok = c['z百分位'] <= .05; Bok = c['倍數比'] >= 1.3 and c['倍數百分位'] >= .95
    skipped = int((dn & M.z.isna()).sum())
    ver = '選股本身異常，排入複核問題' if Aok else ('放大倍數變高，跌幅可解釋；選股殘差未見異常' if Bok else '在歷史範圍內')

    def tab(mask):
        S = M[mask & (M.index >= REC)]
        return pd.DataFrame({'大盤': S.大盤.map(pc), 'X1': S.X1.map(pc), '股池等權': S.股池等權.map(pc), '持股比例': S.持股比例.map(lambda x: f'{x:.0%}'), '持股 beta': S.持股beta.map(lambda x: f'{x:.2f}'), '曝險倍數': S.曝險倍數.map(lambda x: f'{x:.2f}'),
                             '曝險預期': S.曝險預期.map(pc), '殘差': S.殘差.map(pc), 'z': S.z.map(lambda x: f'{x:+.2f}')}, index=S.index.astype(str))
    def side(k):
        return pd.DataFrame({'歷史（2005–24）': [k['歷史月數'], pc(k['m歷史']), pc(k['X歷史']), pc(k['e歷史']), pc(k['r歷史']), f"{k['z歷史']:+.2f}", f"{k['持股歷史']:.0%}", f"{k['beta歷史']:.2f}", f"{k['倍數歷史']:.2f}"],
                             '近期（2025-01～2026-10）': [k['近期月數'], pc(k['m近期']), pc(k['X近期']), pc(k['e近期']), pc(k['r近期']), f"{k['z近期']:+.2f}", f"{k['持股近期']:.0%}", f"{k['beta近期']:.2f}", f"{k['倍數近期']:.2f}"]},
                            index=['月數', '大盤平均', 'X1 平均', '曝險預期', '殘差', '平均 z', '持股比例', '持股 beta', '曝險倍數'])
    L_ = np.log(c['倍數比']); se = []
    for n, k in (('≤ 0%', comp(M.大盤月報酬 <= 0)), ('≤ −3%（主）', c), ('≤ −5%', comp(M.大盤月報酬 <= -.05)), ('≤ −3%，歷史只用 2005–15', comp(dn, (pd.Period('2005-03'), pd.Period('2015-12')))), ('≤ −3%，歷史只用 2016–24', comp(dn, (pd.Period('2016-01'), pd.Period('2024-12')))), ('上漲月 ≥ +3%（對照）', u)):
        if k: se.append({'條件': n, '歷史／近期月數': f"{k['歷史月數']}／{k['近期月數']}", 'z 歷史': f"{k['z歷史']:+.2f}", 'z 近期': f"{k['z近期']:+.2f}", 'z 百分位': f"{k['z百分位']:.0%}", '倍數比': f"{k['倍數比']:.2f}", '倍數百分位': f"{k['倍數百分位']:.0%}"})
    Y = M.groupby(M.index.year).agg(持股比例=('持股比例', 'mean'), beta=('持股beta', 'mean'), 倍數=('曝險倍數', 'mean'), z=('z', 'mean')); Y = pd.DataFrame({'持股比例': Y.持股比例.map(lambda x: f'{x:.0%}'), '持股 beta': Y.beta.map('{:.2f}'.format), '曝險倍數': Y.倍數.map('{:.2f}'.format), '全年平均 z': Y.z.map('{:+.2f}'.format)}); Y.index = Y.index.astype(str)
    hz = M[dn & (M.index < REC) & M.z.notna()].z
    S = ['# M-486：X1 主候選下跌月拆解（曝險 vs 選股殘差）\n', f'**結論：{ver}**\n',
         f"- A 選股異常：近期平均 z {c['z近期']:+.2f}（歷史 {c['z歷史']:+.2f}），百分位 {c['z百分位']:.1%}（判準 ≤ 5%）→ {'異常' if Aok else '未見異常'}",
         f"- B 曝險變高：倍數 {c['倍數歷史']:.2f} → {c['倍數近期']:.2f}（{c['倍數比']:.2f} 倍，判準 ≥ 1.3），百分位 {c['倍數百分位']:.1%}（判準 ≥ 95%）→ {'成立' if Bok else '不成立'}",
         f"- 倍數上升的來源（以平均值取對數）：持股比例 {np.log(c['持股近期'] / c['持股歷史']) / L_:.0%}、持股 beta 與交互 {1 - np.log(c['持股近期'] / c['持股歷史']) / L_:.0%}",
         f'- 空手而無法算 z 的下跌月 {skipped} 個（不計入）；beta 用中位數補 {fillb} 檔次；歷史下跌月 z 標準差 {hz.std():.2f}、z ≤ −1.5 占 {(hz <= -1.5).mean():.0%}',
         '\n## 下跌月（大盤 ≤ −3%）：歷史 vs 近期', side(c).to_markdown(), '\n## 近期每個下跌月（日報酬相加）', tab(dn).to_markdown(),
         '\n## 對照：上漲月（大盤 ≥ +3%）', side(u).to_markdown(), '\n## 近期每個上漲月', tab(up).to_markdown(), '\n## 敏感度', pd.DataFrame(se).to_markdown(index=False), '\n## 每年平均（2026 到 10 月）', Y.to_markdown()]
    main.frame = M                                        # 供 M486_check.py 使用
    return dict(summary='\n'.join(S) + '\n', n_variants=0, headline=f"{ver}（z {c['z近期']:+.2f}、百分位 {c['z百分位']:.0%}；曝險倍數 {c['倍數歷史']:.2f}→{c['倍數近期']:.2f}）")


if __name__ == '__main__':
    print(main()['summary'])
