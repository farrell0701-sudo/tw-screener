# M-412／M-412B：X 外部擇時因子（F1 廣度背離、F2 候選數急降、F3 波動急升）預測 X 下期報酬與回撤。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E


def xmonthly(B, fs, d):
    cache = LAB / 'cache' / 'M412' / 'xmean.pkl'
    if cache.exists(): return pd.read_pickle(cache)
    S = dict(engine.load_spec('x_dh5')); S['costs'] = dict(S['costs'], slip=0.0015); sim = full.FullSim(S, B)
    m = E.path_mean(sim.run(100, seed_base=1000, end='2024-12-31')['paths'])
    cache.parent.mkdir(parents=True, exist_ok=True); m.to_pickle(cache); return m


def main(LO='2005-02-01', HI='2015-12-31', tag='M-412'):
    B = Base(); d = pd.DatetimeIndex(B.dates); T = len(d)
    fs = full.FullSim(engine.load_spec('x_dh5'), B); U = fs.U
    R4 = np.asarray(B.get('R4M'), np.float64); WR = np.asarray(B.get('WR50'), np.float64)
    idx = B.P['index']; P = idx['TAIEX_P'].reindex(d).ffill(); TR = idx['TAIEX_TR'].reindex(d).ffill()
    br = pd.Series(np.nanmean(np.where(U, (WR < 20).astype(float), np.nan), axis=1), index=d)
    br20 = br.rolling(20).mean(); vol = np.log(P).diff().rolling(20).std() * np.sqrt(252)
    xm = xmonthly(B, fs, d)
    RD = sorted(fs.rd); n = {}
    for i in RD:
        ur = U[i] & np.isfinite(R4[i]); rp = np.full(R4.shape[1], np.nan); rp[ur] = pd.Series(R4[i][ur]).rank(pct=True).to_numpy()
        n[i] = int(((rp > 0.9) & ur & (WR[i] < 20)).sum())
    rows = []
    for k in range(3, len(RD) - 1):
        i, j = RD[k], RD[k + 1]
        if not (pd.Timestamp(LO) <= d[i] <= pd.Timestamp(HI)): continue
        t = i - 1
        f1 = P.iloc[t] >= 0.97 * P.iloc[t - 120:t + 1].max() and br20.iloc[t] < 0.7 * br20.iloc[t - 120:t].max()
        f2 = n[i] / max(np.mean([n[RD[k - q]] for q in (1, 2, 3)]), 1e-9) < 0.6
        f3 = vol.iloc[t] / vol.iloc[t - 20] > 1.5
        seg = xm.iloc[i + 1:j + 1]; e = (1 + seg).cumprod(); ret = e.iloc[-1] - 1; dd = (e / e.cummax().clip(lower=1) - 1).min()
        rows.append(dict(t=d[i], F1=f1, F2=f2, F3=f3, x=ret, dd=dd, tr=TR.iloc[j] / TR.iloc[i] - 1))
    D = pd.DataFrame(rows); base_dd = (D.dd <= -0.10).mean(); q75 = D.x.quantile(0.75); top = D.x >= q75
    L = [f'# {tag}：X 外部擇時因子（{LO[:7]}～{HI[:7]}，{len(D)} 個換股期）\n',
         f'全樣本：X 下期平均 {D.x.mean():+.2%}、下期回撤 ≤ −10% 比例 {base_dd:.1%}、加權報酬指數下期平均 {D.tr.mean():+.2%}\n',
         '| 因子 | 亮燈月 | 亮燈比例 | X 下期 亮／暗 | 差（t） | 回撤 ≤ −10% 亮燈月比例（倍數） | 指數下期 亮／暗 | 好月份中亮燈比例 | 提名 |', '|' + '---|' * 9]
    nom = []
    for f in ('F1', 'F2', 'F3'):
        a, b = D[D[f]], D[~D[f]]; fr = D[f].mean()
        if len(a) >= 2:
            from scipy import stats
            tt = stats.ttest_ind(a.x, b.x, equal_var=False).statistic
        else: tt = np.nan
        diff = a.x.mean() - b.x.mean() if len(a) else np.nan; hit = (a.dd <= -0.10).mean() if len(a) else np.nan
        topfr = D[top][f].mean()
        ok = 0.08 <= fr <= 0.40 and diff <= -0.03 and tt <= -2 and hit >= 2 * base_dd and topfr <= fr
        if ok: nom.append(f)
        L.append(f'| {f} | {len(a)} | {fr:.0%} | {a.x.mean():+.2%}／{b.x.mean():+.2%} | {diff:+.2%}（{tt:.1f}） | {hit:.0%}（{hit / base_dd if base_dd else np.nan:.1f} 倍） | {a.tr.mean():+.2%}／{b.tr.mean():+.2%} | {topfr:.0%} | {"✓" if ok else "—"} |')
    L.append('\n亮燈月份：' + '；'.join(f"{f}：" + ('、'.join(D[D[f]].t.dt.strftime('%Y-%m')) or '無') for f in ('F1', 'F2', 'F3')))
    head = ('提名：' + '、'.join(nom)) if nom else '三個因子都不提名'
    L.insert(1, f'**{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
