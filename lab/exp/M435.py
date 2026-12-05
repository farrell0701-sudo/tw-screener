# M-435：X 主候選回撤谷底之後的行為（A 事後逐段；B 當下回撤深度分組）。判準見 registry_M.md M-435。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E
from M426 import episodes

START, END = pd.Timestamp('2005-01-01'), pd.Timestamp('2024-12-31'); NP = 100


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); dd = d[(d >= START) & (d <= END)]
    sim = full.FullSim(engine.load_spec('x_dh5'), B)
    X = E.path_mean(sim.run(NP, seed_base=1000, end=str(END.date()))['paths']).reindex(dd).fillna(0.0)
    tr = B.P['index']['TAIEX_TR'].reindex(d).ffill(); trr = tr.pct_change().reindex(dd).fillna(0.0)
    ex = (1 + X).cumprod(); em = (1 + trr).cumprod()
    rd = [d[i] for i in sim.rd if START <= d[i] <= END]
    expo = pd.Series([min(len(sim.lists(d.get_loc(t))), 10) / 10 for t in rd], index=pd.DatetimeIndex(rd))
    ep, _ = episodes(X)
    fwd = lambda e, t, k: e.iloc[min(e.index.get_loc(t) + k, len(e) - 1)] / e.loc[t] - 1
    L = [f'# M-435：X 主候選回撤谷底之後（{dd[0].date()}～{dd[-1].date()}；種子 1000 × {NP} 路徑平均；{len(ep)} 段 ≥10% 回檔）\n',
         '## A. 每段（谷底只有事後才知道）',
         '| 前高 | 谷底 | 深度 | 前高→谷底 | 谷底→收復 | 谷底後 20／60／120 日 X | 同期大盤 | 持股比例：谷底前／後 1／2／3 次換股 | 大盤谷底比 X 早（日） | 收復前二次下探 ≥5% |', '|' + '---|' * 10]
    rows = []
    for s, t, rcv, m in ep:
        i_s, i_t = dd.get_loc(s), dd.get_loc(t); i_r = dd.get_loc(rcv) if rcv is not None else None
        fx = [fwd(ex, t, k) for k in (20, 60, 120)]; fm = [fwd(em, t, k) for k in (20, 60, 120)]
        before = expo[expo.index <= t]; after = expo[expo.index > t]
        eb = before.iloc[-1] if len(before) else np.nan; ea = list(after.iloc[:3]) + [np.nan] * (3 - min(3, len(after)))
        w = em.iloc[i_s:min(i_t + 61, len(em))]; mt = w.idxmin(); lead = dd.get_loc(t) - dd.get_loc(mt)
        if i_r is not None:
            seg = ex.iloc[i_t:i_r + 1]; dip = (seg / seg.cummax() - 1).min()
        else: dip = np.nan
        rows.append(dict(depth=m, down=i_t - i_s, up=(i_r - i_t) if i_r is not None else np.nan, fx=fx, fm=fm, eb=eb, ea=ea, lead=lead, dip=dip))
        L.append(f'| {s:%Y-%m-%d} | {t:%Y-%m-%d} | {m:.1%} | {i_t - i_s} | {(i_r - i_t) if i_r is not None else "未收復"} | '
                 + '／'.join(f'{x:+.1%}' for x in fx) + ' | ' + '／'.join(f'{x:+.1%}' for x in fm) + f' | {eb:.0%}／' + '／'.join(f'{x:.0%}' if np.isfinite(x) else '—' for x in ea)
                 + f' | {lead:+d} | {dip:.1%} |')
    R = pd.DataFrame(rows)
    fxm = np.array(R['fx'].tolist()); fmm = np.array(R['fm'].tolist()); eam = np.array(R['ea'].tolist(), float)
    L.append(f"| **中位數** | | {R['depth'].median():.1%} | {R['down'].median():.0f} | {R['up'].median():.0f} | " + '／'.join(f'{x:+.1%}' for x in np.median(fxm, 0)) + ' | '
             + '／'.join(f'{x:+.1%}' for x in np.median(fmm, 0)) + f" | {R['eb'].median():.0%}／" + '／'.join(f'{x:.0%}' for x in np.nanmedian(eam, 0))
             + f" | {R['lead'].median():+.0f} | {R['dip'].median():.1%} |")
    L.append(f"\n谷底後 60 日 X 勝過大盤的段數：{int((fxm[:, 1] > fmm[:, 1]).sum())}/{len(R)}；收復前二次下探 ≥5% 的段數：{int((R['dip'] <= -0.05).sum())}/{len(R)}；大盤谷底早於 X 谷底的段數：{int((R['lead'] > 0).sum())}/{len(R)}")
    dd_now = ex / ex.cummax() - 1
    bins = [(0, -0.05, '0～−5%'), (-0.05, -0.10, '−5～−10%'), (-0.10, -0.15, '−10～−15%'), (-0.15, -0.20, '−15～−20%'), (-0.20, -9, '≤ −20%')]
    L += ['\n## B. 當下回撤深度分組（每日；樣本重疊）', '| X 距前高 | 天數 | 段數 | 之後 60 日 X 平均／中位數／虧損比例 | 之後 120 日 X 平均／中位數／虧損比例 | 之後 120 日大盤平均 |', '|---|---|---|---|---|---|']
    f60 = ex.shift(-60) / ex - 1; f120 = ex.shift(-120) / ex - 1; m120 = em.shift(-120) / em - 1
    for hi, lo, nm in bins:
        k = (dd_now <= hi) & (dd_now > lo) if hi < 0 else (dd_now <= 0) & (dd_now > lo)
        k = k & f120.notna(); nseg = int(((k != k.shift()) & k).sum())
        a, b = f60[k], f120[k]
        L.append(f'| {nm} | {int(k.sum())} | {nseg} | {a.mean():+.1%}／{a.median():+.1%}／{(a < 0).mean():.0%} | {b.mean():+.1%}／{b.median():+.1%}／{(b < 0).mean():.0%} | {m120[k].mean():+.1%} |')
    return dict(summary='\n'.join(L) + '\n', headline='X 回撤谷底後的行為', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
