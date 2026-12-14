# L-300：T2 高波動名額上限（0／1／2 檔；門檻 ATR% 3.24%，另 4.26%）。判準見 registry_L.md L-300。
import sys, copy
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, evalu as E
from rank import RankSim, mix_series
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

SEEDS = (1000, 2000, 3000); NP = 100
SG = {'2005–15': ('2005-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'), '2021–26': ('2021-01-01', '2026-11-13')}


def variant(base, cap, thr=0.0324):
    s = copy.deepcopy(base); s['portfolio']['hv_cap'] = cap; s['portfolio']['hv_thr'] = thr; return s


def main():
    B = Base(); t2 = engine.load_spec('x1'); t1 = engine.load_spec('v41')
    V = {'T2': t2, 'H0': variant(t2, 0), 'H1': variant(t2, 1), 'H2': variant(t2, 2), 'H0_426': variant(t2, 0, 0.0426)}
    sims = {k: RankSim(v, B) for k, v in V.items()}; sims['T1'] = RankSim(t1, B)
    out = {k: {sb: [s.path(p, seed_base=sb) for p in range(NP)] for sb in SEEDS} for k, s in sims.items()}
    names = [k for k in V if k != 'T2']
    M = {k: {sb: [mix_series([out[k][sb][i][0], out['T1'][sb][i][0]], [0.6, 0.4]) for i in range(NP)] for sb in SEEDS} for k in V}
    med = lambda PP, lo, hi: np.nanmedian(np.array([E.met(p.loc[lo:hi]) for p in PP]), axis=0)
    allp = lambda D: [x for sb in SEEDS for x in D[sb]]
    T_ = {c: {s: med(allp(M[c]), lo, hi) for s, (lo, hi) in SG.items()} for c in M}
    L = ['# L-300：T2 高波動名額上限（3 種子 × 100 路徑中位數）\n', '## 合併版（T2 60%＋T1 40%）', '格式：年化／回撤／Calmar\n', '| 版本 | ' + ' | '.join(SG) + ' |', '|' + '---|' * (len(SG) + 1)]
    for c in M: L.append(f"| {'基準（定版）' if c == 'T2' else c} | " + ' | '.join(f'{T_[c][s][0]:+.1%}／{T_[c][s][1]:.1%}／{T_[c][s][2]:.2f}' for s in SG) + ' |')
    base = E.path_mean(allp(M['T2'])); res = {}
    for c in names:
        dC = {s: T_[c][s][2] - T_['T2'][s][2] for s in SG}; dd = T_[c]['2005–15'][1] - T_['T2']['2005–15'][1]
        pv = E.boot_p(E.path_mean(allp(M[c])), base, lo='2016-01-01', hi='2026-11-13')
        sd = [''.join('+' if med(M[c][sb], *SG[s])[2] - med(M['T2'][sb], *SG[s])[2] > 0 else '−' for s in SG) for sb in SEEDS]
        seed_ok = sum(1 for x in sd if x[1] == '+' and x[2] == '+') >= 2
        res[c] = dict(dC=dC, dd=dd, pv=pv, sd=sd, c1=dC['2016–20'] >= .15 and dC['2021–26'] >= .15, c2=pv >= .8, c3=dd >= -.05, c4=seed_ok)
    nb = {'H0': ['H1', 'H0_426'], 'H1': ['H0', 'H2'], 'H2': ['H1'], 'H0_426': ['H0']}
    for c in names:
        r = res[c]; r['c5'] = all(res[n]['dC']['2016–20'] >= 0 and res[n]['dC']['2021–26'] >= 0 for n in nb[c])
    veto = all(res[c]['dC']['2005–15'] < 0 for c in names)
    def verdict(c):
        r = res[c]
        if veto: return '否決（L-104：全部變體 2005–15 變差）'
        if r['c1'] and r['c2'] and r['c3'] and r['c4'] and r['c5']: return '候選採用（須獨立複核）'
        if r['c3'] and r['c4'] and r['c5'] and all(abs(v) < .15 for v in (r['dC']['2016–20'], r['dC']['2021–26'])): return '無差別（不採用）'
        return '不採用'
    L += ['\n## 判定（相對基準）', '| 變體 | ΔCalmar 2005–15 | 2016–20 | 2021–26 | Δ回撤 2005–15 | P（2016–26） | 種子方向（三段×3） | 高原 | 判定 |', '|---|---|---|---|---|---|---|---|---|']
    for c in names:
        r = res[c]
        L.append(f"| {c} | {r['dC']['2005–15']:+.2f} | {r['dC']['2016–20']:+.2f} | {r['dC']['2021–26']:+.2f} | {r['dd'] * 100:+.1f}pt | {r['pv']:.2f} | {' '.join(r['sd'])} | {'✓' if r['c5'] else '✗'} | {verdict(c)} |")
    L += ['\n## T2 單獨', '| 版本 | ' + ' | '.join(SG) + ' | 交易數／路徑 | 平均持有日 | 每筆平均 | 勝率 | 平均曝險 |', '|' + '---|' * (len(SG) + 6)]
    for k in list(V) + ['T1']:
        P = [r[0] for sb in SEEDS for r in out[k][sb]]; tr = pd.DataFrame([t for sb in SEEDS for r in out[k][sb] for t in r[1]], columns=['c', 'd0', 'd1', 'w', 'ret', 'hold', 'why', 'st', 'lk'])
        ex = np.nanmean([r[2].mean() for sb in SEEDS for r in out[k][sb]])
        Ts = {s: med(P, lo, hi) for s, (lo, hi) in SG.items()}
        L.append(f'| {k} | ' + ' | '.join(f'{Ts[s][0]:+.1%}／{Ts[s][1]:.1%}／{Ts[s][2]:.2f}' for s in SG) + f' | {len(tr) / (len(SEEDS) * NP):.0f} | {tr.hold.mean():.1f} | {tr.ret.mean():+.2%} | {(tr.ret > 0).mean():.0%} | {ex:.0%} |')
    var = 0.26 ** 2 / 252
    L.append('\nDSR（全域 N＝842）：' + '、'.join(f"{c} {E.dsr(E.path_mean(allp(M[c])).loc['2005':], 842, var):.3f}" for c in names))
    best = max(names, key=lambda c: res[c]['dC']['2016–20'] + res[c]['dC']['2021–26'])
    L.insert(1, '**結論：' + '；'.join(f'{c} {verdict(c)}' for c in names) + '**\n')
    out_dir = LAB / 'results' / 'L300'; out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4)); x = np.arange(len(names))
    for k, s in enumerate(SG):
        a = ax[k]; v = [res[c]['dC'][s] for c in names]; a.bar(x, v, color='#257de0')
        a.axhline(0, color='#666', lw=.7); a.axhline(.15, color='#c0392b', lw=.8, ls='--'); a.axhline(-.15, color='#c0392b', lw=.8, ls='--')
        for xx, vv in zip(x, v): a.text(xx, vv, f'{vv:+.2f}', ha='center', va='bottom' if vv >= 0 else 'top', fontsize=8)
        a.set_xticks(x); a.set_xticklabels(names); a.set_title(f'{s}：合併版 ΔCalmar（虛線＝±0.15）')
    fig.suptitle('L-300 T2 高波動名額上限（H0＝不買、H1／H2＝最多 1／2 檔）', x=.01, ha='left', fontsize=11.5); fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig(out_dir / '圖_L300.png', dpi=140)
    return dict(summary='\n'.join(L) + '\n', headline='；'.join(f'{c} {verdict(c)}' for c in names), n_variants=4)


if __name__ == '__main__':
    print(main()['summary'])
