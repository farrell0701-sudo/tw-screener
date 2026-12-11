# M-474：報酬來源地圖（趨勢／轉折／波段）。只用奇數代碼。判準見 registry_M.md M-474。
import sys, io, contextlib
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import wb
from M403 import nw

END = '2024-11-24'; COST = 0.0077; HS = (1, 5, 20, 60, 120)
PER = (('2005–15', '2005-01-01', '2015-12-31'), ('2016–24', '2016-01-01', END))
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#6b6b6b'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'Noto Sans CJK JP', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlesize': 10, 'font.size': 9})


def main():
    with contextlib.redirect_stdout(io.StringIO()): wb.init()
    d = wb._d(); T, N = d.T, d.N
    um = wb._mask(wb.universe(min_amt_q=0.2, parity=1))
    rk = lambda a: pd.DataFrame(np.where(um, a, np.nan)).rank(axis=1, pct=True).to_numpy()
    vol = rk(np.asarray(wb.f('atrp').a, np.float64)); sz = rk(np.asarray(wb.f('amt').a, np.float64))
    r60 = np.asarray(wb.f('trend_r2', n=60).a, np.float64); ma = np.asarray(wb.f('mkt_above_ma', n=200).a, bool)
    G = {'全部': np.ones((T, N), bool), '大盤 200 日線上': np.broadcast_to(ma[:, None], (T, N)), '大盤 200 日線下': np.broadcast_to(~ma[:, None], (T, N)),
         '低波動': vol <= 1 / 3, '中波動': (vol > 1 / 3) & (vol <= 2 / 3), '高波動': vol > 2 / 3,
         '小型（成交額低）': sz <= 1 / 3, '中型': (sz > 1 / 3) & (sz <= 2 / 3), '大型（成交額高）': sz > 2 / 3,
         '個股上升': r60 >= 0.5, '個股盤整': np.abs(r60) < 0.5, '個股下降': r60 <= -0.5}
    t0 = int(d.dates.searchsorted(pd.Timestamp('2005-01-01'))); tE = int(d.dates.searchsorted(pd.Timestamp(END), side='right')) - 1
    rows = []
    for h in HS:
        past = np.asarray(wb.f('ret', n=h).a, np.float64); fut = wb._fwd(h)
        ts = range(t0, tE - h - 1, h) if h < 20 else [t for t in wb._sample_idx('2005-01-01', END, 'M') if t < tE - h - 1]   # 修正版：20 日以上每月取樣（重疊）
        for t in ts:
            f = fut[t]; base = um[t] & np.isfinite(past[t]) & np.isfinite(f)
            if base.sum() < 100: continue
            ex = f - np.nanmean(f[base])
            for gn, gm in G.items():
                m = base & gm[t]
                if m.sum() < 30: continue
                p = pd.Series(past[t, m]); e = ex[m]; q = p.rank(pct=True).to_numpy()
                ic = p.corr(pd.Series(e), method='spearman')
                rows.append((h, gn, d.dates[t], ic, np.mean(e[q <= 0.1]) - COST, np.mean(e[q >= 0.9]) - COST, np.mean(e[q <= 0.1] <= -0.15)))
    R = pd.DataFrame(rows, columns=['h', 'g', 't', 'ic', 'L', 'W', 'Llt'])
    def agg(S, col):
        s = S.groupby(S.t.dt.to_period('M'))[col].mean()
        if len(s) < 12: return np.nan, np.nan
        h = int(S.h.iloc[0]); return nw(s, lag=max(3, int(np.ceil(h / 21)) + 1))   # 修正版：重疊持有期加長 NW 落後期
    out = {}
    for (h, gn), S in R.groupby(['h', 'g']):
        for pn, a, b in PER:
            X = S[(S.t >= a) & (S.t <= b)]
            out[(h, gn, pn)] = dict(ic=X.ic.mean(), L=agg(X, 'L'), W=agg(X, 'W'), Llt=X.Llt.mean())
    L = ['# M-474：報酬來源地圖（奇數代碼 2005～2024-11-24）\n', '延續度 IC：過去 h 日報酬 vs 之後 h 日超額的截面等級相關（正＝趨勢、負＝轉折）。輸家／贏家：過去 h 日最差／最佳 10%，之後 h 日超額扣來回 0.77%。\n']
    gnames = list(G)
    for pn, _, _ in PER:
        L += [f'\n## {pn}：延續度 IC', '| 狀態 | ' + ' | '.join(f'{h} 日' for h in HS) + ' |', '|---|' + '---|' * len(HS)]
        for gn in gnames: L.append(f'| {gn} | ' + ' | '.join(f'{out[(h, gn, pn)]["ic"]:+.3f}' for h in HS) + ' |')
        L += [f'\n## {pn}：輸家做多（轉折）／贏家做多（趨勢）每筆淨超額（月 NW t）', '| 狀態 | ' + ' | '.join(f'{h} 日 輸家｜贏家' for h in HS) + ' |', '|---|' + '---|' * len(HS)]
        for gn in gnames:
            L.append(f'| {gn} | ' + ' | '.join(f'{out[(h, gn, pn)]["L"][0]:+.2%}（{out[(h, gn, pn)]["L"][1]:.1f}）｜{out[(h, gn, pn)]["W"][0]:+.2%}（{out[(h, gn, pn)]["W"][1]:.1f}）' for h in HS) + ' |')
    ok = []
    for h in HS:
        for gn in gnames:
            for side in ('L', 'W'):
                if all(out[(h, gn, pn)][side][0] >= 0.005 and out[(h, gn, pn)][side][1] >= 2 for pn, _, _ in PER):
                    ok.append(f'{gn}・{h} 日・{"輸家（轉折）" if side == "L" else "贏家（趨勢）"}：' + '／'.join(f'{out[(h, gn, pn)][side][0]:+.2%}' for pn, _, _ in PER))
    L += ['\n## 扣成本後可交易的格（≥ +0.5%／筆、t ≥ 2、兩段皆成立）'] + ([f'- {x}' for x in ok] if ok else ['- 無'])
    # 波段：盤整中布林位置十分組
    bb = np.asarray(wb.f('bb_pos').a, np.float64); rng = np.abs(r60) < 0.3; SW = {}
    for h in (10, 20):
        fut = wb._fwd(h); rr = []
        for t in range(t0, tE - h - 1, h):
            f = fut[t]; base = um[t] & np.isfinite(bb[t]) & np.isfinite(f)
            if base.sum() < 100: continue
            ex = f - np.nanmean(f[base]); m = base & rng[t]
            if m.sum() < 50: continue
            q = np.minimum((pd.Series(bb[t, m]).rank(pct=True).to_numpy() * 10).astype(int), 9)
            for k in range(10): rr.append((d.dates[t], k, np.mean(ex[m][q == k]) - COST))
        S = pd.DataFrame(rr, columns=['t', 'k', 'e'])
        for pn, a, b in PER:
            X = S[(S.t >= a) & (S.t <= b)]; SW[(h, pn)] = X.groupby('k').e.mean()
            lo = X[X.k == 0]; m0, t0_ = nw(lo.groupby(lo.t.dt.to_period('M')).e.mean())
            SW[(h, pn, 'lo')] = (m0, t0_)
    L += ['\n## 波段：盤整股（|直線度 R²(60)| < 0.3）布林位置十分組，之後扣成本淨超額', '| 期間 | 持有 | 最低組（下緣）| t | 最高組（上緣）| 十組（低→高）|', '|---|---|---|---|---|---|']
    for h in (10, 20):
        for pn, _, _ in PER:
            s = SW[(h, pn)]; L.append(f'| {pn} | {h} 日 | {s.iloc[0]:+.2%} | {SW[(h, pn, "lo")][1]:.1f} | {s.iloc[-1]:+.2%} | ' + ' '.join(f'{v * 100:+.1f}' for v in s) + ' |')
    # ── 圖 ──
    res = LAB / 'results' / 'M474'; res.mkdir(parents=True, exist_ok=True)
    cmap = LinearSegmentedColormap.from_list('div', [ORANGE, '#f3f3f3', BLUE])
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True, gridspec_kw=dict(wspace=0.05))
    for k_, (a, (pn, _, _)) in enumerate(zip(ax, PER)):
        M = np.array([[out[(h, gn, pn)]['ic'] for h in HS] for gn in gnames]); im = a.imshow(M, cmap=cmap, vmin=-0.08, vmax=0.08, aspect='auto')
        a.set_xticks(range(len(HS)), [f'{h} 日' for h in HS]); a.set_yticks(range(len(gnames)), gnames); a.tick_params(left=False, labelleft=(k_ == 0)); a.set_title(f'{pn}：延續度 IC（藍＝趨勢、橘＝轉折）')
        for i in range(M.shape[0]):
            for j in range(M.shape[1]): a.text(j, i, f'{M[i, j]:+.3f}', ha='center', va='center', fontsize=7.5, color=INK)
        a.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, shrink=.7, pad=0.02, label='IC'); fig.savefig(res / '圖1_延續度熱圖.png', dpi=110, bbox_inches='tight'); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for a, (pn, _, _) in zip(ax, PER):
        x = np.arange(len(HS)); Lv = [out[(h, '全部', pn)]['L'][0] * 100 for h in HS]; Wv = [out[(h, '全部', pn)]['W'][0] * 100 for h in HS]
        a.bar(x - .18, Lv, .34, color=ORANGE, label='輸家做多（轉折）'); a.bar(x + .18, Wv, .34, color=BLUE, label='贏家做多（趨勢）')
        a.axhline(0, color=INK2, lw=.8); a.set_xticks(x, [f'{h} 日' for h in HS]); a.set_title(f'{pn}：每筆扣成本淨超額（%，全部股票）'); a.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(res / '圖2_輸家贏家淨超額.png', dpi=110); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
    for a, h in zip(ax, (10, 20)):
        for (pn, _, _), c in zip(PER, (GRAY, BLUE)): a.plot(range(1, 11), SW[(h, pn)].values * 100, marker='o', ms=5, lw=2, color=c, label=pn)
        a.axhline(0, color=INK2, lw=.8); a.set_xticks(range(1, 11)); a.set_xlabel('布林位置十分組（1＝下緣、10＝上緣）')
        a.set_title(f'波段：盤整股持有 {h} 日扣成本淨超額（%）'); a.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(res / '圖3_波段.png', dpi=110); plt.close(fig)
    L.append('\n圖：`圖1_延續度熱圖.png`、`圖2_輸家贏家淨超額.png`、`圖3_波段.png`。')
    head = f'可交易格 {len(ok)} 個' + (f'：{ok[0]}…' if ok else '')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
