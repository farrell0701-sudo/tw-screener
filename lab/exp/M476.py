# M-476：價差％ × ATR％ 二維格（含階梯）在偶數代碼是否重現。判準見 registry_M.md M-476。
import sys, io, contextlib
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'workbench')]
import wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

SB = [-10, 0, 5, 10, 20, 30, 50]; VB = [1.80, 2.50, 3.24, 4.26]
SL = ['< −10%', '−10～0', '0～5', '5～10', '10～20', '20～30', '30～50', '50%+']; VL = ['V1', 'V2', 'V3', 'V4', 'V5']
STAIR = {(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)}; DOTS = {(3, 0), (6, 3)}


def main():
    wb.plt = None
    with contextlib.redirect_stdout(io.StringIO()): wb.init(); um = wb._mask(wb.universe(min_amt_q=0.2, parity='all'))
    d = wb._d(); T, N = d.T, d.N; C = d.C
    e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
    cnt = pd.DataFrame(C).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan)
    AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100; TL = np.asarray(wb.f('tld').a, np.float64)
    F = {h: wb._fwd(h) for h in (10, 20, 60)}; Bm = {h: np.nanmean(np.where(um, F[h], np.nan), axis=1) for h in F}
    idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); rows = []
    for t in idx:
        js = np.nonzero(um[t] & np.isfinite(SP[t]) & np.isfinite(AP[t]) & np.isfinite(F[60][t]))[0]
        for j in js:
            rows.append((t, j, d.parity[j], np.digitize(SP[t, j], SB), np.digitize(AP[t, j], VB), TL[t, j],
                         *[F[h][t, j] - Bm[h][t] for h in (10, 20, 60)], F[60][t, j] - 0.0077))
    D = pd.DataFrame(rows, columns=['t', 'j', 'par', 'p', 'w', 'tld', 'x10', 'x20', 'x60', 'r60']); D['date'] = d.dates[D.t]
    D['組'] = ['階梯' if (p, w) in STAIR else ('降權點' if (p, w) in DOTS else '其他') for p, w in zip(D.p, D.w)]
    D['ltail'] = (D.r60 <= -0.2).astype(float); D['win'] = (D.r60 > 0).astype(float)
    ev, od = D[D.par == 0], D[D.par == 1]
    def heat(S, col): return S.pivot_table(index='p', columns='w', values=col, aggfunc='mean').reindex(index=range(8), columns=range(5))
    nE = ev.pivot_table(index='p', columns='w', values='x60', aggfunc='size').reindex(index=range(8), columns=range(5)); nO = od.pivot_table(index='p', columns='w', values='x60', aggfunc='size').reindex(index=range(8), columns=range(5))
    hE, hO = heat(ev, 'x60'), heat(od, 'x60'); m = (nE >= 150) & (nO >= 150)
    c1 = pd.Series(hE.to_numpy()[m.to_numpy()]).corr(pd.Series(hO.to_numpy()[m.to_numpy()]), method='spearman')
    def grp(S):
        return S.groupby('組').apply(lambda g: pd.Series({'筆數': len(g), '10日超額': g.x10.mean(), '20日超額': g.x20.mean(), '60日超額': g.x60.mean(),
            '效率10 bp': g.x10.mean() / 10 * 1e4, '效率20 bp': g.x20.mean() / 20 * 1e4, '效率60 bp': g.x60.mean() / 60 * 1e4, '60日淨勝率': g.win.mean(), '60日跌>20%': g.ltail.mean(),
            '2005–15 60日': g[g.date <= '2015-12-31'].x60.mean(), '2016–24 60日': g[g.date >= '2016-01-01'].x60.mean()})).reindex(['階梯', '降權點', '其他'])
    GE, GO = grp(ev), grp(od)
    c2 = GE.loc['階梯', '60日超額'] >= 0.015 and GE.loc['階梯', '60日超額'] - GE.loc['其他', '60日超額'] >= 0.015
    c3 = GE.loc['階梯', '60日跌>20%'] <= 0.5 * GE.loc['其他', '60日跌>20%']
    c4 = all(GE.loc['階梯', k] > 0 and GE.loc['階梯', k] > GE.loc['其他', k] for k in ('2005–15 60日', '2016–24 60日'))
    ltw = ev.groupby('w').ltail.mean().reindex(range(5)).to_numpy(); dif = np.diff(ltw); c5 = (dif < 0).sum() == 0 or ((dif < 0).sum() == 1 and dif.min() >= -0.005)
    ok = bool(c1 >= 0.5 and c2 and c3 and c4 and c5)
    tl8 = pd.DataFrame({nm: {'筆數': (S.tld >= 8).sum(), '60日超額': S[S.tld >= 8].x60.mean(), '60日淨勝率': S[S.tld >= 8].win.mean(), '60日跌>20%': S[S.tld >= 8].ltail.mean()} for nm, S in (('偶數', ev), ('奇數', od))}).T
    L = [f'# M-476：價差％ × ATR％ 二維格在偶數代碼是否重現（每月第一個交易日 2005-01～2024-08；超額減全股池同窗平均）\n',
         f'**結論：{"重現（五項判準皆過）" if ok else "未完全重現"}**\n',
         '| 判準 | 值 | 門檻 | 結果 |', '|---|---|---|---|',
         f'| C1 形狀 Spearman（{int(m.to_numpy().sum())} 格） | {c1:.2f} | ≥ 0.5 | {"過" if c1 >= 0.5 else "不過"} |',
         f'| C2 階梯 60 日超額／階梯 − 其他 | {GE.loc["階梯", "60日超額"]:+.2%}／{GE.loc["階梯", "60日超額"] - GE.loc["其他", "60日超額"]:+.2%} | ≥ +1.5%／≥ +1.5 點 | {"過" if c2 else "不過"} |',
         f'| C3 左尾 階梯 vs 其他 | {GE.loc["階梯", "60日跌>20%"]:.1%} vs {GE.loc["其他", "60日跌>20%"]:.1%} | ≤ 一半 | {"過" if c3 else "不過"} |',
         f'| C4 兩段 階梯 vs 其他 | 2005–15 {GE.loc["階梯", "2005–15 60日"]:+.2%} vs {GE.loc["其他", "2005–15 60日"]:+.2%}；2016–24 {GE.loc["階梯", "2016–24 60日"]:+.2%} vs {GE.loc["其他", "2016–24 60日"]:+.2%} | 皆 > 0 且 > 其他 | {"過" if c4 else "不過"} |',
         f'| C5 V1～V5 左尾 | {"／".join(f"{v:.1%}" for v in ltw)} | 單調上升 | {"過" if c5 else "不過"} |',
         '\n## 偶數\n' + GE.to_markdown(floatfmt='.4f'), '\n## 奇數（同口徑重算）\n' + GO.to_markdown(floatfmt='.4f'), '\n## T_ld ≥ 8 對照\n' + tl8.to_markdown(floatfmt='.4f'),
         '\n## 偶數 60 日超額熱圖（列＝價差段，欄＝V1～V5）\n' + hE.rename(index=dict(enumerate(SL)), columns=dict(enumerate(VL))).to_markdown(floatfmt='.4f'),
         '\n## 奇數 60 日超額熱圖\n' + hO.rename(index=dict(enumerate(SL)), columns=dict(enumerate(VL))).to_markdown(floatfmt='.4f'),
         '\n## 偶數筆數\n' + nE.rename(index=dict(enumerate(SL)), columns=dict(enumerate(VL))).to_markdown()]
    out = LAB / 'results/M476'; out.mkdir(parents=True, exist_ok=True)
    INK, INK2 = '#222222', '#666666'
    plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 8.5, 'axes.titlesize': 10})
    cm = LinearSegmentedColormap.from_list('div', ['#f47230', '#f3f3f3', '#257de0']); cm.set_bad('#ffffff')
    fig, ax = plt.subplots(2, 3, figsize=(15, 9.5))
    for r_, (nm, S, nn) in enumerate((('偶數（確認）', ev, nE), ('奇數（探索）', od, nO))):
        for c_, (col, ttl, nrm, fm) in enumerate((('x60', '60 日超額（%）', TwoSlopeNorm(0, -6, 6), '{:+.1f}'), ('ltail', '60 日跌 > 20%（%）', None, '{:.0f}'), ('win', '60 日淨勝率 − 50（點）', TwoSlopeNorm(0, -12, 12), '{:.0f}'))):
            M = heat(S, col).to_numpy() * 100; Mc = M - (50 if col == 'win' else 0); small = nn.to_numpy() < 150
            cmap = (cm if nrm is not None else plt.get_cmap('Oranges')).copy(); cmap.set_bad('#ffffff')
            a = ax[r_, c_]; a.imshow(np.ma.masked_where(small | ~np.isfinite(Mc), Mc), cmap=cmap, norm=nrm, origin='upper', aspect='auto')
            for i in range(8):
                for k in range(5):
                    if np.isfinite(M[i, k]): a.text(k, i, fm.format(M[i, k]) + ('*' if small[i, k] else ''), ha='center', va='center', fontsize=7.5, color=INK2 if small[i, k] else INK)
            for (p, w) in STAIR: a.add_patch(plt.Rectangle((w - .5, p - .5), 1, 1, fill=False, ec='#e0393e', lw=1.8))
            a.set_xticks(range(5), VL); a.set_yticks(range(8), SL, fontsize=7.5); a.set_title(f'{nm}｜{ttl}')
    fig.suptitle(f'M-476：價差％ × ATR％ 二維格｜上＝偶數（確認）、下＝奇數（探索）｜紅框＝階梯｜形狀相關 {c1:.2f}｜每月 2005-01～2024-08', fontsize=11, x=0.01, ha='left', color=INK)
    fig.text(0.01, 0.005, '* ＝筆數 < 150（不上色）。超額＝減同日全股池同窗平均；勝率與左尾扣 0.77%。', fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95)); fig.savefig(out / '圖_偶奇對照.png', dpi=130)
    D.to_pickle(LAB / 'cache/M476.pkl')
    return dict(summary='\n'.join(L) + '\n', headline=f'二維格偶數{"重現" if ok else "未完全重現"}（形狀 {c1:.2f}、階梯 {GE.loc["階梯", "60日超額"]:+.2%}）', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
