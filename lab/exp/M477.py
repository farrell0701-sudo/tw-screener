# M-477：回測後再創高（價差背離創高）在偶數代碼是否重現、是否獨立於階梯。判準見 registry_M.md M-477。
import sys, io, contextlib
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'workbench')]
import wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

STAIR = {(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)}


def main():
    wb.plt = None
    with contextlib.redirect_stdout(io.StringIO()): wb.init(); um = wb._mask(wb.universe(min_amt_q=0.2, parity='all'))
    d = wb._d(); C = d.C
    e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
    cnt = pd.DataFrame(C).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan)
    AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
    SI = np.digitize(np.nan_to_num(SP), [-10, 0, 5, 10, 20, 30, 50]); AI = np.digitize(np.nan_to_num(AP), [1.80, 2.50, 3.24, 4.26])
    hi60 = pd.DataFrame(C).rolling(60, min_periods=55).max().to_numpy()
    SPd = pd.DataFrame(SP); spmax = SPd.rolling(60, min_periods=55).max().to_numpy()
    ago = SPd.rolling(60, min_periods=55).apply(lambda x: 59 - np.nanargmax(x), raw=True).to_numpy()
    r20 = np.full_like(C, np.nan); r20[20:] = C[20:] / C[:-20] - 1
    f60 = wb._fwd(60); b60 = np.nanmean(np.where(um, f60, np.nan), 1)
    BEG = np.searchsorted(d.dates, pd.Timestamp('2005-01-01')); END = np.searchsorted(d.dates, pd.Timestamp('2024-08-31'), 'right')
    cand = (C >= hi60 - 1e-9) & (SP >= 5) & um & np.isfinite(f60) & np.isfinite(spmax)
    rows = []
    for j in range(d.N):
        last = -99
        for t in np.nonzero(cand[BEG:END, j])[0] + BEG:
            if t - last < 20: continue
            last = t; ratio = SP[t, j] / spmax[t, j]
            if ratio >= .95: g = 'C'
            elif ago[t, j] < 10: continue
            elif ratio >= .6: g = 'A'
            else: g = 'A2'
            rows.append((t, j, d.parity[j], g, (SI[t, j], AI[t, j]) in STAIR, r20[t, j], f60[t, j] - b60[t], f60[t, j] - .0077))
    D = pd.DataFrame(rows, columns=['t', 'j', 'par', 'g', 'stair', 'r20', 'x60', 'r60']); D['date'] = d.dates[D.t]; D['yr'] = D.date.dt.year
    D['期'] = np.where(D.yr < 2016, '2005–15', '2016–24'); D['ltail'] = (D.r60 <= -.2).astype(float)
    q = D.r20.quantile([1 / 3, 2 / 3]).to_list(); D['速度'] = pd.cut(D.r20, [-9] + q + [9], labels=['慢', '中', '快'])
    rng = np.random.default_rng(1)

    def diff(S, a='A', c='C'): return S[S.g == a].x60.mean() - S[S.g == c].x60.mean()

    def boot(S, a='A'):
        ys = np.unique(S.yr); by = {y: S[S.yr == y] for y in ys}
        bs = [diff(pd.concat([by[y] for y in rng.choice(ys, len(ys))]), a) for _ in range(1000)]
        return np.quantile(bs, .025), np.quantile(bs, .975)

    def tab(S):
        return S.groupby('g').apply(lambda x: pd.Series({'筆數': len(x), '60日超額': x.x60.mean(), '60日淨勝率': (x.r60 > 0).mean(), '左尾≤−20%': x.ltail.mean(),
                                                          '右尾≥+30%': (x.r60 >= .3).mean(), '2005–15': x[x.期 == '2005–15'].x60.mean(), '2016–24': x[x.期 == '2016–24'].x60.mean()})).reindex(['A', 'C', 'A2'])
    E_, O_ = D[D.par == 0], D[D.par == 1]
    res = {}
    for nm, S in (('偶數', E_), ('奇數', O_)):
        r = dict(全體=diff(S), 區間=boot(S), 後期=diff(S[S.期 == '2016–24']), 前期=diff(S[S.期 == '2005–15']),
                 左尾A=S[S.g == 'A'].ltail.mean(), 左尾C=S[S.g == 'C'].ltail.mean(), 速度={v: diff(S[S.速度 == v]) for v in ['慢', '中', '快']},
                 階梯外=diff(S[~S.stair]), 階梯外區間=boot(S[~S.stair]), 階梯內=diff(S[S.stair]), A2=diff(S, 'A2'), A2區間=boot(S, 'A2'))
        res[nm] = r
    e = res['偶數']
    c1 = e['全體'] >= .005 and e['區間'][0] > 0; c2 = e['後期'] > 0 and e['前期'] >= -.003; c3 = e['左尾A'] <= e['左尾C']; c4 = sum(v > 0 for v in e['速度'].values()) >= 2
    out_ok = e['階梯外'] >= .005 and e['階梯外區間'][0] > 0
    if not (c1 and c2): verdict = '不重現、結案'
    elif c1 and c2 and c3 and c4: verdict = '獨立的進場時機' if out_ok else '階梯效果的另一面'
    else: verdict = '部分重現（不往 L 系列）'
    L = ['# M-477 結果：回測後再創高（偶數確認）\n', f'**結論：{verdict}**\n', '| 判準 | 偶數 | 通過 |', '|---|---|---|',
         f"| 1 全體 A − C ≥ +0.5 點、區間下界 > 0 | {e['全體']:+.2%}（{e['區間'][0]:+.2%}～{e['區間'][1]:+.2%}） | {'✓' if c1 else '✗'} |",
         f"| 2 2016–24 > 0、2005–15 ≥ −0.3 點 | {e['後期']:+.2%}／{e['前期']:+.2%} | {'✓' if c2 else '✗'} |",
         f"| 3 A 左尾 ≤ C 左尾 | {e['左尾A']:.1%} vs {e['左尾C']:.1%} | {'✓' if c3 else '✗'} |",
         f"| 4 20 日漲幅三組 ≥2 組 A > C | " + '／'.join(f'{k} {v:+.2%}' for k, v in e['速度'].items()) + f" | {'✓' if c4 else '✗'} |",
         f"| 分類：階梯外 A − C ≥ +0.5 點、下界 > 0 | {e['階梯外']:+.2%}（{e['階梯外區間'][0]:+.2%}～{e['階梯外區間'][1]:+.2%}）；階梯內 {e['階梯內']:+.2%} | {'✓' if out_ok else '✗'} |", '']
    o = res['奇數']
    L.append(f"奇數對照：全體 {o['全體']:+.2%}（{o['區間'][0]:+.2%}～{o['區間'][1]:+.2%}）、2016–24 {o['後期']:+.2%}、2005–15 {o['前期']:+.2%}、左尾 {o['左尾A']:.1%} vs {o['左尾C']:.1%}、階梯外 {o['階梯外']:+.2%}、階梯內 {o['階梯內']:+.2%}\n")
    L.append(f"A2（強背離，只報告）− C：偶數 {e['A2']:+.2%}（{e['A2區間'][0]:+.2%}～{e['A2區間'][1]:+.2%}）；奇數 {o['A2']:+.2%}\n")
    for nm, S in (('偶數', E_), ('奇數', O_)):
        L.append(f'## {nm}：全體\n' + tab(S).to_markdown(floatfmt='.3f'))
        L.append(f'\n## {nm}：階梯外\n' + tab(S[~S.stair]).to_markdown(floatfmt='.3f'))
        L.append(f'\n## {nm}：階梯內\n' + tab(S[S.stair]).to_markdown(floatfmt='.3f'))
        L.append(f'\n## {nm}：依 20 日漲幅（切點 {q[0]:.1%}／{q[1]:.1%}）60 日超額\n' + S.pivot_table(index='速度', columns='g', values='x60', aggfunc='mean', observed=True)[['A', 'C', 'A2']].to_markdown(floatfmt='.3f') + '\n')
    out = LAB / 'results' / 'M477'; out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6)); COL = {'A': '#f47230', 'C': '#9c9c9c', 'A2': '#c0392b'}
    for k, (ttl, sel) in enumerate((('全體', lambda S: S), ('階梯外', lambda S: S[~S.stair]), ('階梯內', lambda S: S[S.stair]))):
        a = ax[k]; x = np.arange(2)
        for i, g in enumerate(['A', 'C', 'A2']):
            v = [sel(S)[sel(S).g == g].x60.mean() * 100 for S in (E_, O_)]
            a.bar(x + (i - 1) * .27, v, .25, color=COL[g], label={'A': 'A 回測後再創高（0.6～0.95）', 'C': 'C 無背離', 'A2': 'A2 強背離（只報告）'}[g])
            for xx, vv in zip(x + (i - 1) * .27, v): a.text(xx, vv + .05, f'{vv:+.1f}', ha='center', fontsize=8)
        a.set_xticks(x); a.set_xticklabels(['偶數（確認）', '奇數（對照）']); a.set_title(f'{ttl}：60 日超額（%）'); a.axhline(0, color='#666', lw=.7)
        if k == 0: a.legend(frameon=False, fontsize=8)
    fig.suptitle(f'M-477 回測後再創高：{verdict}', x=.01, ha='left', fontsize=11.5); fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(out / '圖_M477.png', dpi=140)
    return dict(summary='\n'.join(L), headline=f"{verdict}：偶數 A−C {e['全體']:+.2%}（{e['區間'][0]:+.2%}～{e['區間'][1]:+.2%}），2016–24 {e['後期']:+.2%}／2005–15 {e['前期']:+.2%}，階梯外 {e['階梯外']:+.2%}")


if __name__ == '__main__':
    print(main()['summary'])
