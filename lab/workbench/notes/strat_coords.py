# 觀察（奇數）：T1、T2、X1 進場訊號當天的二維座標（價差％ × ATR％）與依落點的報酬
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab'); sys.path.insert(0, '..')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import numpy as np, pandas as pd, wb, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from data import Base
import engine, full
from rank import RankSim
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C = d.C; um = wb._mask(wb.universe(min_amt_q=0.2))
B = Base(); assert list(B.keys) == list(d.keys) and len(B.dates) == len(d.dates)
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy()
SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
SBd = [-10, 0, 5, 10, 20, 30, 50]; ABd = [1.80, 2.50, 3.24, 4.26]
SL = ['<−10', '−10~0', '0~5', '5~10', '10~20', '20~30', '30~50', '50+']; AL = ['V1', 'V2', 'V3', 'V4', 'V5']
STAIR = {(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)}
f60 = wb._fwd(60); b60 = np.nanmean(np.where(um, f60, np.nan), 1)
END = pd.Timestamp('2024-08-31'); col = {k: i for i, k in enumerate(d.keys)}; odd = d.parity == 1
recs = []
for nm, spec in (('T2', 'x1'), ('T1', 'v41')):
    s = RankSim(engine.load_spec(spec), B); seen = set()
    for p in range(20):
        _, tr, _ = s.path(p, seed_base=1000)
        for code, d0, d1, w, ret, hold, why, st, lk in tr:
            if (code, d0) in seen or d0 > END: continue
            seen.add((code, d0)); j = col[code]
            if not odd[j]: continue
            t = int(d.dates.get_loc(d0)) - 1
            recs.append(dict(策略=nm, t=t, j=j, 報酬=ret, 持有=hold))
fs = full.FullSim(engine.load_spec('x'), B); fd = full.FullSim(engine.load_spec('x_dh5'), B)
rd = [t for t in fs.rd if d.dates[t] <= END]; O = d.Ofill
for a, t in enumerate(rd[:-1]):
    t2 = rd[a + 1]; dh = set(fd.lists(t).tolist())
    for j in fs.lists(t):
        if not odd[j] or d.LUL[t + 1, j]: continue
        r = O[t2 + 1, j] / O[t + 1, j] - 1 - .0077 if O[t + 1, j] > 0 and np.isfinite(O[t2 + 1, j]) else np.nan
        recs.append(dict(策略='X1（原版）', t=t, j=j, 報酬=r, 持有=t2 - t))
        if j in dh: recs.append(dict(策略='X1 主候選（距高 ≤5%）', t=t, j=j, 報酬=r, 持有=t2 - t))
R = pd.DataFrame(recs); t_, j_ = R.t.to_numpy(), R.j.to_numpy()
R['sp'] = SP[t_, j_]; R['atr'] = AP[t_, j_]; R['x60'] = f60[t_, j_] - b60[t_]; R['r60'] = f60[t_, j_] - .0077
R = R[np.isfinite(R.sp) & np.isfinite(R.atr)].copy()
R['si'] = np.digitize(R.sp, SBd); R['ai'] = np.digitize(R.atr, ABd); R['S'] = [SL[i] for i in R.si]; R['V'] = [AL[i] for i in R.ai]
R['位置'] = np.where([(a, b) in STAIR for a, b in zip(R.si, R.ai)], '階梯', np.where([(a, b) in {(3, 0), (6, 3)} for a, b in zip(R.si, R.ai)], '降權點', '其他'))
R['date'] = d.dates[R.t]; R['期'] = np.where(R.date < '2016-01-01', '2005–15', '2016–24')
G = ['T1', 'T2', 'X1（原版）', 'X1 主候選（距高 ≤5%）']
def agg(g): return pd.Series({'筆數': len(g), '占比': np.nan, '策略報酬（平均）': g.報酬.mean(), '策略報酬勝率': (g.報酬 > 0).mean(), '60日超額': g.x60.mean(),
                              '60日左尾≤−20%': (g.r60 <= -.2).mean(), '60日右尾≥+30%': (g.r60 >= .3).mean(), '2005–15 60日': g[g.期 == '2005–15'].x60.mean(), '2016–24 60日': g[g.期 == '2016–24'].x60.mean()})
out = ['# T1、T2、X1 進場訊號的二維座標（奇數代碼、決策日 2005-01～2024-08；T1／T2＝20 條路徑實際進場去重；X1＝每月名單）\n',
       '策略報酬：T1／T2＝實際出場（含成本）；X1＝持有到下次換股（隔日開盤進出、扣 0.77%）。60 日超額＝隔日開盤進、60 日後開盤出減同日股池平均，四策略同口徑。\n']
for g in G:
    Rg = R[R.策略 == g]; tb = Rg.groupby('位置').apply(agg); tb['占比'] = tb.筆數 / len(Rg)
    out.append(f'\n## {g}（{len(Rg)} 筆；持有中位 {Rg.持有.median():.0f} 日）\n' + tb.reindex(['階梯', '降權點', '其他']).to_markdown(floatfmt='.3f'))
    for v, nm in (('筆數', '落點分布（占比）'), ('報酬', '策略報酬平均'), ('x60', '60 日超額')):
        pv = Rg.pivot_table(index='S', columns='V', values=v if v != '筆數' else 'x60', aggfunc=(lambda s: len(s)) if v == '筆數' else 'mean')
        if v == '筆數': pv = pv / len(Rg)
        else: pv = pv.where(Rg.pivot_table(index='S', columns='V', values='x60', aggfunc='size') >= 30)
        out.append(f'\n### {g}：{nm}' + ('（筆數 < 30 不顯示）' if v != '筆數' else '') + '\n' + pv.reindex(index=[s for s in SL if s in pv.index], columns=[a for a in AL if a in pv.columns]).to_markdown(floatfmt='.3f'))
txt = '\n'.join(out); print(txt); os.makedirs('out_strat_coords', exist_ok=True); open('out_strat_coords/結果.md', 'w').write(txt); R.to_pickle(LAB / 'cache/strat_coords.pkl')
# 圖：每策略一列：落點分布（占比）、60 日超額（格內）
INK2 = '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 8.5, 'axes.titlesize': 10})
fig, ax = plt.subplots(2, 4, figsize=(19, 9.5))
for k, g in enumerate(G):
    Rg = R[R.策略 == g]; n = Rg.pivot_table(index='si', columns='ai', values='x60', aggfunc='size').reindex(index=range(8), columns=range(5)).fillna(0)
    m = Rg.pivot_table(index='si', columns='ai', values='x60', aggfunc='mean').reindex(index=range(8), columns=range(5))
    for r_, (Mx, cm, ttl, fmt, lim) in enumerate(((n / len(Rg) * 100, 'Blues', '落點占比（%）', '{:.0f}', None), (m.where(n >= 30) * 100, 'RdBu', '60 日超額（%；筆數 < 30 空白）', '{:+.1f}', 8))):
        a = ax[r_, k]; V = Mx.to_numpy()[::-1]
        im = a.imshow(V, cmap=cm, vmin=(-lim if lim else 0), vmax=(lim if lim else np.nanmax(V)), aspect='auto')
        for (yy, xx), v in np.ndenumerate(V):
            if np.isfinite(v) and (lim or v >= .5): a.text(xx, yy, fmt.format(v), ha='center', va='center', fontsize=7.5, color='black')
        for si_, ai_ in STAIR: a.add_patch(plt.Rectangle((ai_ - .5, 7 - si_ - .5), 1, 1, fill=False, ec='#222222', lw=1.6))
        a.set_xticks(range(5)); a.set_xticklabels(AL); a.set_yticks(range(8)); a.set_yticklabels(SL[::-1]); a.set_title(f'{g}\n{ttl}' if r_ == 0 else ttl)
        if k == 0: a.set_ylabel('價差％（EMA12−EMA200）')
fig.suptitle('T1、T2、X1 進場訊號落在二維座標的哪裡？落點不同、之後報酬不同嗎？｜奇數代碼、決策日 2005-01～2024-08（黑框＝階梯）', fontsize=12, x=.01, ha='left')
fig.text(.01, .005, '60 日超額＝決策日隔日開盤進、60 日後開盤出，減同日股池平均（四策略同口徑，不是策略實際報酬）；T1／T2＝20 條擾動路徑的實際進場去重；X1＝每月名單（主候選是原版的子集）。', fontsize=8, color=INK2)
fig.tight_layout(rect=(0, .02, 1, .95)); fig.savefig('out_strat_coords/fig_strat_coords.png', dpi=130)
