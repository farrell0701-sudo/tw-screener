# 觀察（奇數）：T2、T1、X1 主候選實際持股的報酬拆解——大盤／產業／產業內；進場時的產業動能與產業內動能位置；大盤急漲月與動能崩盤月表現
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
d = wb._d(); C = d.C; T, N = C.shape; um = wb._mask(wb.universe(min_amt_q=0.2)); dates = pd.DatetimeIndex(d.dates)
B = Base(); assert list(B.keys) == list(d.keys)
ind = np.asarray(d.industry, dtype=object); odd = d.parity == 1; col = {k: i for i, k in enumerate(d.keys)}
END = pd.Timestamp('2024-08-31')
# ---- 日報酬、大盤（股池等權）、產業（股池內、留一法） ----
Cf = pd.DataFrame(C).ffill().to_numpy()
r = np.full((T, N), np.nan); r[1:] = C[1:] / Cf[:-1] - 1
m = um.copy(); m[1:] &= um[:-1]; r = np.where(m & np.isfinite(r), r, np.nan); r = np.clip(r, -.5, 1.)
U = np.nanmean(r, 1); U = np.nan_to_num(U)
cats, code = np.unique(np.where(pd.isna(ind), '無', ind).astype(str), return_inverse=True)
K = len(cats); S = np.zeros((T, K)); n = np.zeros((T, K))
for k in range(K):
    js = code == k; x = r[:, js]; S[:, k] = np.nansum(x, 1); n[:, k] = np.isfinite(x).sum(1)
# 進場時位置：120 日報酬、產業平均（≥5 檔）、產業內殘差的橫斷面百分位
R120 = np.full_like(C, np.nan); R120[125:] = C[120:-5] / C[:-125] - 1
def pos(t, j):
    Ui = np.nonzero(um[t] & np.isfinite(R120[t]))[0]
    s = pd.DataFrame({'r': R120[t, Ui], 'k': code[Ui]}, index=Ui); s = s[s.groupby('k').r.transform('size') >= 5]
    if j not in s.index or cats[s.k[j]] == '無': return np.nan, np.nan, np.nan
    s['ri'] = s.groupby('k').r.transform('mean'); s['res'] = s.r - s.ri
    return s.r.rank(pct=True)[j], s.ri.rank(pct=True)[j], s.res.rank(pct=True)[j]
# ---- 交易 ----
recs = []
for nm, spec in (('T2', 'x1'), ('T1', 'v41')):
    s = RankSim(engine.load_spec(spec), B); seen = set()
    for p in range(20):
        _, tr, _ = s.path(p, seed_base=1000)
        for c_, d0, d1, w, ret, hold, why, st, lk in tr:
            if (c_, d0) in seen or d0 > END: continue
            seen.add((c_, d0)); j = col[c_]
            if not odd[j]: continue
            recs.append(dict(策略=nm, t=int(dates.get_loc(d0)) - 1, t1=int(dates.get_loc(d1)), j=j, 報酬=ret))
fd = full.FullSim(engine.load_spec('x_dh5'), B); rd = [t for t in fd.rd if dates[t] <= END]
for a, t in enumerate(rd[:-1]):
    for j in fd.lists(t):
        if odd[j]: recs.append(dict(策略='X1 主候選', t=t, j=j, t1=rd[a + 1], 報酬=np.nan))
R = pd.DataFrame(recs)
def decomp(t, t1, j):
    """收盤 t → 收盤 t1：個股、產業（留一）、股池等權；回傳累積報酬與逐日序列"""
    sl = slice(t + 1, t1 + 1); rj = np.nan_to_num(r[sl, j]); k = code[j]
    nk = n[sl, k] - np.isfinite(r[sl, j]); Ik = np.where(nk > 0, (S[sl, k] - rj) / np.maximum(nk, 1), U[sl])
    return rj, Ik, U[sl]
rows = []; pm = []
for i, x in R.iterrows():
    if x.t1 <= x.t: continue
    rj, Ik, Uu = decomp(x.t, x.t1, x.j); st, it, ut = np.prod(1 + rj) - 1, np.prod(1 + Ik) - 1, np.prod(1 + Uu) - 1
    a, b, c = pos(x.t, x.j)
    rows.append(dict(i=i, 個股=st, 產業=it, 股池=ut, 位置_總=a, 位置_產業=b, 位置_產業內=c))
    dd = dates[x.t + 1:x.t1 + 1]; df = pd.DataFrame({'s': rj, 'i': Ik, 'u': Uu}, index=dd)
    g = (1 + df).groupby(dd.to_period('M')).prod() - 1; g['策略'] = x.策略; g['n_days'] = df.groupby(dd.to_period('M')).size(); pm.append(g)
R = R.join(pd.DataFrame(rows).set_index('i'), how='inner')
R['大盤'] = R.股池; R['產業超額'] = R.產業 - R.股池; R['產業內超額'] = R.個股 - R.產業
R['期'] = np.where(dates[R.t] < '2016-01-01', '2005–15', '2016–24'); R['產業名'] = cats[code[R.j]]
PM = pd.concat(pm); PM.index.name = 'ym'; PM = PM.reset_index()
# 月度（等權平均持股）
MM = PM.groupby(['策略', 'ym'])[['s', 'i', 'u']].mean().reset_index()
tx = pd.Series(d.taiex_tr, index=dates); mret = tx.resample('ME').last().pct_change(); mret.index = mret.index.to_period('M')
mret = mret.loc['2005-02':'2024-08']; hot = set(mret[mret >= mret.quantile(.9)].index)
wml = pd.read_pickle(LAB / 'cache/momcrash_M.pkl')['動能贏家 − 輸家（WML）']; wml.index = wml.index.to_period('M'); crash = set(wml[wml <= wml.quantile(.1)].index)
G = ['T2', 'T1', 'X1 主候選']
out = ['# T2、T1、X1 主候選實際持股：報酬拆成 大盤／產業／產業內（奇數代碼、決策日 2005-01～2024-08；產業＝現況分類、股池內留一等權）\n',
       '每筆：收盤（決策日）→收盤（出場日），未扣成本、與實際成交價略有差。個股 = 大盤 + 產業超額 + 產業內超額（皆為累積報酬差，非對數，約略相加）。\n']
for g in G:
    Rg = R[R.策略 == g]
    tb = Rg.groupby('期')[['個股', '大盤', '產業超額', '產業內超額', '位置_總', '位置_產業', '位置_產業內']].mean(); tb.loc['全期'] = Rg[tb.columns].mean()
    tb.insert(0, '筆數', Rg.groupby('期').size().reindex(tb.index).fillna(len(Rg)).astype(int))
    out.append(f'\n## {g}（{len(Rg)} 筆）\n' + tb.to_markdown(floatfmt='.3f'))
    # 產業超額來自哪：依進場產業動能位置三分
    Rg = Rg.assign(產業位置=pd.cut(Rg.位置_產業, [0, 1 / 3, 2 / 3, 1], labels=['產業動能低', '中', '高']))
    t2 = Rg.groupby(['期', '產業位置'], observed=True)[['個股', '產業超額', '產業內超額']].agg(['mean']).droplevel(1, axis=1); t2['筆數'] = Rg.groupby(['期', '產業位置'], observed=True).size()
    out.append(f'\n### {g}：依進場時產業動能位置（三分）\n' + t2.to_markdown(floatfmt='.3f'))
    top = Rg.groupby('產業名').agg(筆數=('個股', 'size'), 產業超額=('產業超額', 'mean'), 產業內=('產業內超額', 'mean')).sort_values('筆數', ascending=False).head(8)
    out.append(f'\n### {g}：持股最多的產業（筆數前 8）\n' + top.to_markdown(floatfmt='.3f'))
# 月度：急漲月、崩盤月
def mon(sub):
    o = sub.groupby('策略')[['s', 'i', 'u']].mean().reindex(G); o.columns = ['持股', '同產業', '股池']; o['持股−產業'] = o.持股 - o.同產業; o['產業−股池'] = o.同產業 - o.股池; o['月數'] = sub.groupby('策略').size().reindex(G); return o
for nm, ss in (('大盤急漲月（加權報酬指數月漲幅前 10%）', hot), ('動能崩盤月（WML 最差 10%）', crash), ('其他月', None)):
    sub = MM[MM.ym.isin(ss)] if ss is not None else MM[~MM.ym.isin(hot | crash)]
    out.append(f'\n## {nm}：持股等權月報酬拆解\n' + mon(sub).to_markdown(floatfmt='.4f'))
for g in G:
    x = MM[(MM.策略 == g) & MM.ym.isin(hot | crash)].set_index('ym'); x['持股−產業'] = x.s - x.i; x['產業−股池'] = x.i - x.u
    x['類'] = ['急漲' if ym in hot else '' for ym in x.index]; x['類'] = x.類 + ['/崩盤' if ym in crash else '' for ym in x.index]
    out.append(f'\n### {g}：急漲／崩盤月明細\n' + x[['類', 's', 'i', 'u', '持股−產業', '產業−股池']].to_markdown(floatfmt='.3f'))
txt = '\n'.join(out); print(txt); os.makedirs('out_regime', exist_ok=True); open('out_regime/結果_策略動能拆解.md', 'w').write(txt)
R.to_pickle(LAB / 'cache/strat_ind_R.pkl'); MM.to_pickle(LAB / 'cache/strat_ind_MM.pkl')
# ---- 圖 ----
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
cl = {'大盤': '#9c9c9c', '產業超額': '#c0392b', '產業內超額': '#257de0'}
lab = []; x0 = 0
for g in G:
    for p in ('2005–15', '2016–24'):
        Rg = R[(R.策略 == g) & (R.期 == p)]; v = Rg[list(cl)].mean() * 100; bot_p = 0; bot_n = 0
        for k, c in cl.items():
            if v[k] >= 0: ax[0].bar(x0, v[k], .7, bottom=bot_p, color=c, label=k if x0 == 0 else None); bot_p += v[k]
            else: ax[0].bar(x0, v[k], .7, bottom=bot_n, color=c, label=k if x0 == 0 else None); bot_n += v[k]
        ax[0].plot(x0, Rg.個股.mean() * 100, 'k_', ms=14, mew=2); lab.append(f'{g}\n{p}'); x0 += 1
ax[0].set_xticks(range(len(lab)), lab, fontsize=7.5); ax[0].axhline(0, color='#666', lw=.8); ax[0].legend(frameon=False, fontsize=8); ax[0].set_title('每筆持有期報酬拆解（%；黑線＝個股合計）', loc='left')
for a, (nm, ss) in zip(ax[1:], (('大盤急漲月', hot), ('動能崩盤月', crash))):
    sub = mon(MM[MM.ym.isin(ss)]); xx = np.arange(len(G)); w = .25
    for k, (c, cc) in enumerate((('股池', '#9c9c9c'), ('產業−股池', '#c0392b'), ('持股−產業', '#257de0'))):
        a.bar(xx + (k - 1) * w, sub[c] * 100, w * .92, color=cc, label=c)
    a.set_xticks(xx, G); a.axhline(0, color='#666', lw=.8); a.legend(frameon=False, fontsize=8); a.set_title(f'{nm}：持股月報酬拆解（%）', loc='left')
fig.tight_layout(); fig.savefig('out_regime/fig_strat_ind_mom.png', dpi=140)
