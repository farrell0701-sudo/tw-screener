# 觀察 O-097（奇數）：形成期報酬拆成日內 Σln(收/開) 與隔夜 Σln(開/前收)——在 X1 營收股池、T2 候選、T1 事件、全股池內的分辨力；控制總報酬、ATR、距 50 日高
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
sys.path.insert(0, str(LAB / 'workbench'))
import numpy as np, pandas as pd
from data import Base
import engine, full, wb
from rank import RankSim
from M469 import adj_ohlc
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); B = Base(); assert list(B.keys) == list(d.keys); dates = pd.DatetimeIndex(d.dates)
O, H, L, C, tr, atr, V = adj_ohlc(B)
Cp = pd.DataFrame(C).ffill().shift(1).to_numpy()
with np.errstate(all='ignore'):
    ID = np.log(C / O); ON = np.log(O / Cp)
ok = np.isfinite(ID) & np.isfinite(ON) & (O > 0)
ID = np.where(ok, ID, np.nan); ON = np.where(ok, ON, np.nan)
def rs(a, n): return pd.DataFrame(a).rolling(n, min_periods=int(n * .75)).sum().to_numpy()
I20, O20, I60, O60 = rs(ID, 20), rs(ON, 20), rs(ID, 60), rs(ON, 60)
AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
Cf = pd.DataFrame(d.C).ffill().to_numpy(); DH = Cf / pd.DataFrame(Cf).rolling(50, min_periods=40).max().to_numpy() - 1
um = wb._mask(wb.universe(min_amt_q=0.2)); F50 = wb._fwd(50); Bm = np.nanmean(np.where(um, F50, np.nan), 1)
END = pd.Timestamp('2024-08-31'); odd = d.parity == 1
# 股池
s2 = RankSim(engine.load_spec('x1'), B); s1 = RankSim(engine.load_spec('v41'), B)
RK2 = np.isfinite(np.asarray(s2.RK)); RK1 = np.isfinite(np.asarray(s1.RK))
xo = full.FullSim(engine.load_spec('x'), B); xh = full.FullSim(engine.load_spec('x_dh5'), B)
mi = [t for t in wb._sample_idx('2005-01-01', '2024-08-31', 'M')]
pools = []
for t in mi:
    pools += [('全股池', t, j) for j in np.nonzero(um[t] & odd)[0]]
    pools += [('T2 候選（T_ld 強勢池）', t, j) for j in np.nonzero(RK2[t] & odd)[0]]
for t in xo.rd:
    if dates[t] > END: continue
    pools += [('X1 營收池（R4 前10%∩W%R<20）', t, j) for j in xo.lists(t) if odd[j]]
    pools += [('X1 主候選 x_dh5', t, j) for j in xh.lists(t) if odd[j]]
last = {}
for t in range(len(dates)):                                       # T1 事件：同檔 50 日冷卻
    if dates[t] < pd.Timestamp('2005-01-01') or dates[t] > END: continue
    for j in np.nonzero(RK1[t] & odd)[0]:
        if t - last.get(j, -999) >= 50: pools.append(('T1 事件', t, j)); last[j] = t
P = pd.DataFrame(pools, columns=['pool', 't', 'j'])
t_, j_ = P.t.to_numpy(), P.j.to_numpy()
P['i20'], P['o20'], P['i60'], P['o60'] = I20[t_, j_], O20[t_, j_], I60[t_, j_], O60[t_, j_]
P['gap0'] = ON[t_, j_]; P['ap'] = AP[t_, j_]; P['dh'] = DH[t_, j_]
P['f'] = F50[t_, j_]; P['x50'] = P.f - Bm[t_]; P['r50'] = P.f - .0077
P = P.dropna(subset=['i20', 'o20', 'i60', 'o60', 'f']).copy()
P['tot20'] = P.i20 + P.o20; P['tot60'] = P.i60 + P.o60; P['d20'] = P.i20 - P.o20; P['d60'] = P.i60 - P.o60
P['date'] = dates[P.t]; P['yr'] = P.date.dt.year; P['期'] = np.where(P.yr <= 2015, '2005–15', '2016–24')
P['ltail'] = (P.r50 <= -.2).astype(float); P['rtail'] = (P.r50 >= .3).astype(float)
rng = np.random.default_rng(11)
def terc(S, col, by=None):
    """同一取樣日（或同組）內排三分位，避免時期效應。"""
    g = S.groupby(['t'] + ([by] if by else []))[col]
    pc = g.rank(pct=True)
    return pd.cut(pc, [0, 1 / 3, 2 / 3, 1.0001], labels=['低', '中', '高'], include_lowest=True)
def ci(S, col):
    ys = S.yr.unique(); by = {y: S[S.yr == y] for y in ys}
    def df(x): return x[x[col] == '高'].x50.mean() - x[x[col] == '低'].x50.mean()
    bs = [df(pd.concat([by[y] for y in rng.choice(ys, len(ys))])) for _ in range(300)]
    return np.nanquantile(bs, [.025, .975])
out = ['# O-097 形成期報酬拆成日內 vs 隔夜（奇數、2005～2024-08；50 日、隔日開盤進出、隔日漲停鎖死剔除；超額＝減股池等權；左尾 ≤−20%、右尾 ≥+30%；三分位為同一取樣日內排序）\n',
       '特徵：日內減隔夜 d＝Σln(收/開) − Σln(開/前收)（還原價）；高＝漲幅多在盤中、低＝漲幅多在跳空。\n']
summ = []
for pool, S in P.groupby('pool', sort=False):
    out.append(f'\n## {pool}（{len(S):,} 筆；超額 {S.x50.mean():+.2%}、左尾 {S.ltail.mean():.1%}、右尾 {S.rtail.mean():.1%}）')
    cr = S[['i20', 'o20', 'd20', 'tot20', 'd60', 'ap', 'dh']].corr(method='spearman')
    out.append(f'相關（Spearman）：d20 與 20 日總報酬 {cr.loc["d20", "tot20"]:.2f}、ATR {cr.loc["d20", "ap"]:.2f}、距 50 日高 {cr.loc["d20", "dh"]:.2f}；日內 20 與隔夜 20 {cr.loc["i20", "o20"]:.2f}')
    rows = []
    for col, nm in (('d20', '日內−隔夜 20 日'), ('d60', '日內−隔夜 60 日'), ('i20', '只看日內 20 日'), ('o20', '只看隔夜 20 日'), ('gap0', '訊號日當天跳空')):
        S = S.copy(); S['q'] = terc(S, col)
        a, b = S[S.q == '高'], S[S.q == '低']; lo, hi = ci(S, 'q')
        p1 = {per: S[(S.期 == per) & (S.q == '高')].x50.mean() - S[(S.期 == per) & (S.q == '低')].x50.mean() for per in ('2005–15', '2016–24')}
        rows.append({'特徵': nm, '低 超額': b.x50.mean(), '中 超額': S[S.q == '中'].x50.mean(), '高 超額': a.x50.mean(), '高−低': a.x50.mean() - b.x50.mean(), '區間': f'{lo:+.1%}～{hi:+.1%}',
                     '2005–15': p1['2005–15'], '2016–24': p1['2016–24'], '低 左尾': b.ltail.mean(), '高 左尾': a.ltail.mean(), '低 右尾': b.rtail.mean(), '高 右尾': a.rtail.mean()})
    out.append(pd.DataFrame(rows).to_markdown(index=False, floatfmt='+.3f'))
    # 控制：20 日總報酬、ATR、距 50 日高 三分位內，再分 d20 三分位
    S = S.copy(); rr = []
    for ctl, cn in (('tot20', '20 日總報酬'), ('ap', 'ATR%'), ('dh', '距 50 日高')):
        S['c'] = terc(S, ctl)
        for c, g in S.groupby('c', observed=True):
            g = g.copy(); g['q'] = terc(g, 'd20')
            a, b = g[g.q == '高'], g[g.q == '低']
            rr.append({'控制': f'{cn} {c}', '筆數': len(g), '高−低 超額': a.x50.mean() - b.x50.mean(), '低 左尾': b.ltail.mean(), '高 左尾': a.ltail.mean(), '低 右尾': b.rtail.mean(), '高 右尾': a.rtail.mean()})
    out.append('\n控制後（各控制三分位內再分 d20 三分位）：\n' + pd.DataFrame(rr).to_markdown(index=False, floatfmt='+.3f'))
    summ.append((pool, rows[0]['高−低'], np.mean([r['高−低 超額'] for r in rr])))
out.insert(3, '\n## 摘要：d20 高−低（未控制／三種控制 9 格平均）\n' + '\n'.join(f'- {p}：{a:+.2%}／{b:+.2%}' for p, a, b in summ))
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_日內隔夜.md', 'w').write(txt); P.to_pickle(LAB / 'cache/intra_over.pkl')
