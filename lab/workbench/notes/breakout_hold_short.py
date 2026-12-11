# 觀察（觀察期，奇數代碼，事件日 2005-01～2024-08）：使用者型態的短線版（5／10／20 日），進場＝整理後再創高那根
# 兩種再創高定義：K＝收盤 > 強 K 起最高收盤（原版）；H＝收盤 > 強 K 起最高價（含盤中）
# 兩種進場：收盤＝突破當日收盤買（當日漲停收盤剔除）；開盤＝隔日開盤買（隔日漲停鎖死剔除）
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
U = wb.universe(min_amt_q=0.2); um = wb._mask(U)
C, Hh, L, V = d.C, d.H, d.L, d.V.astype(np.float64)
g = lambda *a, **k: np.asarray(wb.f(*a, **k).a, np.float64)
WR = g('wr', n=50); r1 = g('ret', n=1)
vma = pd.DataFrame(V).rolling(20, min_periods=15).mean().shift(1).to_numpy()
hc60 = pd.DataFrame(C).rolling(60, min_periods=50).max().shift(1).to_numpy()
BEG = np.searchsorted(d.dates, pd.Timestamp('2005-01-01')); END = np.searchsorted(d.dates, pd.Timestamp('2024-08-15'), 'right')
lim = np.where(d.dates < pd.Timestamp('2015-06-01'), 0.065, 0.095)[:, None]; LUc = r1 >= lim
OUT = __import__('pathlib').Path('/home/claude/tw-screener/lab/workbench/notes/out_breakout_hold')
B1 = (r1 >= 0.05) & (V >= 2 * vma) & (C >= hc60) & um
def scan(mode):
    rows = []
    for j in np.nonzero((d.parity == 1) & B1[BEG:END].any(0))[0]:
        nxt = 0
        for b in np.nonzero(B1[:, j])[0]:
            if b < max(BEG, nxt) or b >= END: continue
            lowb = L[b, j]; hi = C[b, j] if mode == 'K' else Hh[b, j]; res = None
            for t in range(b + 1, min(T, b + 61)):
                c = C[t, j]
                if not np.isfinite(c): continue
                if c < lowb or WR[t, j] > 50: res = ('失敗', t); break
                if c > hi and t - b - 1 >= 3: res = ('觸發', t); break
                hi = max(hi, c if mode == 'K' else Hh[t, j])
            if res is None: res = ('逾時', min(T - 1, b + 60))
            rows.append((mode, b, j, res[0], res[1], res[1] - b - 1)); nxt = res[1] + 1
    return pd.DataFrame(rows, columns=['定義', 'b', 'j', '結果', 't', '整理天數'])
E = pd.concat([scan('K'), scan('H')], ignore_index=True); E = E[E.結果 == '觸發'].reset_index(drop=True)
# 對照：一般回測後再創高（O-006，回測 ≥3%）
EV = pd.read_pickle('/home/claude/tw-screener/lab/cache/pullback_events_all.pkl'); EV = EV[EV.depth >= 0.03]
EV = pd.DataFrame({'定義': '對照：一般回測後再創高', 't': EV.t.to_numpy(), 'j': EV.j.to_numpy(), '整理天數': EV.total.to_numpy() - 1})
A = pd.concat([E[['定義', 't', 'j', '整理天數']], EV], ignore_index=True)
A['定義'] = A['定義'].replace({'K': '型態（收盤 > 期間最高收盤）', 'H': '型態（收盤 > 期間最高價）'})
def fwd_close(h):
    X = np.full((T, N), np.nan); X[:-h] = d.Cff[h:]
    with np.errstate(all='ignore'): r = X / C - 1
    r[LUc] = np.nan; return r
for h in (5, 10, 20):
    for nm, r in (('收', fwd_close(h)), ('開', wb._fwd(h))):
        rnd = np.nanmean(np.where(um, r, np.nan), axis=1)
        A[f'{nm}{h}'] = r[A.t, A.j] - 0.0077; A[f'{nm}x{h}'] = A[f'{nm}{h}'] + 0.0077 - rnd[A.t]
A['date'] = d.dates[A.t]
def summ(g, e):
    o = {'筆數': g[f'{e}20'].notna().sum()}
    for h in (5, 10, 20):
        v = g[f'{e}{h}'].dropna(); x = g[f'{e}x{h}']
        mon = pd.Series(x.to_numpy(), index=g.date).dropna().groupby(lambda z: z.to_period('M')).mean()
        o[f'{h}日勝率'] = (v > 0).mean(); o[f'{h}日淨'] = v.mean(); o[f'{h}日超額'] = x.mean(); o[f'{h}日t'] = mon.mean() / (mon.std() / np.sqrt(len(mon)))
    v = g[f'{e}20'].dropna(); o['20日中位'] = v.median(); o['20日跌>10%'] = (v <= -0.1).mean(); o['20日漲>15%'] = (v >= 0.15).mean()
    o['2005–15 20日超額'] = g[g.date <= '2015-12-31'][f'{e}x20'].mean(); o['2016–24 20日超額'] = g[g.date >= '2016-01-01'][f'{e}x20'].mean()
    return pd.Series(o)
def fmt(df):
    f = df.copy()
    for c in f.columns:
        f[c] = f[c].map(lambda x: f'{int(x)}' if c == '筆數' else (f'{x:.1f}' if c.endswith('t') else (f'{x:.0%}' if '勝率' in c else (f'{x:.1%}' if ('跌' in c or '漲' in c) else f'{x:+.2%}'))))
    return f.to_markdown()
out = ['# 使用者型態短線版：整理後再創高那根進場（奇數、事件 2005-01～2024-08；扣成本 0.77%；超額＝減同日股池同窗平均）']
cols = ['筆數', '5日勝率', '5日超額', '10日勝率', '10日淨', '10日超額', '10日t', '20日勝率', '20日淨', '20日超額', '20日t', '20日中位', '20日跌>10%', '20日漲>15%', '2005–15 20日超額', '2016–24 20日超額']
for e, en in (('收', '突破當日收盤進場'), ('開', '隔日開盤進場')):
    out.append(f'\n## {en}\n' + fmt(A.groupby('定義', sort=False).apply(summ, e)[cols]))
    lab = ['3–5 日', '6–10', '11–20', '21–60']
    Z = A.assign(整理=pd.cut(A.整理天數, [2, 5, 10, 20, 60], labels=lab)).dropna(subset=['整理'])
    out.append(f'\n依整理天數（{en}）\n' + fmt(Z.groupby(['定義', '整理'], sort=False, observed=True).apply(summ, e)[['筆數', '10日勝率', '10日超額', '20日勝率', '20日超額', '20日t', '20日跌>10%', '20日漲>15%']]))
txt = '\n'.join(out); print(txt); (OUT / '結果_短線.md').write_text(txt, encoding='utf-8')
A.to_pickle('/home/claude/tw-screener/lab/cache/breakout_hold_short.pkl')
# 圖：收盤進場，三組 × 5／10／20 日 超額與勝率
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 9, 'axes.titlesize': 10})
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2)); grp = list(A.定義.unique()); colr = [BLUE, '#7fb2ee', GRAY]
for k, (e, en) in enumerate((('收', '突破當日收盤進場'), ('開', '隔日開盤進場'))):
    S = A.groupby('定義', sort=False).apply(summ, e); a = ax[k]; x = np.arange(3); w = 0.26
    for i, gname in enumerate(grp):
        v = [S.loc[gname, f'{h}日超額'] * 100 for h in (5, 10, 20)]; tt = [S.loc[gname, f'{h}日t'] for h in (5, 10, 20)]
        a.bar(x + (i - 1) * w, v, w * 0.92, color=colr[i], label=gname)
        for xi, vi, ti in zip(x + (i - 1) * w, v, tt): a.text(xi, vi + (0.03 if vi >= 0 else -0.03), f'{vi:+.2f}\nt{ti:.1f}', ha='center', va='bottom' if vi >= 0 else 'top', fontsize=6.5, color=INK)
    a.axhline(0, color=INK2, lw=.8); a.set_xticks(x, ['5 日', '10 日', '20 日']); a.set_title(f'{en}：超額（%，扣成本）')
    lo, hi = a.get_ylim(); a.set_ylim(min(lo, 0) * 1.4 - 0.1, hi * 1.5)
    if k == 0: a.legend(frameon=False, fontsize=7.5, loc='upper left')
S = A.groupby('定義', sort=False).apply(summ, '收'); a = ax[2]
for i, gname in enumerate(grp):
    a.plot([5, 10, 20], [S.loc[gname, f'{h}日勝率'] * 100 for h in (5, 10, 20)], '-o', color=colr[i], lw=2, label=gname)
a.axhline(50, color=INK2, lw=.8, ls='--'); a.set_xticks([5, 10, 20], ['5 日', '10 日', '20 日']); a.set_title('勝率（%，收盤進場、扣成本）'); a.set_ylim(35, 60)
for z in ax: z.grid(axis='y', color='#eeeeee', lw=.8); z.set_axisbelow(True)
fig.suptitle('強 K 後整理（不破強 K 低點、威廉 50 不低於 −50）再創高那根進場：短線 5／10／20 日', fontsize=11, x=0.01, ha='left', color=INK)
fig.text(0.01, 0.005, '奇數代碼、事件 2005-01～2024-08。強 K：漲 ≥5%、量 ≥2 倍、收盤創 60 日高；整理 ≥3 日。對照＝一般回測（≥3%）後再創 250 日高（不要求強 K、不破低、威廉）。', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.94)); fig.savefig(OUT / '圖_型態_短線.png', dpi=150); plt.close(fig)
