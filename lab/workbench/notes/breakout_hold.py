# 觀察（觀察期，奇數代碼，事件日 2005-01～2024-08）：使用者型態（2026-12-11 截圖 6122）
# 強勢 K 棒 B（t 日）：漲幅 ≥ 5%、量 ≥ 20 日均量 × 2、收盤 ≥ 前 60 日最高收盤（突破整理／趨勢）
# 整理：B 之後每天 收盤 ≥ B 的最低價 且 威廉 50 ≥ −50（wb.wr 慣例 ≤ 50）
# 進場觸發：整理 ≥ 3 日後，第一天收盤 > B 起整理期間最高收盤（再突破）→ 隔日開盤進（wb._fwd，剔除隔日漲停鎖死）
# 失敗：整理期間任一天收盤 < B 低點或威廉 < −50，或 60 日內沒再突破
# 變體：B 改為「3 日漲 ≥ 10%」（一段強勢）
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
U = wb.universe(min_amt_q=0.2); um = wb._mask(U)
C, L, V = d.C, d.L, d.V.astype(np.float64)
g = lambda *a, **k: np.asarray(wb.f(*a, **k).a, np.float64)
WR = g('wr', n=50); r1 = g('ret', n=1); r3 = g('ret', n=3)
vma = pd.DataFrame(V).rolling(20, min_periods=15).mean().shift(1).to_numpy()
hc60 = pd.DataFrame(C).rolling(60, min_periods=50).max().shift(1).to_numpy()
BEG = np.searchsorted(d.dates, pd.Timestamp('2005-01-01')); END = np.searchsorted(d.dates, pd.Timestamp('2024-08-15'), 'right')
OUT = __import__('pathlib').Path('/home/claude/tw-screener/lab/workbench/notes/out_breakout_hold'); OUT.mkdir(exist_ok=True)
def scan(Bmask, tag):
    rows = []
    for j in np.nonzero((d.parity == 1) & Bmask[BEG:END].any(0))[0]:
        bs = np.nonzero(Bmask[:, j])[0]; nxt = 0
        for b in bs:
            if b < max(BEG, nxt) or b >= END: continue
            lowb = L[b, j]; hi = C[b, j]; res = None
            for t in range(b + 1, min(T, b + 61)):
                c = C[t, j]
                if not np.isfinite(c): continue
                if c < lowb or WR[t, j] > 50: res = ('失敗', t); break
                if c > hi:
                    if t - b - 1 >= 3: res = ('觸發', t); break
                    hi = c                                   # 整理不到 3 日就創高：視為 B 延續，更新高點
                    continue
            if res is None: res = ('逾時', min(T - 1, b + 60))
            n = res[1] - b - 1
            rows.append((tag, b, j, res[0], res[1], n, r1[b, j])); nxt = res[1] + 1
    return pd.DataFrame(rows, columns=['版本', 'b', 'j', '結果', 't', '整理天數', 'B漲幅'])
B1 = (r1 >= 0.05) & (V >= 2 * vma) & (C >= hc60) & um
B2 = (r3 >= 0.10) & (C >= hc60) & um & ~np.roll(B1, 0)   # 一段強勢（3 日 ≥ 10%），不含單根已列者
E = pd.concat([scan(B1, '單根強 K'), scan(B2, '一段強勢（3 日 ≥10%）')], ignore_index=True)
for h in (20, 60):
    r = wb._fwd(h); rnd = np.nanmean(np.where(um, r, np.nan), axis=1)
    E[f'r{h}'] = r[E.t, E.j] - 0.0077; E[f'x{h}'] = E[f'r{h}'] + 0.0077 - rnd[E.t]
# 對照：同一批 B 棒「隔日開盤就買」（不等整理）
for h in (20, 60):
    r = wb._fwd(h); rnd = np.nanmean(np.where(um, r, np.nan), axis=1)
    E[f'b{h}'] = r[E.b, E.j] - 0.0077; E[f'bx{h}'] = E[f'b{h}'] + 0.0077 - rnd[E.b]
E['date'] = d.dates[E.t]
def summ(g, p=''):
    v = g[f'{p}r60' if not p else f'{p}60'].dropna(); x = g[f'{p}x60' if not p else f'{p}x60'].dropna(); x20 = g['x20' if not p else 'bx20'].dropna()
    dt = d.dates[g.t if not p else g.b]
    mon = pd.Series(g[f'{p}x60' if not p else f'{p}x60'].to_numpy(), index=dt).dropna().groupby(lambda z: z.to_period('M')).mean()
    tt = mon.mean() / (mon.std() / np.sqrt(len(mon))) if len(mon) > 2 else np.nan
    return pd.Series({'筆數': len(v), '勝率60': (v > 0).mean(), '20日超額': x20.mean(), '60日淨': v.mean(), '60日中位': v.median(), '60日超額': x.mean(), 't': tt,
                      '跌>20%': (v <= -0.2).mean(), '漲>30%': (v >= 0.3).mean()})
def fmt(df):
    f = df.copy()
    for c in f.columns:
        f[c] = f[c].map(lambda x: f'{int(x)}' if c == '筆數' else (f'{x:.1f}' if c == 't' else (f'{x:.0%}' if c == '勝率60' else (f'{x:.1%}' if c in ('跌>20%', '漲>30%') else f'{x:+.2%}'))))
    return f.to_markdown()
L_ = ['# 使用者型態：強勢 K 棒後整理不破低、威廉 50 不低於 −50，再突破進場（奇數、事件 2005-01～2024-08）\n']
for v_, G in E.groupby('版本', sort=False):
    L_.append(f'\n## {v_}\n\nB 棒共 {len(G)} 根；結果：' + '、'.join(f'{k} {n}（{n / len(G):.0%}）' for k, n in G.結果.value_counts().items()))
    Tg = G[G.結果 == '觸發']
    tb = pd.concat({'型態觸發（再突破隔日開盤）': summ(Tg), 'B 棒隔日開盤就買（全部 B）': summ(G, 'b'),
                    '　└ 之後成功觸發者（事後才知）': summ(Tg, 'b'), '　└ 之後失敗者（事後才知）': summ(G[G.結果 == '失敗'], 'b')}, axis=1).T
    L_.append('\n' + fmt(tb))
    Tg = Tg.assign(整理=pd.cut(Tg.整理天數, [2, 5, 10, 20, 60], labels=['3–5 日', '6–10', '11–20', '21–60']))
    L_.append('\n依整理天數：\n' + fmt(Tg.groupby('整理', observed=True).apply(summ)))
    L_.append('\n依時期：\n' + fmt(Tg.groupby(np.where(Tg.date <= '2015-12-31', '2005–15', '2016–24')).apply(summ)))
# 與 O-006「回測後再創高」同整理天數對照（不要求強 K、不要求不破低）
EV = pd.read_pickle('/home/claude/tw-screener/lab/cache/pullback_types.pkl'); EV = EV[EV.depth >= 0.03]
EV = EV.assign(整理=pd.cut(EV.total - 1, [2, 5, 10, 20, 60], labels=['3–5 日', '6–10', '11–20', '21–60'])).dropna(subset=['整理'])
cmp = EV.groupby('整理', observed=True).apply(lambda g: pd.Series({'筆數': len(g), '勝率60': (g.r60 > 0).mean(), '60日超額': g.x60.mean(), '跌>20%': (g.r60 <= -0.2).mean(), '漲>30%': (g.r60 >= 0.3).mean()}))
L_.append('\n## 對照：O-006 回測後再創高（同整理天數，不要求強 K、不破低、威廉）\n' + cmp.to_markdown(floatfmt='.3f'))
txt = '\n'.join(L_); print(txt); (OUT / '結果.md').write_text(txt, encoding='utf-8')
E.to_pickle('/home/claude/tw-screener/lab/cache/breakout_hold.pkl')
# 圖
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 9, 'axes.titlesize': 10})
G = E[E.版本 == '單根強 K']; Tg = G[G.結果 == '觸發']
items = [('型態觸發\n（再突破隔日買）', summ(Tg), BLUE), ('強 K 隔日\n就買', summ(G, 'b'), GRAY),
         ('事後看：\n之後成功的', summ(Tg, 'b'), '#c9c9c9'), ('事後看：\n之後失敗的', summ(G[G.結果 == '失敗'], 'b'), '#c9c9c9')]
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
x = np.arange(len(items))
for k, (col, ttl, mul) in enumerate((('勝率60', '60 日勝率（%）', 100), ('60日超額', '60 日超額（%，減同日股池平均）', 100))):
    a = ax[k]; vals = [s[col] * mul for _, s, _ in items]
    bars = a.bar(x, vals, 0.65, color=[c for _, _, c in items])
    for xi, v in zip(x, vals): a.text(xi, v + (0.6 if v >= 0 else -0.6), f'{v:+.1f}' if col != '勝率60' else f'{v:.0f}', ha='center', va='bottom' if v >= 0 else 'top', fontsize=8, color=INK)
    if col == '勝率60': a.axhline(50, color=INK2, lw=.8, ls='--')
    a.axhline(0, color=INK2, lw=.8); a.set_xticks(x, [n for n, _, _ in items], fontsize=8); a.set_title(ttl)
    lo, hi = a.get_ylim(); a.set_ylim(lo * 1.2, hi * 1.15)
ax[0].text(2.5, 72, '灰色兩根要等事後\n才知道，不能交易', ha='center', fontsize=8, color=INK2)
a = ax[2]; lab = ['3–5 日', '6–10', '11–20', '21–60']; xx = np.arange(4)
tp = Tg.assign(整理=pd.cut(Tg.整理天數, [2, 5, 10, 20, 60], labels=lab)).groupby('整理', observed=True).apply(summ).reindex(lab)
a.plot(xx, tp['跌>20%'] * 100, '-o', color=ORANGE, lw=2, label='你的型態：跌 > 20%'); a.plot(xx, cmp.reindex(lab)['跌>20%'] * 100, '--o', color=ORANGE, lw=1.5, alpha=.6, label='一般回測後創高：跌 > 20%')
a.plot(xx, tp['60日超額'] * 100, '-o', color=BLUE, lw=2, label='你的型態：60 日超額'); a.plot(xx, cmp.reindex(lab)['60日超額'] * 100, '--o', color=BLUE, lw=1.5, alpha=.6, label='一般回測後創高：60 日超額')
a.set_xticks(xx, lab); a.set_title('依整理天數（%）'); a.axhline(0, color=INK2, lw=.8); a.legend(frameon=False, fontsize=7.5); a.set_ylim(-1, 22)
for z in ax: z.grid(axis='y', color='#eeeeee', lw=.8); z.set_axisbelow(True)
fig.suptitle('強 K 突破後整理不破低、威廉 50 不低於 −50、再突破進場（單根強 K：漲 ≥5%、量 ≥2 倍、收盤創 60 日高）', fontsize=11, x=0.01, ha='left', color=INK)
fig.text(0.01, 0.005, '奇數代碼、事件 2005-01～2024-08；隔日開盤進場、持有 60 日、扣成本 0.77%。「一般回測後創高」＝O-006 事件（不要求強 K、不破低、威廉）。', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.94)); fig.savefig(OUT / '圖_型態.png', dpi=150); plt.close(fig)
