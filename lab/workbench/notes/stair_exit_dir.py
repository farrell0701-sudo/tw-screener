# 觀察（觀察期，奇數代碼）：離開階梯的方向（往右上 vs 往左下等）與之後股價是否延續
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
um = wb._mask(wb.universe(min_amt_q=0.2)); C = d.C; O = d.O
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy()
SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
SB = [-10, 0, 5, 10, 20, 30, 50]; AB = [1.80, 2.50, 3.24, 4.26]
ok = np.isfinite(SP) & np.isfinite(AP)
SI = np.digitize(np.nan_to_num(SP), SB); AI = np.digitize(np.nan_to_num(AP), AB)
ST = ok & (((SI == 4) & (AI <= 1)) | ((SI == 5) & (AI == 1)) | ((SI == 6) & ((AI == 1) | (AI == 2))))
in5 = np.ones((T, N), bool)
for k in range(1, 6): in5[k:] &= ST[:-k]
in5[:5] = False
f20, f60 = wb._fwd(20), wb._fwd(60)
b20 = np.nanmean(np.where(um, f20, np.nan), 1); b60 = np.nanmean(np.where(um, f60, np.nan), 1)
BEG = np.searchsorted(d.dates, pd.Timestamp('2005-01-01')); END = np.searchsorted(d.dates, pd.Timestamp('2024-08-31'), 'right')
odd = d.parity == 1
def first_touch(t, j, up=.10, dn=.10, H=60):
    e = O[t + 1, j]
    if not np.isfinite(e) or e <= 0: return np.nan
    p = C[t + 1:t + 1 + H, j] / e - 1
    for v in p:
        if not np.isfinite(v): continue
        if v >= up: return 1.0
        if v <= -dn: return 0.0
    return np.nan
DIR = {(1, 0): '↑ 價差升', (-1, 0): '↓ 價差降', (0, 1): '→ 波動升', (0, -1): '← 波動降', (1, 1): '↗ 右上', (-1, -1): '↙ 左下', (-1, 1): '↘ 右下', (1, -1): '↖ 左上'}
rows = []
for j in np.nonzero(odd)[0]:
    last_x, last_s = -99, -99
    for t in np.nonzero(in5[BEG:END, j])[0] + BEG:
        if not um[t, j] or not np.isfinite(f60[t, j]): continue
        if not ST[t, j]:
            if t - last_x < 20 or not ok[t, j]: continue
            last_x = t; ds = int(np.sign(SI[t, j] - SI[t - 1, j])); da = int(np.sign(AI[t, j] - AI[t - 1, j]))
            rows.append((t, j, DIR.get((ds, da), '?'), SI[t, j] - SI[t - 1, j], AI[t, j] - AI[t - 1, j]))
        else:
            if t - last_s < 20: continue
            last_s = t; rows.append((t, j, '留在階梯（對照）', 0, 0))
D = pd.DataFrame(rows, columns=['t', 'j', '方向', 'dS', 'dA'])
D['x20'] = [f20[t, j] - b20[t] for t, j in zip(D.t, D.j)]; D['x60'] = [f60[t, j] - b60[t] for t, j in zip(D.t, D.j)]
D['r60'] = [f60[t, j] - .0077 for t, j in zip(D.t, D.j)]; D['先漲'] = [first_touch(t, j) for t, j in zip(D.t, D.j)]
D['date'] = d.dates[D.t]; D['期'] = np.where(D.date < '2016-01-01', '2005–15', '2016–24')
def agg(g):
    return pd.Series({'筆數': len(g), '20日超額': g.x20.mean(), '60日超額': g.x60.mean(), '60日淨勝率': (g.r60 > 0).mean(), '左尾≤−20%': (g.r60 <= -.2).mean(),
                      '右尾≥+30%': (g.r60 >= .3).mean(), '先+10%比': g.先漲.mean(), '2005–15 60日超額': g[g.期 == '2005–15'].x60.mean(), '2016–24 60日超額': g[g.期 == '2016–24'].x60.mean()})
order = ['留在階梯（對照）', '↗ 右上', '→ 波動升', '↑ 價差升', '↖ 左上', '↘ 右下', '↓ 價差降', '← 波動降', '↙ 左下']
R = D.groupby('方向').apply(agg).reindex([o for o in order if o in set(D.方向)])
# 時間區塊抽樣 95% 區間（年為區塊）：60 日超額 − 對照
yr = D.date.dt.year; rng = np.random.default_rng(1); yrs = np.unique(yr); ci = {}
base_by = {y: D[(yr == y) & (D.方向 == order[0])].x60 for y in yrs}
for o in order[1:]:
    if o not in set(D.方向): continue
    by = {y: D[(yr == y) & (D.方向 == o)].x60 for y in yrs}; bs = []
    for _ in range(1000):
        s = rng.choice(yrs, len(yrs)); a = pd.concat([by[y] for y in s]); b = pd.concat([base_by[y] for y in s]); bs.append(a.mean() - b.mean())
    ci[o] = (np.mean(bs), *np.quantile(bs, [.025, .975]))
R['60日超額−對照（區塊抽樣 95%）'] = [f'{ci[o][0]:+.2%}（{ci[o][1]:+.2%}～{ci[o][2]:+.2%}）' if o in ci else '' for o in R.index]
txt = f'# 離開階梯的方向 → 之後是否延續（奇數、2005-01～2024-08；事件＝前 5 日在階梯、當天離開，同檔 20 日冷卻；對照＝前 5 日在階梯、當天仍在，同檔 20 日一筆）\n\n' + R.to_markdown(floatfmt='.3f')
# 跳幾格：價差跳 ≥2 段 或 波動跳 ≥2 段
D['大跳'] = (D.dS.abs() >= 2) | (D.dA.abs() >= 2)
txt += '\n\n## 一次跳 2 段以上（非對照）\n' + D[D.方向 != order[0]].groupby('大跳').apply(agg).to_markdown(floatfmt='.3f')
# 離開時來自哪一格
D['來源'] = [f'S{SI[t - 1, j]}V{AI[t - 1, j] + 1}' for t, j in zip(D.t, D.j)]
txt += '\n\n## 來源格 × 方向（60 日超額，筆數 ≥ 80）\n' + D.pivot_table(index='來源', columns='方向', values='x60', aggfunc=lambda s: s.mean() if len(s) >= 80 else np.nan).reindex(columns=[o for o in order if o in set(D.方向)]).to_markdown(floatfmt='.3f')
print(txt); os.makedirs('out_stair_exit', exist_ok=True); open('out_stair_exit/結果.md', 'w').write(txt); D.to_pickle('/home/claude/tw-screener/lab/cache/stair_exit_dir.pkl')
# 圖
INK, INK2 = '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9, 'axes.titlesize': 10.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2})
R = R[R['筆數'] >= 30]
fig, ax = plt.subplots(1, 3, figsize=(16, 5.6)); lab = list(R.index); y = np.arange(len(lab))[::-1]
col = ['#9c9c9c' if l == order[0] else ('#257de0' if l in ('↗ 右上', '→ 波動升', '↑ 價差升') else ('#f47230' if l in ('↙ 左下', '← 波動降', '↓ 價差降') else '#2ca58d')) for l in lab]
a = ax[0]; a.barh(y, R['60日超額'] * 100, color=col); a.axvline(0, color=INK2, lw=.8)
for yy, v, n in zip(y, R['60日超額'] * 100, R['筆數']): a.text(v + (.1 if v >= 0 else -.1), yy, f'{v:+.2f}%（{int(n)}）', va='center', ha='left' if v >= 0 else 'right', fontsize=8, color=INK)
a.set_yticks(y); a.set_yticklabels(lab); a.set_title('60 日超額（括號＝筆數）'); a.set_xlabel('%')
a = ax[1]; a.barh(y, R['先+10%比'] * 100, color=col); a.axvline(50, color=INK2, lw=.8, ls='--')
for yy, v in zip(y, R['先+10%比'] * 100): a.text(v + .5, yy, f'{v:.0f}%', va='center', fontsize=8, color=INK)
a.set_yticks(y); a.set_yticklabels([]); a.set_xlim(30, 75); a.set_title('延續率：60 日內先碰 +10%（相對先碰 −10%）')
a = ax[2]; w = .38
a.barh(y + w / 2, R['右尾≥+30%'] * 100, w, color='#257de0', label='右尾：60 日 ≥ +30%'); a.barh(y - w / 2, R['左尾≤−20%'] * 100, w, color='#f47230', label='左尾：60 日 ≤ −20%')
a.set_yticks(y); a.set_yticklabels([]); a.set_title('左右尾（%）'); a.legend(frameon=False, fontsize=8, loc='lower right')
fig.suptitle('離開階梯時往哪走 → 之後股價延續嗎｜奇數代碼、2005-01～2024-08（事件當天收盤可知；隔日開盤進場）', fontsize=11.5, x=.01, ha='left', color=INK)
fig.text(.01, .005, '藍＝往右／上（波動或價差升高）；橘＝往左／下；綠＝混合方向；灰＝留在階梯的對照組。方向以當天格子與前一天比較；筆數 < 30 的方向（↖ 2 筆）不畫。', fontsize=8, color=INK2)
fig.tight_layout(rect=(0, .03, 1, .94)); fig.savefig('out_stair_exit/fig_stair_exit.png', dpi=140)
