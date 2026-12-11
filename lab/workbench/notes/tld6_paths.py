# 觀察（觀察期，奇數代碼，事件 2005-01～2024-05）：T_ld 首次站上 6 之後——繼續漲者的最高 T_ld、反轉者的 T_ld 走勢
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
um = wb._mask(wb.universe(min_amt_q=0.2))
C = d.C; TL = np.asarray(wb.f('tld').a, np.float64)
A12 = np.asarray(wb.f('atrp', n=12).a, np.float64); A200 = np.asarray(wb.f('atrp', n=200).a, np.float64)
r20 = np.asarray(wb.f('ret', n=20).a, np.float64); S5 = TL - np.vstack([np.full((5, N), np.nan), TL[:-5]])
tr_ = d.taiex_tr; ma = pd.Series(tr_).rolling(200).mean().to_numpy(); bull = np.r_[False, (tr_ > ma)[:-1]]
BEG = np.searchsorted(d.dates, pd.Timestamp('2005-01-01')); END = np.searchsorted(d.dates, pd.Timestamp('2024-05-31'), 'right')
H = 120; rows = []; PT, PP = [], []
for j in np.nonzero(d.parity == 1)[0]:
    armed = False
    for t in range(T):
        x = TL[t, j]
        if not np.isfinite(x): continue
        if x <= 2: armed = True; continue
        if armed and x >= 6:
            armed = False
            if not (BEG <= t < END and um[t, j]) or t + H + 1 >= T: continue
            c0 = C[t, j]; seg = C[t + 1:t + 61, j] / c0 - 1; out, tk = '未定', None
            for k, v in enumerate(seg, 1):
                if not np.isfinite(v): continue
                if v >= 0.20: out, tk = '繼續漲', k; break
                if v <= -0.10: out, tk = '反轉', k; break
            tl = TL[t:t + H + 1, j]; pr = C[t:t + H + 1, j] / c0
            # T_ld 高峰：事件後到 T_ld 首次跌回 < 3（或 120 日）之間的最高值
            end = next((k for k in range(1, H + 1) if np.isfinite(tl[k]) and tl[k] < 3), H)
            pk = int(np.nanargmax(tl[:end + 1])); ppk = int(np.nanargmax(pr[:end + 1]))
            rows.append(dict(t=t, j=j, 結局=out, 觸發日=tk, 峰值TL=tl[pk], 峰值日=pk, 段落天數=end, 峰值時漲幅=pr[pk] - 1, 段內最高漲幅=pr[ppk] - 1, 價格峰日=ppk,
                             段末漲幅=pr[end] - 1, 事件斜率5=S5[t, j], 事件20日漲幅=r20[t, j], 收斂比=A200[t, j] / A12[t, j], 大盤多頭=bool(bull[t])))
            PT.append(tl); PP.append(pr)
E = pd.DataFrame(rows); PT = np.array(PT); PP = np.array(PP); E['date'] = d.dates[E.t]
L_ = [f'# T_ld 首次站上 6（前次曾 ≤ 2）之後（奇數、事件 2005-01～2024-05、{len(E)} 筆）\n', '結局（60 日內先到 +20%＝繼續漲、先到 −10%＝反轉）：' + '、'.join(f'{k} {v}（{v / len(E):.0%}）' for k, v in E.結局.value_counts().items())]
def q(s): return f'中位 {s.median():.2f}、25%～75% {s.quantile(.25):.2f}～{s.quantile(.75):.2f}、90% {s.quantile(.9):.2f}'
for oc in ('繼續漲', '反轉', '未定'):
    g = E[E.結局 == oc]
    L_.append(f'\n## {oc}（{len(g)} 筆）\n- 峰值 T_ld：{q(g.峰值TL)}\n- T_ld 峰值在事件後第幾天：{q(g.峰值日)}\n- 段落長度（到 T_ld < 3 或 120 日）：{q(g.段落天數)}'
              f'\n- T_ld 峰值當天的漲幅：{q(g.峰值時漲幅 * 100)}（%）\n- 段內股價最高漲幅：{q(g.段內最高漲幅 * 100)}（%）；股價峰值在第幾天：{q(g.價格峰日)}'
              f'\n- T_ld 峰值日 − 股價峰值日：{q(g.峰值日 - g.價格峰日)}（負＝T_ld 先到頂）；段末（T_ld 跌回 3）漲幅：{q(g.段末漲幅 * 100)}（%）'
              f'\n- 事件當天：5 日斜率 {g.事件斜率5.median():.2f}、20 日漲幅 {g.事件20日漲幅.median():.1%}、ATR200÷ATR12 {g.收斂比.median():.2f}、大盤多頭 {g.大盤多頭.mean():.0%}')
G = E[E.結局 == '繼續漲'].copy(); G['峰值區間'] = pd.cut(G.峰值TL, [6, 8, 10, 12, 15, 40])
L_.append('\n## 繼續漲：峰值 T_ld 分組\n' + G.groupby('峰值區間', observed=True).agg(筆數=('t', 'size'), 段內最高漲幅=('段內最高漲幅', 'median'), 峰值時漲幅=('峰值時漲幅', 'median'), 段末漲幅=('段末漲幅', 'median'), 峰值日=('峰值日', 'median'), 段落天數=('段落天數', 'median')).to_markdown(floatfmt='.3f'))
# 事件當天的特徵能不能分辨結局（只描述）
E['繼續'] = (E.結局 == '繼續漲').astype(float); E['反'] = (E.結局 == '反轉').astype(float)
fr = []
for f in ('事件斜率5', '事件20日漲幅', '收斂比'):
    qq = pd.qcut(E[f].rank(method='first'), 5, labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5']); t_ = E.groupby(qq, observed=True).agg(中位=(f, 'median'), 繼續漲率=('繼續', 'mean'), 反轉率=('反', 'mean')); t_.index = [f'{f}-{i}' for i in t_.index]; fr.append(t_)
t_ = E.groupby('大盤多頭').agg(中位=('大盤多頭', 'mean'), 繼續漲率=('繼續', 'mean'), 反轉率=('反', 'mean')); t_.index = [f'大盤多頭-{i}' for i in t_.index]; fr.append(t_)
L_.append('\n## 事件當天特徵 → 結局比例（只描述）\n' + pd.concat(fr).to_markdown(floatfmt='.3f'))
txt = '\n'.join(L_); print(txt)
import os; os.makedirs('out_tld6', exist_ok=True); open('out_tld6/結果.md', 'w').write(txt); E.to_pickle('/home/claude/tw-screener/lab/cache/tld6_paths.pkl')
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 10})
fig, ax = plt.subplots(2, 2, figsize=(13, 8)); K = np.arange(H + 1)
for oc, c in (('繼續漲', BLUE), ('反轉', ORANGE), ('未定', GRAY)):
    m = (E.結局 == oc).to_numpy()
    for a, M_, nm in ((ax[0, 0], PT, 'T_ld'), (ax[0, 1], (PP - 1) * 100, '漲幅')):
        md = np.nanmedian(M_[m], axis=0); lo = np.nanquantile(M_[m], .25, axis=0); hi = np.nanquantile(M_[m], .75, axis=0)
        a.plot(K, md, color=c, lw=2, label=f'{oc}（{m.sum()}）'); a.fill_between(K, lo, hi, color=c, alpha=.12)
ax[0, 0].axhline(6, color=INK2, ls='--', lw=.8); ax[0, 0].axhline(0, color=INK2, lw=.6); ax[0, 0].set_title('事件後 T_ld 路徑（中位數＋25%～75% 區間）'); ax[0, 0].legend(frameon=False, fontsize=8)
ax[0, 1].axhline(0, color=INK2, lw=.6); ax[0, 1].set_title('事件後股價漲幅（%，中位數＋25%～75%）'); ax[0, 1].legend(frameon=False, fontsize=8)
for a in ax[0]: a.set_xlabel('事件後交易日'); a.grid(color='#f0f0f0', lw=.6)
a = ax[1, 0]; bins = np.arange(6, 20.5, 0.5)
for oc, c in (('繼續漲', BLUE), ('反轉', ORANGE)):
    v = E[E.結局 == oc].峰值TL.clip(upper=20); a.hist(v, bins=bins, density=True, histtype='step', lw=2, color=c, label=f'{oc}（中位 {E[E.結局 == oc].峰值TL.median():.1f}）')
a.set_title('段內最高 T_ld 的分布（到 T_ld 跌回 3 為止）'); a.legend(frameon=False, fontsize=8); a.set_yticks([]); a.set_xlabel('最高 T_ld')
a = ax[1, 1]; g = E[E.結局 == '繼續漲']; dd = (g.峰值日 - g.價格峰日).clip(-60, 60)
a.hist(dd, bins=np.arange(-60, 62, 4), color=BLUE, alpha=.8); a.axvline(0, color=INK2, lw=1)
a.set_title(f'繼續漲：T_ld 峰值日 − 股價峰值日（中位 {(g.峰值日 - g.價格峰日).median():.0f} 日；負＝T_ld 先到頂）'); a.set_xlabel('天數'); a.set_yticks([])
fig.suptitle('T_ld 首次站上 6 之後：繼續漲 vs 反轉（結局事後才知，只描述）｜奇數代碼、事件 2005-01～2024-05', fontsize=11, x=0.01, ha='left', color=INK)
fig.text(0.01, 0.005, '事件＝T_ld 從 ≤ 2 回升後首次 ≥ 6；結局＝60 日內先到 +20%（繼續漲）或 −10%（反轉）；段落＝事件到 T_ld 首次跌回 < 3（最多 120 日）。', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.02, 1, 0.95)); fig.savefig('out_tld6/圖_T_ld6之後.png', dpi=140)
