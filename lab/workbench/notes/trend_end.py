# 觀察（觀察期，奇數代碼，決策點 2005-01～2024-05）：趨勢結束的跡象
# 趨勢股：收盤創 250 日高且 ≥ 前 120 日最低收盤 ×1.4；決策點＝之後第一次收盤 ≤ 高點 ×0.9
# 結局（120 日內先到者）：延續＝收盤 > 高點；結束＝收盤 ≤ 高點 ×0.75；否則未定
import sys, io, contextlib; sys.path.insert(0, '..')
from pathlib import Path
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
U = wb.universe(min_amt_q=0.2); um = wb._mask(U)
C, V = d.C, d.V.astype(np.float64)
g = lambda *a, **k: np.asarray(wb.f(*a, **k).a, np.float64)
hh = g('dist_high', n=250); r1 = g('ret', n=1); RSI = g('rsi', n=14); WR = g('wr', n=50)
MA50 = pd.DataFrame(C).rolling(50, min_periods=40).mean().to_numpy()
lo120 = pd.DataFrame(C).rolling(120, min_periods=100).min().to_numpy()
tr = d.taiex_tr; m20 = np.full(T, np.nan); m20[20:] = tr[20:] / tr[:-20] - 1
ma200 = pd.Series(tr).rolling(200).mean().to_numpy(); mbear = np.r_[False, (tr < ma200)[:-1]]
BEG = np.searchsorted(d.dates, pd.Timestamp('2005-01-01')); END = np.searchsorted(d.dates, pd.Timestamp('2024-05-31'), 'right'); LIM = np.searchsorted(d.dates, pd.Timestamp('2024-11-24'), 'right')
rows = []
for j in np.nonzero(d.parity == 1)[0]:
    c = C[:, j]; P = np.nan; pk = -1; fired = True
    for t in range(T):
        x = c[t]
        if not np.isfinite(x): continue
        q = (hh[t, j] >= -1e-9) and np.isfinite(lo120[t, j]) and x >= 1.4 * lo120[t, j]
        if (q and (np.isnan(P) or x > P)) or (not np.isnan(P) and x > P): P, pk, fired = x, t, False; continue
        if np.isnan(P): continue
        if not fired and x <= 0.9 * P:
            fired = True
            if BEG <= t < END and um[t, j]:
                out, td = '未定', None
                for k in range(t + 1, min(LIM, t + 121)):
                    y = c[k]
                    if not np.isfinite(y): continue
                    if y > P: out, td = '延續', k; break
                    if y <= 0.75 * P: out, td = '結束', k; break
                w0 = max(0, pk - 120); seg = c[w0:pk + 1]; lo_i = w0 + int(np.nanargmin(seg))
                vb = np.nanmean(V[max(0, pk - 22):pk - 2, j])
                rows.append(dict(t=t, j=j, pk=pk, 結局=out, td=td,
                    跌10天數=t - pk, 前段漲幅=P / c[lo_i] - 1, 趨勢天數=pk - lo_i,
                    高點爆量=np.nanmax(V[pk - 2:pk + 1, j]) / vb if vb > 0 else np.nan,
                    下跌量比=np.nanmean(V[pk + 1:t + 1, j]) / np.nanmean(V[max(0, pk - 20):pk + 1, j]),
                    高點乖離50=P / MA50[pk, j] - 1, 距MA50=x / MA50[t, j] - 1, MA50斜率=MA50[t, j] / MA50[t - 10, j] - 1,
                    RSI背離=RSI[pk, j] - np.nanmax(RSI[max(0, pk - 60):max(1, pk - 5), j]),
                    最大單日跌=np.nanmin(r1[pk + 1:t + 1, j]), 威廉50=-WR[t, j], 大盤20日=m20[t], 大盤空頭=float(mbear[t])))
        if x <= 0.6 * P or t - pk > 250: P = np.nan
E = pd.DataFrame(rows)
for h in (20, 60):
    r = wb._fwd(h); rnd = np.nanmean(np.where(um, r, np.nan), axis=1); E[f'x{h}'] = r[E.t, E.j] - rnd[E.t]; E[f'r{h}'] = r[E.t, E.j] - 0.0077
E['date'] = d.dates[E.t]; E['結束'] = (E.結局 == '結束').astype(float); E['延續'] = (E.結局 == '延續').astype(float)
OUT = Path('/home/claude/tw-screener/lab/workbench/notes/out_trend_end'); OUT.mkdir(exist_ok=True)
L_ = [f'# 趨勢結束的跡象（奇數，決策點 2005-01～2024-05）\n\n事件 {len(E)} 筆；結局：' + '、'.join(f'{k} {v}（{v / len(E):.0%}）' for k, v in E.結局.value_counts().items()),
      f'\n全部：60 日超額 {E.x60.mean():+.2%}、20 日超額 {E.x20.mean():+.2%}；2005–15 結束率 {E[E.date <= "2015-12-31"].結束.mean():.0%}、2016–24 {E[E.date >= "2016-01-01"].結束.mean():.0%}']
feats = ['跌10天數', '前段漲幅', '趨勢天數', '高點爆量', '下跌量比', '高點乖離50', '距MA50', 'MA50斜率', 'RSI背離', '最大單日跌', '威廉50', '大盤20日']
Q = {}
for f in feats:
    s = E.dropna(subset=[f]); qq = pd.qcut(s[f].rank(method='first'), 5, labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'])
    tb = s.groupby(qq, observed=True).agg(切點=(f, 'median'), 筆數=('結束', 'size'), 結束率=('結束', 'mean'), 延續率=('延續', 'mean'), x20=('x20', 'mean'), x60=('x60', 'mean'),
                                          結束率_0515=('結束', lambda z: z[s.loc[z.index, 'date'] <= '2015-12-31'].mean()), 結束率_1624=('結束', lambda z: z[s.loc[z.index, 'date'] >= '2016-01-01'].mean()))
    Q[f] = tb
    L_.append(f'\n## {f}（Q1 最小 → Q5 最大；切點＝組中位數）\n' + tb.to_markdown(floatfmt='.3f'))
tb = E.groupby('大盤空頭').agg(筆數=('結束', 'size'), 結束率=('結束', 'mean'), 延續率=('延續', 'mean'), x20=('x20', 'mean'), x60=('x60', 'mean'))
L_.append('\n## 大盤在 200 日線下（1＝是）\n' + tb.to_markdown(floatfmt='.3f'))
# 各因子：結束率 Q5−Q1 與 60 日超額 Q5−Q1、Spearman
sm = pd.DataFrame({f: {'結束率 Q5−Q1': Q[f].結束率.iloc[-1] - Q[f].結束率.iloc[0], '60日超額 Q5−Q1': Q[f].x60.iloc[-1] - Q[f].x60.iloc[0],
                       '兩段方向一致': np.sign(Q[f].結束率_0515.iloc[-1] - Q[f].結束率_0515.iloc[0]) == np.sign(Q[f].結束率_1624.iloc[-1] - Q[f].結束率_1624.iloc[0]),
                       'Spearman(因子,結束)': E[[f, '結束']].corr('spearman').iloc[0, 1]} for f in feats}).T
L_.append('\n## 摘要\n' + sm.to_markdown(floatfmt='.3f'))
txt = '\n'.join(L_); print(txt); (OUT / '結果.md').write_text(txt, encoding='utf-8'); E.to_pickle('/home/claude/tw-screener/lab/cache/trend_end.pkl')
# 圖 1：各因子五分位結束率（藍）與 60 日超額（橘）
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 9.5})
fig, ax = plt.subplots(3, 4, figsize=(14, 9)); base = E.結束.mean() * 100
for a, f in zip(ax.flat, feats):
    tb = Q[f]; x = np.arange(5); a.bar(x, tb.結束率 * 100, 0.6, color=BLUE); a.axhline(base, color=GRAY, ls='--', lw=1)
    for xi, v in zip(x, tb.結束率 * 100): a.text(xi, v + 0.8, f'{v:.0f}', ha='center', fontsize=7.5, color=INK)
    b = a.twinx(); b.plot(x, tb.x60 * 100, '-o', color=ORANGE, lw=1.8, ms=4); b.axhline(0, color=ORANGE, lw=.6, alpha=.4); b.tick_params(colors=ORANGE, labelsize=7)
    b.spines[['top']].set_visible(False); b.set_ylim(-8, 8)
    fmtc = (lambda v: f'{v:.0%}') if f not in ('跌10天數', '趨勢天數', '高點爆量', '下跌量比', 'RSI背離', '威廉50') else (lambda v: f'{v:.1f}' if abs(v) < 10 else f'{v:.0f}')
    a.set_xticks(x, [fmtc(v) for v in tb.切點], fontsize=7); a.set_title(f); a.set_ylim(0, max(70, tb.結束率.max() * 110))
fig.suptitle(f'趨勢股從高點跌 10% 那天：各跡象五分位的「結束率」（藍條，%；虛線＝全部 {base:.0f}%）與之後 60 日超額（橘線，右軸 %）', fontsize=11, x=0.01, ha='left', color=INK)
fig.text(0.01, 0.005, '奇數代碼、決策點 2005-01～2024-05。結束＝120 日內先跌到高點 −25%；延續＝先再創新高。x 軸標籤＝該組中位數（由小到大）。', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.02, 1, 0.95)); fig.savefig(OUT / '圖1_跡象五分位.png', dpi=140); plt.close(fig)
# 圖 2：事後對齊高點的平均路徑（只描述，事後才知結局）
Vr = pd.DataFrame(V).div(pd.DataFrame(V).rolling(20, min_periods=15).mean().shift(1)).to_numpy()
K = np.arange(-40, 41); paths = {}
for oc in ('結束', '延續'):
    S_ = E[E.結局 == oc]; M = {'價格（高點＝100）': [], '量比（÷前 20 日均量）': [], 'RSI14': [], '距 MA50（%）': []}
    for pk, j in zip(S_.pk, S_.j):
        ix = pk + K
        if ix[0] < 0 or ix[-1] >= T: continue
        M['價格（高點＝100）'].append(C[ix, j] / C[pk, j] * 100); M['量比（÷前 20 日均量）'].append(Vr[ix, j]); M['RSI14'].append(RSI[ix, j]); M['距 MA50（%）'].append((C[ix, j] / MA50[ix, j] - 1) * 100)
    paths[oc] = {k: np.nanmedian(np.array(v), axis=0) for k, v in M.items()}
fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
for a, k in zip(ax, paths['結束']):
    a.plot(K, paths['結束'][k], color=ORANGE, lw=2, label='結束'); a.plot(K, paths['延續'][k], color=BLUE, lw=2, label='延續')
    a.axvline(0, color=GRAY, ls='--', lw=1); a.set_title(k); a.grid(color='#eeeeee', lw=.6); a.set_xlabel('距高點天數')
ax[0].legend(frameon=False)
fig.suptitle('事後對齊高點：「結束」與「延續」兩組的中位數路徑（結局要事後才知道，只用來找線索）', fontsize=11, x=0.01, ha='left', color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(OUT / '圖2_高點前後路徑.png', dpi=140); plt.close(fig)
