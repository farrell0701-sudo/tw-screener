# 觀察（觀察期，奇數代碼，事件日 2005-01～2024-08）：承 pullback_types.py 的「回測後再創高」事件
# 各項獨立分析：①整理天數 ②整理期量縮 ③整理期波動收斂 ④事件前 20 日大盤漲跌（當時已知）⑤持有 60 日期間大盤漲跌（同期，事後才知，只描述）
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C = d.C
OUT = __import__('pathlib').Path('/home/claude/tw-screener/lab/workbench/notes/out_consolidation'); OUT.mkdir(exist_ok=True)
E = pd.read_pickle('/home/claude/tw-screener/lab/cache/pullback_types.pkl')
# 波動收斂：整理期日報酬標準差 ÷ H 前 20 日日報酬標準差
R = np.full_like(C, np.nan); R[1:] = C[1:] / C[:-1] - 1
hd = (E.t - E.total).to_numpy()
def vc(t, h, j):
    a = R[h + 1:t, j]; b = R[max(0, h - 19):h + 1, j]
    return np.nanstd(a) / np.nanstd(b) if (np.isfinite(a).sum() >= 3 and np.isfinite(b).sum() >= 10) else np.nan
E['vc'] = [vc(t, h, j) for t, h, j in zip(E.t, hd, E.j)]
tr = d.taiex_tr
E['mkt_pre'] = tr[E.t] / tr[E.t - 20] - 1
mh = np.full(len(tr), np.nan); mh[:-61] = tr[61:] / tr[1:-60] - 1; E['mkt_hold'] = mh[E.t]
P = E[E.depth >= 0.03].copy(); K = E[E.depth < 0.03].copy()
def summ(g):
    mon = g.groupby(g.date.dt.to_period('M')).x60.mean(); t = mon.mean() / (mon.std() / np.sqrt(len(mon))) if len(mon) > 2 else np.nan
    return pd.Series({'筆數': len(g), '60日淨': g.r60.mean(), '60日超額': g.x60.mean(), 't': t, '60日中位': g.r60.median(),
                      '跌>20%': (g.r60 <= -0.2).mean(), '漲>30%': (g.r60 >= 0.3).mean(),
                      '2005–15': g[g.date <= '2015-12-31'].x60.mean(), '2016–24': g[g.date >= '2016-01-01'].x60.mean()})
def fmt(df):
    f = df.copy()
    for c in f.columns:
        if c == '筆數': f[c] = f[c].astype(int)
        elif c == 't': f[c] = f[c].map(lambda x: f'{x:.1f}')
        else: f[c] = f[c].map(lambda x: f'{x:+.2%}' if c not in ('跌>20%', '漲>30%') else f'{x:.1%}')
    return f.to_markdown()
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 9, 'axes.titlesize': 10})
def chart(tabs, title, fn, note=''):
    """tabs: {系列名: summ 表}；左：60 日超額（條＋t），右：跌>20%／漲>30%"""
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); cols = [BLUE, GRAY]
    first = list(tabs.values())[0]; x = np.arange(len(first)); w = 0.8 / len(tabs)
    for k, (nm, tb) in enumerate(tabs.items()):
        tb = tb.reindex(first.index); xs = x + (k - (len(tabs) - 1) / 2) * w
        ax[0].bar(xs, tb['60日超額'] * 100, w * 0.92, color=cols[k], label=nm)
        for xi, v, tt, n in zip(xs, tb['60日超額'] * 100, tb['t'], tb['筆數']):
            if np.isfinite(v): ax[0].text(xi, v + (0.15 if v >= 0 else -0.15), f'{v:+.1f}\nt{tt:.1f}', ha='center', va='bottom' if v >= 0 else 'top', fontsize=7, color=INK)
        if k == 0:
            ax[1].plot(x, tb['跌>20%'] * 100, '-o', color=ORANGE, lw=2, ms=5, label='跌 > 20%')
            ax[1].plot(x, tb['漲>30%'] * 100, '-o', color=BLUE, lw=2, ms=5, label='漲 > 30%')
            for xi, a, b in zip(x, tb['跌>20%'] * 100, tb['漲>30%'] * 100):
                ax[1].text(xi + 0.12, a + 0.8, f'{a:.0f}', ha='center', fontsize=7, color=ORANGE); ax[1].text(xi - 0.12, b + 0.8, f'{b:.0f}', ha='center', fontsize=7, color=BLUE)
    lab = [f'{i}\n({int(n):,})' for i, n in zip(first.index.astype(str), first['筆數'])]
    for a in ax: a.set_xticks(x, lab, fontsize=8); a.grid(axis='y', color='#eeeeee', lw=.8); a.set_axisbelow(True)
    lo, hi = ax[0].get_ylim(); ax[0].set_ylim(min(lo, 0) * 1.25, hi * 1.55); ax[0].axhline(0, color=INK2, lw=.8); ax[0].set_title('60 日超額（%，減同日股池平均）'); ax[1].set_title(f'60 日尾部比例（%，{list(tabs)[0]}）')
    ax[0].legend(frameon=False, fontsize=8, loc='upper left'); ax[1].legend(frameon=False, fontsize=8)
    ax[1].set_ylim(0, max(25, ax[1].get_ylim()[1]))
    fig.suptitle(title, fontsize=11, x=0.01, ha='left', color=INK)
    fig.text(0.01, 0.005, '奇數代碼、事件日 2005-01～2024-08；回測後第一次收盤創 H，隔日開盤進場、扣成本 0.77%。括號內為筆數。' + note, fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95)); fig.savefig(OUT / fn, dpi=150); plt.close(fig)
out = []
def run(nm, col, bins, labels, title, fn, ctrl=False, note='', P_=None):
    P_ = P if P_ is None else P_
    tb = P_.groupby(pd.cut(P_[col], bins, labels=labels), observed=True).apply(summ)
    tabs = {'回測後再創高': tb}
    if ctrl: tabs['連續創高（對照）'] = K.groupby(pd.cut(K[col], bins, labels=labels), observed=True).apply(summ)
    chart(tabs, title, fn, note)
    out.append(f'\n### {nm}\n' + fmt(tb) + (f'\n\n連續創高（對照）\n' + fmt(tabs['連續創高（對照）']) if ctrl else ''))
run('① 整理天數（H→再創高）', 'total', [0, 5, 10, 20, 40, 120], ['≤5 日', '6–10', '11–20', '21–40', '41–120'], '① 整理天數：整理越久，之後越好、大跌越少', '圖1_整理天數.png')
run('①b 整理天數，只看回測深度 < 15%（排除深度干擾）', 'total', [0, 5, 10, 20, 40, 120], ['≤5 日', '6–10', '11–20', '21–40', '41–120'],
    '①b 整理天數（只看回測 < 15%）', '圖1b_整理天數_淺回測.png', P_=P[P.depth < 0.15], note='只含回測深度 3%～15%。')
qv = P.vr.quantile([.2, .4, .6, .8]).to_list(); qc = P.vc.quantile([.2, .4, .6, .8]).to_list()
run('② 整理期量縮（整理期均量 ÷ H 前 10 日均量）', 'vr', [0] + qv + [np.inf], [f'Q{i}' for i in range(1, 6)], f'② 整理期量縮（Q1 量縮最多，五分位切點 {", ".join(f"{q:.2f}" for q in qv)}）', '圖2_量縮.png')
run('③ 整理期波動收斂（整理期日報酬標準差 ÷ H 前 20 日）', 'vc', [0] + qc + [np.inf], [f'Q{i}' for i in range(1, 6)], f'③ 整理期波動收斂（Q1 收斂最多，切點 {", ".join(f"{q:.2f}" for q in qc)}）', '圖3_波動收斂.png')
mb = [-1, -0.05, -0.02, 0.02, 0.05, 1]; ml = ['< −5%', '−5～−2%', '−2～+2%', '+2～+5%', '> +5%']
run('④ 事件前 20 日大盤漲跌（報酬指數；當時已知）', 'mkt_pre', mb, ml, '④ 事件前 20 日大盤漲跌（當時已知，可用）', '圖4_大盤事件前20日.png', ctrl=True)
hb = [-1, -0.10, -0.03, 0.03, 0.10, 1]; hl = ['< −10%', '−10～−3%', '−3～+3%', '+3～+10%', '> +10%']
run('⑤ 持有 60 日期間大盤漲跌（同期；事後才知，只描述）', 'mkt_hold', hb, hl, '⑤ 持有期間大盤漲跌（同期、事後才知，不能當進場條件）', '圖5_大盤持有期.png', ctrl=True)
# 交互（附帶）：整理天數 × 事件前大盤
P['長整理'] = np.where(P.total > 20, '整理 >20 日', '整理 ≤20 日'); P['大盤前20'] = np.where(P.mkt_pre > 0, '大盤前 20 日漲', '大盤前 20 日跌')
out.append('\n### 附：整理天數 × 事件前大盤\n' + fmt(P.groupby(['長整理', '大盤前20']).apply(summ)))
# 相關：各變數之間（判斷是否同一件事）
out.append('\n### 變數間 Spearman 相關\n' + P[['total', 'depth', 'vr', 'vc', 'mkt_pre', 'x60']].corr('spearman').round(2).to_markdown())
txt = '\n'.join(out); print(txt); (OUT / '結果.md').write_text(txt, encoding='utf-8')
