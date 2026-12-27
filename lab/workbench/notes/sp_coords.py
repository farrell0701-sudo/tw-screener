# 觀察 O-176（奇數）：SP 選股訊號落在二維座標（價差％ × ATR％，M-476 固定切點）的哪些位置，並作圖（使用者提問；版面同 O-053）
# 事前寫定：
#   名單＝L-311 規則（全部 U 內排名：驚喜、營收＋毛利÷市值 各 >0.67；近高＝離 250 日收盤高 ≤5%），每月 a 日收盤、只看奇數；對照＝同日股池 U（奇數）、X1 主候選（自己的換股日）
#   座標＝(EMA12−EMA200)÷EMA200、20 日 ATR％，皆為訊號日收盤；階梯＝M-476 五格；降權點＝5～10% V1、30～50% V4
#   報酬＝隔日開盤進、50 日後開盤出，減同日股池（奇數 U）平均；左尾＝扣 0.77% 後 ≤−20%；漲停鎖死等買不到者剔除；格內 <30 筆不顯示
#   拆解（同 O-073）：組合超額 ＝ 落點（同期股池在同一格的平均超額，依名單落點加權）＋ 格內增量；股池格平均分兩期算
#   「不只是落在好格子」＝格內增量 90% 下緣 >0（年區塊）且兩期皆 >0
#   資料：奇數、訊號 2007-01～2024-09（報酬在 2024-11-24 以前）、排除 2013～2014 訊號月；保留集未看
import sys, warnings; warnings.filterwarnings('ignore')
from pathlib import Path
s = Path(__file__).with_name('rev_sp_decompose.py').read_text(encoding='utf-8'); exec(s[:s.index('def res(a, b)')])
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'exp')); import engine, full
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib.colors import LinearSegmentedColormap
W0 = wb._d(); C = pd.DataFrame(np.asarray(W0.C, float)); e12, e200 = (C.ewm(span=k, adjust=False).mean().to_numpy() for k in (12, 200)); SPR = np.where(C.expanding().count().to_numpy() >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(f_('atrp', n=20), float) * 100
SBd, ABd = [-10, 0, 5, 10, 20, 30, 50], [1.80, 2.50, 3.24, 4.26]; SL = ['<−10', '−10～0', '0～5', '5～10', '10～20', '20～30', '30～50', '50+']; AL = ['V1\n<1.8', 'V2\n1.8～2.5', 'V3\n2.5～3.2', 'V4\n3.2～4.3', 'V5\n>4.3']; STAIR = {(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)}; DOT = {(3, 0), (6, 3)}
S_ = FT['年增驚喜']; xd = full.FullSim(engine.load_spec('x_dh5'), X.B); LAST = int(dt.searchsorted(pd.Timestamp('2024-11-24'), side='right')); o = []; rg = np.random.default_rng(176)
def add(tag, a, j, pool):
    b = X.V[a + 1, j] & (X.OA[a + 1, j] > 0) & ~X.LU[a + 1, j] & ~X.OS[a + 1, j]; j = j[b]; z = op(a + 51, j) / op(a + 1, j) - 1; o.append(pd.DataFrame(dict(g=tag, t=a, y=dt[a].year, j=j, e=z - pool, r=z - .0077, sp=SPR[a, j], at=AP[a, j], dh=DH[a, j])))
def pl(a): j = np.nonzero(U[a] & odd)[0]; b = X.V[a + 1, j] & (X.OA[a + 1, j] > 0) & ~X.LU[a + 1, j] & ~X.OS[a + 1, j]; return j, np.nanmean(op(a + 51, j[b]) / op(a + 1, j[b]) - 1)
for i in allm:
    a = A2[i]
    if dt[a].year < 2007 or dt[a].year in (2013, 2014) or a + 51 >= LAST: continue
    j = np.nonzero(U[a] & np.isfinite(y1[i]))[0]; k = max([q for q in range(len(qi)) if dls[q] <= dt[a]], default=-1); mv = S12[i, j] / np.exp(LS[i, j]); gp = rk(GP[k, j] / mv) if k >= 0 else np.full(len(j), np.nan); m = (rk(rk(LS[i, j]) + gp) > .67) & (rk(S_[i, j]) > .67); u, p = pl(a)
    add('股池', a, u, p); add('SP 全部', a, j[m & odd[j]], p); add('SP 近高（L-311）', a, j[m & odd[j] & (DH[a, j] >= -.05)], p)
for t in xd.rd:
    if dt[t].year < 2007 or dt[t].year in (2013, 2014) or t + 51 >= LAST: continue
    c = xd.lists(t); add('X1 主候選', t, c[odd[c]], pl(t)[1])
Q = pd.concat(o, ignore_index=True); miss = Q.groupby('g').apply(lambda q: (~np.isfinite(q.sp) | ~np.isfinite(q['at'])).mean()); Q = Q[np.isfinite(Q.sp) & np.isfinite(Q['at'])].copy(); Q['si'], Q['ai'] = np.digitize(Q.sp, SBd), np.digitize(Q['at'], ABd); Q['pos'] = [('階梯' if (a, b) in STAIR else '降權點' if (a, b) in DOT else '其他') for a, b in zip(Q.si, Q.ai)]; Q['late'] = Q.y >= 2016
G = ['SP 全部', 'SP 近高（L-311）', 'X1 主候選', '股池']; P = lambda v, k=1: f'{v * 100:+.{k}f}'; print('缺座標比例', miss.round(3).to_dict())
def bs(v, y): z = pd.DataFrame(dict(v=np.asarray(v, float), y=np.asarray(y))).dropna(); M = z.groupby('y').v.agg(['sum', 'size']).to_numpy(); w = np.array([M[ix].sum(0) for ix in rg.integers(0, len(M), (4000, len(M)))]); w = w[:, 0] / w[:, 1]; return f'{P(z.v.mean())}（{P(np.percentile(w, 5))}～{P(np.percentile(w, 95))}；{P(z.v[z.y <= 2015].mean())}／{P(z.v[z.y > 2015].mean())}）'
cell = Q[Q.g == '股池'].groupby(['late', 'si', 'ai']).agg(loc=('e', 'mean'), tl=('r', lambda v: (v <= -.2).mean())).reset_index(); Q = Q.merge(cell, on=['late', 'si', 'ai'], how='left'); Q['inn'] = Q.e - Q['loc']; H = {}
for g in G:
    q = Q[Q.g == g]; n = q.pivot_table(index='si', columns='ai', values='t', aggfunc='size').reindex(index=range(8), columns=range(5)).fillna(0); m = q.pivot_table(index='si', columns='ai', values='e', aggfunc='mean').reindex(index=range(8), columns=range(5)); H[g] = (n / len(q) * 100, m.where(n >= 30) * 100, n); lt = q.assign(l=(q.r <= -.2) * 1.).pivot_table(index='si', columns='ai', values='l', aggfunc='mean').reindex(index=range(8), columns=range(5)).where(n >= 30) * 100
    print(f'\n═══ {g}：{len(q)} 筆、每月 {len(q) / q.t.nunique():.0f} 檔；中位 價差 {q.sp.median():+.1f}%、ATR {q["at"].median():.2f}%；V1～V5 占比 ' + '／'.join(f'{(q.ai == k).mean():.0%}' for k in range(5)) + '；價差由低到高 ' + '／'.join(f'{(q.si == k).mean():.0%}' for k in range(8)))
    print(f'  兩期中位 價差 {q.sp[~q.late].median():+.1f}／{q.sp[q.late].median():+.1f}、ATR {q["at"][~q.late].median():.2f}／{q["at"][q.late].median():.2f}；階梯占比 {(q.pos[~q.late] == "階梯").mean():.0%}／{(q.pos[q.late] == "階梯").mean():.0%}')
    for z in ('階梯', '降權點', '其他'): w = q[q.pos == z]; print(f'  {z}：占 {len(w) / len(q):.0%}（{len(w)} 筆）50 日贏股池 {bs(w.e, w.y)}、左尾 {(w.r <= -.2).mean():.1%}、右尾 {(w.r >= .3).mean():.1%}')
    if g != '股池': print(f'  拆解：總 {bs(q.e, q.y)} ＝ 落點 {bs(q["loc"], q.y)} ＋ 格內 {bs(q.inn, q.y)}；左尾 {(q.r <= -.2).mean():.1%} vs 同落點股池 {q.tl.mean():.1%}')
    print('  占比%\n' + H[g][0].round(0).astype(int).iloc[::-1].set_axis([SL[k] for k in range(7, -1, -1)]).to_string(header=['V1', 'V2', 'V3', 'V4', 'V5'])); print('  50 日贏股池%（≥30 筆）\n' + H[g][1].round(1).iloc[::-1].set_axis([SL[k] for k in range(7, -1, -1)]).to_string(header=['V1', 'V2', 'V3', 'V4', 'V5'])); print('  左尾%\n' + lt.round(0).iloc[::-1].set_axis([SL[k] for k in range(7, -1, -1)]).to_string(header=['V1', 'V2', 'V3', 'V4', 'V5']))
Q.to_pickle('/tmp/o176.pkl')
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 11}); INK, INK2 = '#222222', '#666666'
seq = LinearSegmentedColormap.from_list('s', ['#f7f9fc', '#9ec5f4', '#2a78d6', '#0d366b']); div = LinearSegmentedColormap.from_list('d', ['#c8501a', '#f3b596', '#f3f3f3', '#8fbcf0', '#1c5cab']); div.set_bad('#ffffff')
fig, ax = plt.subplots(2, 4, figsize=(20, 11.5)); top = max(H[g][0].to_numpy().max() for g in G)
for k, g in enumerate(G):
    for r_, (M, cm, lo, hi) in enumerate(((H[g][0], seq, 0, top), (H[g][1], div, -10, 10))):
        a = ax[r_, k]; V = M.to_numpy(float); a.imshow(np.ma.masked_invalid(V), cmap=cm, vmin=lo, vmax=hi, origin='lower', aspect='auto')
        for (y_, x_), v in np.ndenumerate(V):
            if np.isfinite(v) and (r_ or v >= .5): f = (v - lo) / (hi - lo); a.text(x_, y_, f'{v:+.1f}' if r_ else f'{v:.0f}', ha='center', va='center', fontsize=12, color='white' if (f > .52 if r_ == 0 else abs(f - .5) > .36) else INK)
        [a.add_patch(plt.Rectangle((q_ - .5, p_ - .5), 1, 1, fill=False, ec=INK, lw=2.2)) for p_, q_ in STAIR]; a.set_xticks(range(5), AL, fontsize=9.5); a.set_yticks(range(8), SL if k == 0 else [''] * 8); a.tick_params(length=0); [sp_.set_visible(False) for sp_ in a.spines.values()]
        a.set_title((f'{g}\n' if r_ == 0 else '') + ('落點占比（%）' if r_ == 0 else '之後 50 日贏股池（%）'), fontsize=13 if r_ == 0 else 12)
        if k == 0: a.set_ylabel('價差％（EMA12 比 EMA200 高多少）')
        if r_: a.set_xlabel('每日波動（ATR％）')
fig.suptitle('SP 訊號落在二維座標的哪裡？｜奇數代碼、2007-01～2024-09（不含 2013～2014）｜黑框＝階梯', fontsize=16, x=.01, ha='left', color=INK)
fig.text(.01, .008, '50 日＝訊號隔日開盤買、50 個交易日後開盤賣，減同日股池平均，未扣成本；不到 30 筆的格子留白。上排各圖共用同一色階。股池那張的報酬是各格股票自己和整體平均的差。', fontsize=10.5, color=INK2)
fig.tight_layout(rect=(0, .025, 1, .955)); (Path(__file__).parent / 'out_send').mkdir(exist_ok=True); fig.savefig(Path(__file__).parent / 'out_send' / 'fig_SP二維座標落點.png', dpi=110)
