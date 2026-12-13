# 觀察（觀察期，奇數代碼，每 5 個交易日 2005-01～2024-08）：價差 8 段 × 波動 5 段座標系的移動
# 兩種座標：A 固定切點；B 每日全市場排名（價差八等分、波動五等分）
# 三種流向：真實、打亂對照（每檔日報酬隨機排列重建價格）、零報酬推演（假設未來 {STEP} 日價格不動的機械漂移）
# 波動統一用收盤口徑：20 日平均 |日報酬|（真實與對照同一算法）
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
um = wb._mask(wb.universe(min_amt_q=0.2)); odd = d.parity == 1; C = d.C
STEP = int(sys.argv[1]) if len(sys.argv) > 1 else 5; SUF = '' if STEP == 5 else f'_{STEP}日'; a12, a200 = 2 / 13, 2 / 201
def build(Cx):
    df = pd.DataFrame(Cx); cnt = df.expanding().count().to_numpy()
    e12 = df.ewm(span=12, adjust=False).mean().to_numpy(); e200 = df.ewm(span=200, adjust=False).mean().to_numpy()
    r = np.full_like(Cx, np.nan); r[1:] = Cx[1:] / Cx[:-1] - 1
    ar = pd.DataFrame(np.abs(r)); vol = ar.rolling(20, min_periods=16).mean().to_numpy() * 100
    s15 = ar.rolling(15, min_periods=12).sum().to_numpy()             # 零報酬推演：最近 15 日 |r| 合計 ÷ 20
    sp = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan)
    p = pd.DataFrame(Cx).ffill().to_numpy(); k = STEP
    e12p = p + (e12 - p) * (1 - a12) ** k; e200p = p + (e200 - p) * (1 - a200) ** k
    spP = np.where(cnt >= 200, (e12p - e200p) / e200p * 100, np.nan); volP = s15 / 20 * 100
    return sp, vol, spP, volP
sp, vol, spP, volP = build(C)
# 打亂對照：只對奇數代碼，每檔有效日報酬隨機排列
rng = np.random.default_rng(20261213); Cs = np.full_like(C, np.nan)
R1 = np.full_like(C, np.nan); R1[1:] = C[1:] / C[:-1] - 1
for j in np.nonzero(odd)[0]:
    ok = np.isfinite(C[:, j])
    if ok.sum() < 260: continue
    ii = np.nonzero(ok)[0]; r = R1[ii[1:], j]; r = np.where(np.isfinite(r), r, 0); rng.shuffle(r)
    Cs[ii, j] = C[ii[0], j] * np.r_[1, np.cumprod(1 + r)]
spS, volS, _, _ = build(Cs)
idx = np.array(wb._sample_idx('2005-01-01', '2024-08-31', 'D'))[::STEP]
idx = idx[(idx >= STEP + 5) & (idx < T - 61 - STEP)]
m0 = um[idx] & odd[None, :] & np.isfinite(sp[idx]) & np.isfinite(vol[idx])
SPC = [-10, 0, 5, 10, 20, 30, 50]; VC = np.nanquantile(vol[idx][m0], [.2, .4, .6, .8]); print('波動固定切點（20 日平均 |日報酬| %）：', np.round(VC, 2))
def binsA(s, v): return np.digitize(s, SPC), np.digitize(v, VC)
def binsB(s, v, mask):
    out_s = np.full(s.shape, -1); out_v = np.full(s.shape, -1)
    for i in range(s.shape[0]):
        m = mask[i] & np.isfinite(s[i]) & np.isfinite(v[i])
        if m.sum() < 50: continue
        out_s[i, m] = np.minimum((pd.Series(s[i, m]).rank(pct=True).to_numpy() * 8).astype(int), 7)
        out_v[i, m] = np.minimum((pd.Series(v[i, m]).rank(pct=True).to_numpy() * 5).astype(int), 4)
    return out_s, out_v
# 全市場排名用全部股池股票（不限奇數）計算，統計只看奇數
base = um[idx] & np.isfinite(sp[idx]) & np.isfinite(vol[idx])
def flows(s0, v0, s1, v1, valid):
    rows = []
    for p in range(8):
        for w in range(5):
            m = valid & (s0 == p) & (v0 == w)
            if m.sum() < 30: rows.append((p, w, np.nan, np.nan, m.sum(), np.nan)); continue
            dp = (s1 - s0)[m]; dw = (v1 - v0)[m]; rows.append((p, w, dp.mean(), dw.mean(), m.sum(), (dp == 0).__and__(dw == 0).mean()))
    return pd.DataFrame(rows, columns=['p', 'w', 'dp', 'dw', 'n', '不動'])
nxt = idx + STEP
res = {}
# A：固定切點
sA0, vA0 = binsA(sp[idx], vol[idx]); sA1, vA1 = binsA(sp[nxt], vol[nxt]); sAP, vAP = binsA(spP[idx], volP[idx])
okA = m0 & np.isfinite(sp[nxt]) & np.isfinite(vol[nxt])
res['A 真實'] = flows(sA0, vA0, sA1, vA1, okA); res['A 零報酬推演'] = flows(sA0, vA0, sAP, vAP, okA & np.isfinite(spP[idx]))
mS = um[idx] & odd[None, :] & np.isfinite(spS[idx]) & np.isfinite(volS[idx]) & np.isfinite(spS[nxt]) & np.isfinite(volS[nxt])
sS0, vS0 = binsA(spS[idx], volS[idx]); sS1, vS1 = binsA(spS[nxt], volS[nxt]); res['A 打亂對照'] = flows(sS0, vS0, sS1, vS1, mS)
# B：每日排名
sB0, vB0 = binsB(sp[idx], vol[idx], base); sB1, vB1 = binsB(sp[nxt], vol[nxt], um[nxt] & np.isfinite(sp[nxt]) & np.isfinite(vol[nxt]))
sBP, vBP = binsB(spP[idx], volP[idx], base & np.isfinite(spP[idx]))
okB = m0 & (sB0 >= 0) & (sB1 >= 0)
res['B 真實'] = flows(sB0, vB0, sB1, vB1, okB); res['B 零報酬推演'] = flows(sB0, vB0, sBP, vBP, okB & (sBP >= 0))
bS = um[idx] & odd[None, :] & np.isfinite(spS[idx]) & np.isfinite(volS[idx])
sSB0, vSB0 = binsB(spS[idx], volS[idx], bS); sSB1, vSB1 = binsB(spS[nxt], volS[nxt], um[nxt] & odd[None, :] & np.isfinite(spS[nxt]) & np.isfinite(volS[nxt]))
res['B 打亂對照'] = flows(sSB0, vSB0, sSB1, vSB1, bS & (sSB0 >= 0) & (sSB1 >= 0))
# 未來報酬、最高漲幅
f20, f60 = wb._fwd(20), wb._fwd(60); O1 = np.full((T, N), np.nan); O1[:-1] = d.O[1:]
Cf = pd.DataFrame(C).ffill().to_numpy()
hi60 = pd.DataFrame(Cf[::-1]).rolling(60, min_periods=1).max().to_numpy()[::-1]          # t..t+59 最高收盤
MFE = np.full((T, N), np.nan); MFE[:-61] = hi60[1:-60] / O1[:-61] - 1                   # 進場（t+1 開盤）後 60 日內最高收盤漲幅（含 t+1）
def arrivals(s0, v0, sp_, vv_, ok, label):
    prv = idx - STEP; s_1, v_1 = (binsA(sp[prv], vol[prv]) if label == 'A' else binsB(sp[prv], vol[prv], um[prv] & np.isfinite(sp[prv]) & np.isfinite(vol[prv])))
    rows = []
    ii, jj = np.nonzero(ok & (s_1 >= 0) if label == 'B' else ok & np.isfinite(sp[prv]) & np.isfinite(vol[prv]))
    for i, j in zip(ii, jj):
        t = idx[i]; rows.append((t, j, s0[i, j], v0[i, j], int(np.sign(s0[i, j] - s_1[i, j])), int(np.sign(v0[i, j] - v_1[i, j])),
                                 int(np.sign(sp_[i, j] - s0[i, j])), int(np.sign(vv_[i, j] - v0[i, j])), f20[t, j] - 0.0077, f60[t, j] - 0.0077, MFE[t, j]))
    return pd.DataFrame(rows, columns=['t', 'j', 'p', 'w', '來p', '來w', '去p', '去w', 'r20', 'r60', 'mfe'])
EA = arrivals(sA0, vA0, sA1, vA1, okA, 'A'); EB = arrivals(sB0, vB0, sB1, vB1, okB, 'B')
EA['date'] = d.dates[EA.t]; EB['date'] = d.dates[EB.t]
STAIR = [(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)]
EA['階梯'] = [(p, w) in STAIR for p, w in zip(EA.p, EA.w)]
DIR = {(1, 0): '↑ 價差變大', (-1, 0): '↓ 價差變小', (0, -1): '← 波動變小', (0, 1): '→ 波動變大', (0, 0): '· 不動',
       (1, -1): '↖ 價差大＋波動小', (1, 1): '↗ 價差大＋波動大', (-1, -1): '↙ 價差小＋波動小', (-1, 1): '↘ 價差小＋波動大'}
agg = lambda g: pd.Series({'筆數': len(g), '20日淨': g.r20.mean(), '60日淨': g.r60.mean(), '60日中位': g.r60.median(), '60日淨勝率': (g.r60 > 0).mean(),
                           '60日跌>20%': (g.r60 <= -0.2).mean(), '60日內最高漲幅中位': g.mfe.median(), '最高漲幅≥20%比例': (g.mfe >= 0.2).mean(),
                           '2005–15 60日': g[g.date <= '2015-12-31'].r60.mean(), '2016–24 60日': g[g.date >= '2016-01-01'].r60.mean()})
S = EA[EA.階梯].copy(); S['來路'] = [DIR[(a, b)] for a, b in zip(S.來p, S.來w)]
L_ = [f'# 價差 × 波動 座標系的移動（奇數、每 {STEP} 日取樣 2005-01～2024-08；波動＝20 日平均 |日報酬|，固定切點 ' + '、'.join(f'{v:.2f}%' for v in VC) + '）\n',
      f'## 階梯（A 固定切點）依來路（前 {STEP} 日從哪個方向進到現在這格）\n' + S.groupby('來路').apply(agg).sort_values('筆數', ascending=False).to_markdown(floatfmt='.3f'),
      '\n## 非階梯（價差 10～50%）依來路（對照）\n' + EA[~EA.階梯 & EA.p.between(4, 6)].assign(來路=lambda x: [DIR[(a, b)] for a, b in zip(x.來p, x.來w)]).groupby('來路').apply(agg).sort_values('筆數', ascending=False)[['筆數', '60日淨', '60日淨勝率', '60日跌>20%', '60日內最高漲幅中位']].to_markdown(floatfmt='.3f')]
# 記憶：前一步方向 vs 下一步方向（A，全部格子）——比較「同一格」條件下
EA['來'] = list(zip(EA.來p, EA.來w)); EA['去'] = list(zip(EA.去p, EA.去w))
mem = []
for (a, b) in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
    g = EA[EA.來 == (a, b)]; same = (np.array(list(g.去)) == np.array([a, b])).all(axis=1).mean()
    # 同格基準：同一格所有樣本下一步也是這方向的比例（以格子加權）
    basep = EA.groupby(['p', 'w']).apply(lambda h: (np.array(list(h.去)) == np.array([a, b])).all(axis=1).mean())
    exp = g.groupby(['p', 'w']).size().mul(basep.reindex(g.groupby(['p', 'w']).size().index)).sum() / len(g)
    mem.append((DIR[(a, b)], len(g), same, exp))
L_.append('\n## 記憶檢查（A）：前一步方向 → 下一步同方向的比例 vs 只看所在格子的預期\n' + pd.DataFrame(mem, columns=['前一步', '筆數', '下一步同方向', '只看格子的預期']).to_markdown(floatfmt='.3f', index=False))
# B 座標下的 60 日淨報酬地圖
hb = EB.pivot_table(index='p', columns='w', values='r60', aggfunc='mean'); hbn = EB.pivot_table(index='p', columns='w', values='r60', aggfunc='size')
L_.append('\n## B（每日排名）座標：60 日淨報酬（列＝價差八分位 0 最低，欄＝波動五分位 0 最低）\n' + hb.to_markdown(floatfmt='.3f') + '\n\n筆數\n' + hbn.to_markdown())
txt = '\n'.join(L_); print(txt); open(f'out_tld6/結果_座標移動{SUF}.md', 'w').write(txt)
pd.to_pickle({'res': res, 'EA': EA, 'EB': EB, 'VC': VC}, f'/home/claude/tw-screener/lab/cache/grid_flow{SUF}.pkl')
# 圖 1：流向圖 2×3
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 8.5, 'axes.titlesize': 10})
fig, ax = plt.subplots(2, 3, figsize=(15, 9.5))
SL = ['< −10%', '−10～0', '0～5', '5～10', '10～20', '20～30', '30～50', '50%+']; SLB = [f'P{i + 1}' for i in range(8)]
for r_, ver in enumerate(['A', 'B']):
    for c_, kind in enumerate(['真實', '打亂對照', '零報酬推演']):
        a = ax[r_, c_]; F = res[f'{ver} {kind}']; m = F.n >= 30
        a.quiver(F.w[m], F.p[m], F.dw[m], F.dp[m], F.n[m], cmap='Blues', angles='xy', scale_units='xy', scale=1, width=.006, clim=(0, F.n.quantile(.9)))
        if ver == 'A':
            for (p, w) in STAIR: a.add_patch(plt.Rectangle((w - .5, p - .5), 1, 1, fill=False, ec='#e0393e', lw=1.4))
        a.set_xlim(-.6, 4.6); a.set_ylim(-.6, 7.6); a.set_xticks(range(5), [f'V{i + 1}' for i in range(5)]); a.set_yticks(range(8), SL if ver == 'A' else SLB, fontsize=7.5)
        a.grid(color='#eeeeee', lw=.6); a.set_title(f'{"A 固定切點" if ver == "A" else "B 每日全市場排名"}｜{kind}')
        if c_ == 0: a.set_ylabel('價差（上＝大）')
        if r_ == 1: a.set_xlabel('波動（右＝大）')
fig.suptitle(f'座標系流向：每格箭頭＝{STEP} 日後平均移動（格數），顏色越深＝樣本越多｜紅框＝階梯｜奇數代碼、每 {STEP} 日取樣 2005-01～2024-08', fontsize=11, x=0.01, ha='left', color=INK)
fig.text(0.01, 0.005, f'打亂對照＝每檔日報酬隨機排列重建價格（指標機制造成的移動）；零報酬推演＝假設未來 {STEP} 日價格不動，EMA 與波動窗口自己造成的移動。真實 − 對照＝市場資訊。', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.02, 1, 0.95)); fig.savefig(f'out_tld6/圖10_座標流向{SUF}.png', dpi=130)
# 圖 2：階梯依來路
G = S.groupby('來路').apply(agg); order = ['← 波動變小', '↖ 價差大＋波動小', '↑ 價差變大', '· 不動', '↙ 價差小＋波動小', '↓ 價差變小', '↗ 價差大＋波動大', '→ 波動變大', '↘ 價差小＋波動大']
G = G.reindex([o for o in order if o in G.index])
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6)); y = np.arange(len(G))
for a, (col, ttl, mul, fm) in zip(ax, [('60日淨', '60 日淨報酬（%）', 100, '{:+.1f}'), ('60日淨勝率', '60 日淨勝率（%）', 100, '{:.0f}'), ('60日內最高漲幅中位', '60 日內最高漲幅中位（%）', 100, '{:.1f}')]):
    v = G[col] * mul; a.barh(y, v, color=[BLUE if '波動小' in i or '波動變小' in i else (ORANGE if '波動大' in i or '波動變大' in i else GRAY) for i in G.index])
    for yi, vi, n in zip(y, v, G.筆數): a.text(vi, yi, ' ' + fm.format(vi) + (f'（{int(n)}）' if col == '60日淨' else ''), va='center', fontsize=7.5, color=INK)
    a.set_yticks(y, G.index, fontsize=8.5); a.invert_yaxis(); a.set_title(ttl); a.grid(axis='x', color='#eeeeee', lw=.6); a.set_axisbelow(True)
    if col == '60日淨勝率': a.axvline(50, color=INK2, ls='--', lw=.8); a.set_xlim(30, 70)
fig.suptitle(f'階梯內，依「前 {STEP} 日從哪個方向進來」：藍＝從低波動方向來、橘＝從高波動方向來｜A 固定切點、奇數代碼、扣成本 0.77%', fontsize=11, x=0.01, ha='left', color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(f'out_tld6/圖11_階梯來路{SUF}.png', dpi=140)
# 圖 3：B 座標 60 日淨報酬地圖
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
cm = LinearSegmentedColormap.from_list('div', ['#f47230', '#f3f3f3', '#257de0'])
fig, a = plt.subplots(figsize=(6.5, 6)); v = hb.to_numpy() * 100
a.imshow(v, cmap=cm, norm=TwoSlopeNorm(v[np.isfinite(v)].mean() if False else 2.4, -4, 10), origin='lower', aspect='auto')
for i in range(v.shape[0]):
    for k in range(v.shape[1]): a.text(k, i, f'{v[i, k]:+.1f}\n({int(hbn.iat[i, k])})', ha='center', va='center', fontsize=7.5, color=INK)
a.set_xticks(range(5), [f'V{i + 1}' for i in range(5)]); a.set_yticks(range(8), [f'P{i + 1}' for i in range(8)]); a.set_xlabel('波動（每日排名五分位，右＝大）'); a.set_ylabel('價差（每日排名八分位，上＝大）')
a.set_title('B 每日排名座標：60 日淨報酬（%，扣成本）\n顏色中點＝+2.4%（股池平均）｜奇數、每 5 日取樣', fontsize=10)
fig.tight_layout(); fig.savefig(f'out_tld6/圖12_排名座標報酬{SUF}.png', dpi=140)
