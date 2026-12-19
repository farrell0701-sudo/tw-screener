# 觀察（奇數）：X1 主候選被剔除（賣掉）後繼續弱的股票有什麼特徵（離高點 >5% 以外），落在二維座標哪裡
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
sys.path.insert(0, str(LAB / 'workbench'))
import numpy as np, pandas as pd
from data import Base
import engine, full, wb
from M469 import adj_ohlc
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
dd = wb._d(); B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N; assert list(B.keys) == list(dd.keys)
odd = dd.parity == 1; END = pd.Timestamp('2024-08-31')
OA, HA, LA, CC, _a, _b, _c = adj_ohlc(B); OAf = pd.DataFrame(OA).ffill().to_numpy(); Cf = pd.DataFrame(CC).ffill().to_numpy()
U = np.asarray(B.get('U'), bool) & np.asarray(B.F['VALID'], bool)
xs = full.FullSim(engine.load_spec('x_dh5'), B); rd = [t for t in xs.rd if d[t] <= END]
R4 = np.asarray(B.get('R4M'), np.float64); WR = np.asarray(B.get('WR50'), np.float64); DH = np.asarray(B.get('DHC250'), np.float64)
C = dd.C; e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan)
AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
SI = np.digitize(np.nan_to_num(SP), [-10, 0, 5, 10, 20, 30, 50]); AI = np.digitize(np.nan_to_num(AP), [1.80, 2.50, 3.24, 4.26])
MC = np.asarray(wb._shares()[0], np.float64) * C
tx = pd.Series(dd.taiex_tr, index=d); bull = (tx > tx.rolling(200).mean()).shift(1).to_numpy()
L_ = {t: set(xs.lists(t)) for t in rd}; streak = {}; rows = []
for a, t in enumerate(rd[:-1]):
    t1 = rd[a + 1]; prev = L_[rd[a - 1]] if a else set(); pst = dict(streak)
    streak = {j: streak.get(j, 0) + 1 for j in L_[t]}
    jj = np.nonzero(U[t] & np.isfinite(R4[t]))[0]; rp = pd.Series(R4[t, jj], index=jj).rank(pct=True)
    rpp = {}
    if a:
        tp = rd[a - 1]; jp = np.nonzero(U[tp] & np.isfinite(R4[tp]))[0]; rpp = pd.Series(R4[tp, jp], index=jp).rank(pct=True)
    mcp = pd.Series(MC[t, jj], index=jj).rank(pct=True)
    bm = np.nanmean(np.where(U[t], OAf[t1 + 1] / OAf[t + 1] - 1, np.nan)); bm50 = np.nanmean(np.where(U[t], OAf[min(T - 1, t + 51)] / OAf[t + 1] - 1, np.nan))
    for j in prev - L_[t]:
        if not odd[j]: continue
        inr = rp.get(j, np.nan) > 0.9
        why = '營收掉出前 10%' if not inr else ('離高點 >5%' if DH[t, j] < -0.05 else ('W%R ≥ 20' if WR[t, j] >= 20 else '其他'))
        rows.append(dict(t=d[t], j=j, why=why, x=OAf[t1 + 1, j] / OAf[t + 1, j] - 1 - bm, x50=OAf[min(T - 1, t + 51), j] / OAf[t + 1, j] - 1 - bm50,
                         r50=OAf[min(T - 1, t + 51), j] / OAf[t + 1, j] - 1,
                         r4p=rp.get(j, np.nan), r4p_prev=rpp.get(j, np.nan) if a else np.nan, dh=DH[t, j], wr=WR[t, j], sp=SP[t, j], atr=AP[t, j],
                         si=SI[t, j], ai=AI[t, j], mcp=mcp.get(j, np.nan), r20=Cf[t, j] / Cf[t - 20, j] - 1, r60=Cf[t, j] / Cf[t - 60, j] - 1,
                         held=pst.get(j, 0), bull=bool(bull[t]), heldret=Cf[t, j] / Cf[rd[a - 1], j] - 1 if a else np.nan))
D = pd.DataFrame(rows); D['weak'] = D.x <= -0.05; D['r4drop'] = D.r4p_prev - D.r4p
out = [f'# X1 主候選被剔除股：繼續弱（下一期超額 ≤ −5%）的特徵與座標（奇數、2005-01～2024-08；{len(D):,} 筆；繼續弱 {D.weak.mean():.0%}）\n']
def qtab(col, nm, q=5, sub=None):
    X = D if sub is None else D[sub]
    X = X.dropna(subset=[col]).assign(g=lambda z: pd.qcut(z[col].rank(method='first'), q, labels=[f'Q{i + 1}' for i in range(q)]))
    t = X.groupby('g', observed=True).agg(切點中位=(col, 'median'), 筆數=('x', 'size'), 下期超額=('x', 'mean'), 繼續弱比例=('weak', 'mean'), 五十日超額=('x50', 'mean'), 五十日左尾=('r50', lambda s: (s <= -0.2).mean()))
    return f'\n### {nm}（五分位，Q1 最低）\n' + t.to_markdown(floatfmt='.3f')
feats = [('dh', '距 250 日高'), ('wr', 'W%R50（越大越離 50 日高）'), ('r4p', '營收百分位（剔除時）'), ('r4drop', '營收百分位下降幅度（上期−本期）'), ('atr', 'ATR%'),
         ('sp', '價差%'), ('r20', '剔除前 20 日報酬'), ('r60', '剔除前 60 日報酬'), ('heldret', '持有那一期的報酬'), ('mcp', '市值百分位'), ('held', '已連續入選期數')]
out.append('## 全部被剔除股')
for c, nm in feats: out.append(qtab(c, nm))
out.append('\n## 只看「營收掉出前 10%」與「W%R ≥ 20」（排除離高點 >5%）')
sub = D.why != '離高點 >5%'
for c, nm in feats: out.append(qtab(c, nm, sub=sub))
out.append('\n## 大盤 200 日線（換股日前一日）\n' + D.groupby(['bull', 'why']).agg(筆數=('x', 'size'), 下期超額=('x', 'mean'), 繼續弱=('weak', 'mean'), 五十日左尾=('r50', lambda s: (s <= -0.2).mean())).to_markdown(floatfmt='.3f'))
# 座標
labS = ['<−10', '−10~0', '0~5', '5~10', '10~20', '20~30', '30~50', '≥50']; labA = ['V1', 'V2', 'V3', 'V4', 'V5']
pv = D.pivot_table(index='si', columns='ai', values='x', aggfunc='mean').reindex(index=range(8), columns=range(5))
pw = D.pivot_table(index='si', columns='ai', values='weak', aggfunc='mean').reindex(index=range(8), columns=range(5))
pn = D.pivot_table(index='si', columns='ai', values='x', aggfunc='size').reindex(index=range(8), columns=range(5)).fillna(0)
for P_ in (pv, pw, pn): P_.index = labS; P_.columns = labA
out += ['\n## 座標：被剔除股的下一期超額', pv.to_markdown(floatfmt='+.3f'), '\n## 座標：繼續弱比例', pw.to_markdown(floatfmt='.2f'), '\n## 座標：筆數', pn.to_markdown(floatfmt='.0f')]
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_X1剔除股.md', 'w').write(txt); D.to_pickle(LAB / 'cache/x1_dropped.pkl')
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9})
fig, ax = plt.subplots(1, 3, figsize=(16, 5.6)); STAIR = {(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)}
for a_, M_, ttl, cmap, norm in ((ax[0], pv.to_numpy() * 100, '被剔除股 下一期超額（%）', 'RdBu', TwoSlopeNorm(0, -6, 6)),
                                (ax[1], pw.to_numpy() * 100, '繼續弱比例（%，下一期超額 ≤ −5%）', 'Reds', None),
                                (ax[2], pn.to_numpy(), '筆數', 'Greys', None)):
    Mm = np.where(pn.to_numpy() >= 20, M_, np.nan) if a_ is not ax[2] else M_
    im = a_.imshow(Mm[::-1], cmap=cmap, norm=norm, aspect='auto', vmin=None if norm else (0 if a_ is ax[2] else 15), vmax=None if norm else (None if a_ is ax[2] else 45))
    for i in range(8):
        for j in range(5):
            v = Mm[i, j]
            if np.isfinite(v): a_.text(j, 7 - i, f'{v:+.1f}' if a_ is ax[0] else f'{v:.0f}', ha='center', va='center', fontsize=8)
            if (i, j) in STAIR: a_.add_patch(plt.Rectangle((j - .5, 7 - i - .5), 1, 1, fill=False, ec='#222', lw=2))
    a_.set_xticks(range(5), labA); a_.set_yticks(range(8), labS[::-1]); a_.set_xlabel('ATR%'); a_.set_ylabel('價差%'); a_.set_title(ttl, loc='left'); plt.colorbar(im, ax=a_, fraction=.04)
fig.suptitle('X1 主候選被剔除（賣掉）的股票：剔除當天的座標與之後表現｜奇數 2005～2024-08｜粗框＝階梯｜<20 筆不顯示', x=.01, ha='left')
fig.tight_layout(); fig.savefig(LAB / 'workbench/notes/out_send/fig39_X1剔除股座標.png', dpi=140)
