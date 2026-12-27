"""觀察（奇數；使用者：先看定版、X1、SP 三者訊號的殘差動能，並與股池本身比較）
【執行前覆盤】新因子：rq 無殘差動能舊登記（O-076 是產業內相對動能、O-159 殘差是營收）。偶數留作確認集 → 特徵與報酬全部只用奇數（訊號雖用全部代碼選出，只取奇數那些）。
定義（主 V1）：r＝a＋b1×加權報酬指數＋b2×股池等權（日報酬、最近 250 交易日、至少 200 筆）；殘差累計＝Σ(r−b1m1−b2m2)，t−249～t−20（略過最近 20 日；**不扣 a**，避免冷落長期強勢股）；分數＝累計÷(殘差日標準差×√天數)。
  對照 V2（文獻式）：750 日估計、扣 a、最近 250 日略過 20 日。敏感度＝b1＋b2（兩種大盤同漲 1% 時的反應）。
訊號：T1、T2＝RankSim 實際進場（10 條路徑聯集去重，訊號日＝進場前一日）；X1＝換股日名單；SP＝L-311B 名單 A。股池＝工作台股池奇數、同日排名（平均必為 50）。
期間 2007-01～2024-08（50 日不越過 2024-11-24）；保留集不看。
報酬：wb._fwd(50)；減同日奇數股池平均；左尾＝扣 0.77% ≤−20%。先日平均再跨日（訊號部分每檔等權，因每日檔數少）；年區塊 95%。
判讀（描述，不提名）：①落點 ②股池五分位曲線 ③各策略訊號內高／低殘差 ④控制 T_ld、敏感度、波動後股池內的殘差係數。
陷阱：T1／T2 本身用 T_ld 選，殘差高幾乎必然；①只能說明重疊，不能說有用。"""
import sys, io, contextlib, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore'); LAB = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(LAB / p) for p in ('exp', 'kit', 'core', 'data', 'workbench')]
import wb, engine, full, L311B as R; from rank import RankSim
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init(); UA = wb._mask(wb.universe(min_amt_q=.2, parity='all'))
d = wb._d(); dt = pd.DatetimeIndex(d.dates); T, N = d.T, d.N; odd = np.asarray(d.parity) == 1; 
C = pd.DataFrame(d.C).ffill(limit=10); r = C.pct_change(fill_method=None).where(np.isfinite(d.C)).to_numpy(); m1 = pd.Series(np.asarray(d.taiex_tr, float)).pct_change().to_numpy()
with np.errstate(all='ignore'): m2 = np.nanmean(np.where(np.vstack([UA[:1], UA[:-1]]), r, np.nan), 1)
m1, m2 = np.nan_to_num(m1), np.nan_to_num(m2); J = np.nonzero(odd)[0]; mp = np.full(N, -1); mp[J] = np.arange(len(J)); r = r[:, J]; um = UA[:, J]; N = len(J); sid = np.asarray(d.sid)[J]; del C, UA   # 省記憶體：只留奇數
ok = np.isfinite(r); rr = np.where(ok, r, 0.); K = ok.astype(float)
cs = lambda a: np.vstack([np.zeros((1, N)), np.cumsum(a, 0)]); a1, a2 = m1[:, None], m2[:, None]
S = {k: cs(v) for k, v in dict(n=K, r=rr, x=K * a1, y=K * a2, xx=K * a1 * a1, yy=K * a2 * a2, xy=K * a1 * a2, xr=rr * a1, yr=rr * a2, rr=rr * rr).items()}
def win(k, a, b):    # 含 t−a～t−b 的和
    c = S[k]; o = np.full((T, N), np.nan); t = np.arange(a, T); o[a:] = c[t - b + 1] - c[t - a]; return o
def resid(W, mn, alpha):
    w = {k: win(k, W - 1, 0) for k in S}; n = w['n']; cv = lambda p, a, b: w[p] - w[a] * w[b] / n
    with np.errstate(all='ignore'):
        xx, yy, xy, xr, yr, vv = cv('xx', 'x', 'x'), cv('yy', 'y', 'y'), cv('xy', 'x', 'y'), cv('xr', 'x', 'r'), cv('yr', 'y', 'r'), cv('rr', 'r', 'r'); D = xx * yy - xy ** 2
        b1, b2 = (yy * xr - xy * yr) / D, (xx * yr - xy * xr) / D; a = (w['r'] - b1 * w['x'] - b2 * w['y']) / n; sd = np.sqrt((vv - b1 * xr - b2 * yr) / (n - 3))
        q = {k: win(k, 249, 20) for k in ('n', 'r', 'x', 'y')}; own = q['r'] - b1 * q['x'] - b2 * q['y'] - (a * q['n'] if alpha else 0); sc = own / (sd * np.sqrt(q['n'])); bad = ~(n >= mn)
    for z in (sc, own, b1, b2, sd): z[bad] = np.nan
    return sc, own * 100, (b1 + b2), sd * 100, q['r'] * 100
V1, OWN, BETA, SD, TOT = resid(250, 200, False); V2 = resid(750, 500, True)[0]; TL = np.asarray(wb.f('tld').a[:, J], float); F = wb._fwd(50)[:, J] * 100.; S.clear(); wb._MEM.clear(); import gc; gc.collect()
rk = lambda x: (pd.DataFrame(np.where(um, x, np.nan)).rank(axis=1, pct=True) * 100).to_numpy(np.float32)
P = {'殘差V1': rk(V1), '殘差V2': rk(V2), '總漲幅': rk(TOT), 'T_ld': rk(TL), '敏感度': rk(BETA), '殘差波動': rk(SD)}
lo, hi = dt.searchsorted(pd.Timestamp('2007-01-01')), dt.searchsorted(pd.Timestamp('2024-08-31'), side='right'); LX, *_ = R.lists('A'); B = R.env('A')['X'].B; X = full.FullSim(engine.load_spec('x_dh5'), B); SG = {}
code = {k: i for i, k in enumerate(B.keys)}
for nm, f in (('T1', 'v41'), ('T2', 'x1')):
    s = RankSim(engine.load_spec(f), B); u = set()
    for p in range(10): u |= {(int(dt.searchsorted(t[1])) - 1, code[t[0]]) for t in s.path(p, end=hi + 80)[1]}
    SG[nm] = u
SG['X1'] = {(t, int(j)) for t in X.rd for j in X.lists(t)}; SG['SP'] = {(t, int(j)) for t, js in LX.items() for j in js}
sig = {}
for k, u in SG.items(): a = np.array(sorted(u)); a = a[(a[:, 0] >= lo) & (a[:, 0] < hi) & odd[a[:, 1]]]; a = np.column_stack([a[:, 0], mp[a[:, 1]]]); sig[k] = a[um[a[:, 0], a[:, 1]] & np.isfinite(V1[a[:, 0], a[:, 1]])]; print(k, '奇數訊號', len(a), '有分數', len(sig[k]))
g = lambda M, a: M[a[:, 0], a[:, 1]]; yr = np.asarray(dt.year)
print('\n①落點：股池內百分位平均（股池＝50）'); rng = np.random.default_rng(1)
def ci(v, y):
    k = np.isfinite(v); v, y = v[k], y[k]; ys = np.unique(y); s = np.array([v[y == q].sum() for q in ys]); n = np.array([(y == q).sum() for q in ys]); I = rng.integers(0, len(ys), (2000, len(ys))); b = s[I].sum(1) / n[I].sum(1); return f'{v.mean():.1f}（{np.quantile(b,.025):.1f}～{np.quantile(b,.975):.1f}）'
print(pd.DataFrame({k: {c: ci(g(M, a), yr[a[:, 0]]) for c, M in P.items()} | {'殘差V1 前20%占比': f'{(g(P["殘差V1"], a) > 80).mean():.0%}', '後40%占比': f'{(g(P["殘差V1"], a) <= 40).mean():.0%}', '兩期 V1': f'{g(P["殘差V1"],a)[yr[a[:,0]]<=2015].mean():.0f}／{g(P["殘差V1"],a)[yr[a[:,0]]>2015].mean():.0f}'} for k, a in sig.items()}).to_string())
print('\n漲幅拆解（日報酬加總 %、t−249～t−20；同日股池平均為對照）'); pm = {k: np.nanmean(np.where(um, M, np.nan), 1) for k, M in dict(總=TOT, 自己=OWN, 敏=BETA, 波=SD).items()}
print(pd.DataFrame({k: {'總漲幅': g(TOT, a).mean(), '大盤帶的': (g(TOT, a) - g(OWN, a)).mean(), '自己的': g(OWN, a).mean(), '自己占比': g(OWN, a).mean() / g(TOT, a).mean(), '敏感度': np.nanmean(g(BETA, a)), '殘差日波動': np.nanmean(g(SD, a)), '｜同日股池 總': pm['總'][a[:, 0]].mean(), '自己 ': pm['自己'][a[:, 0]].mean(), '敏感度 ': pm['敏'][a[:, 0]].mean(), '波動 ': pm['波'][a[:, 0]].mean()} for k, a in sig.items()}).round(2).to_string())
# 股池
dd = np.arange(lo, hi); ob = np.where(um, F, np.nan); bm = np.nanmean(ob, 1)[:, None]; XX = ob - bm; LT = np.where(np.isfinite(ob), (ob - .77 <= -20) * 100., np.nan)
def cy(v, m=None):   # 日序列 → 平均與年區塊
    y = yr[dd]; k = np.isfinite(v); v, y = v[k], y[k]; ys = np.unique(y); s = np.array([v[y == q].sum() for q in ys]); n = np.array([(y == q).sum() for q in ys]); I = rng.integers(0, len(ys), (2000, len(ys))); b = s[I].sum(1) / n[I].sum(1); return f'{v.mean():+.2f}（{np.quantile(b,.025):+.2f}～{np.quantile(b,.975):+.2f}；前 {v[y<=2015].mean():+.2f} 後 {v[y>2015].mean():+.2f}）'
print('\n②股池十分位：50 日贏股池 / 左尾%（全部交易日）')
for nm in ('殘差V1', '殘差V2', '總漲幅', 'T_ld', '敏感度'):
    q = np.ceil(P[nm][dd] / 10).clip(1, 10); xm = [np.nanmean(np.where(q == i, XX[dd], np.nan), 1) for i in range(1, 11)]; lm = [np.nanmean(np.where(q == i, LT[dd], np.nan), 1) for i in range(1, 11)]
    print(nm, [round(np.nanmean(v), 1) for v in xm], '左尾', [round(np.nanmean(v), 1) for v in lm]); print('   前10%−股池', cy(xm[9]), '｜前20%−後20%', cy((xm[8] + xm[9] - xm[0] - xm[1]) / 2))
a, b = P['殘差V1'][dd] > 90, P['T_ld'][dd] > 90; print('前10% 重疊：殘差V1∩T_ld', f'{(a&b).sum()/a.sum():.0%}', '殘差V1∩總漲幅', f'{(a&(P["總漲幅"][dd]>90)).sum()/a.sum():.0%}', '；排名相關 V1–T_ld', round(np.nanmean([pd.Series(P['殘差V1'][t]).corr(pd.Series(P['T_ld'][t])) for t in dd[::20]]), 2), 'V1–總漲幅', round(np.nanmean([pd.Series(P['殘差V1'][t]).corr(pd.Series(P['總漲幅'][t])) for t in dd[::20]]), 2), 'V1–V2', round(np.nanmean([pd.Series(P['殘差V1'][t]).corr(pd.Series(P['殘差V2'][t])) for t in dd[::20]]), 2))
co, cl = [], []
for t in dd:
    k = np.isfinite(ob[t]) & np.all([np.isfinite(P[c][t]) for c in ('殘差V1', '總漲幅', 'T_ld', '敏感度', '殘差波動')], 0)
    if k.sum() < 100: co.append([np.nan] * 4); cl.append(np.nan); continue
    Z = np.column_stack([np.ones(k.sum())] + [P[c][t, k] / 100 - .5 for c in ('殘差V1', 'T_ld', '敏感度', '殘差波動')]); G = np.linalg.pinv(Z); co.append((G @ ob[t, k])[1:]); cl.append((G @ LT[t, k])[1])
co = np.array(co); print('\n④同日迴歸（排名 0→100% 的 50 日差距）：殘差V1', cy(co[:, 0]), '｜T_ld', cy(co[:, 1]), '｜敏感度', cy(co[:, 2]), '｜殘差波動', cy(co[:, 3])); print('   殘差V1 對左尾', cy(np.array(cl)))
print('\n③各策略訊號內：依殘差V1 股池百分位分組（50 日贏股池、左尾；每檔等權）')
for k, a in sig.items():
    v, p, y, l = g(XX, a), g(P['殘差V1'], a), yr[a[:, 0]], g(LT, a); o = []
    for x0, x1 in ((0, 40), (40, 80), (80, 101)): z = (p > x0) & (p <= x1) & np.isfinite(v); o.append(f'{x0}～{min(x1,100)}：{z.sum()} 筆 {v[z].mean():+.1f}／左尾 {l[z].mean():.1f}%')
    md = np.nanmedian(p); h = np.isfinite(v); ys = np.unique(y); fz = lambda I: v[I & (p > md)].mean() - v[I & (p <= md)].mean(); by = [np.nonzero(h & (y == q))[0] for q in ys]; bs = []
    for _ in range(1000): I = np.concatenate([by[q] for q in rng.integers(0, len(ys), len(ys))]); vv, pp = v[I], p[I]; bs.append(vv[pp > md].mean() - vv[pp <= md].mean())
    print(k, '｜'.join(o), f'｜高半−低半 {fz(h):+.2f}（{np.quantile(bs,.025):+.2f}～{np.quantile(bs,.975):+.2f}；前 {fz(h&(y<=2015)):+.2f} 後 {fz(h&(y>2015)):+.2f}）')
# 抽查：直接最小平方
a = sig['X1'][100]; t, j = a; w = slice(t - 249, t + 1); k = ok[w, j]; Z = np.column_stack([np.ones(k.sum()), m1[w][k], m2[w][k]]); be = np.linalg.lstsq(Z, r[w, j][k], rcond=None)[0]; e = r[w, j][k] - Z @ be; w2 = slice(t - 249, t - 19); k2 = ok[w2, j]; ow = (r[w2, j] - be[1] * m1[w2] - be[2] * m2[w2])[k2].sum(); print('\n抽查', sid[j], str(dt[t])[:10], '直接算', round(ow / (np.sqrt((e ** 2).sum() / (len(e) - 3)) * np.sqrt(k2.sum())), 4), '程式', round(V1[t, j], 4))
