"""觀察（描述、不設判準；使用者想做動能崩盤策略，先看現況）：①X1 50＋SP 50 在動能崩盤月前後的績效 ②組合自身回撤段的狀態與大盤 ③QT 在這些時期有沒有正報酬的分位
【執行前覆盤】定義：動能崩盤＝12−1 月動能前 10% − 後 10%（全股池、月底形成、下一個月隔日開盤→月底後首日開盤）落在各期（2007–15／2016–24）最差 10%（同 M-488／O-166）；反彈型＝股池等權上漲、急跌型＝下跌。
組合：L-311B 名單 A 的 SP、X1 主候選（E1 引擎、單一帳本、每邊 0.30% 滑價），每月第一個交易日各拉回 50%。全部代碼（兩者已用過）；QT 只用奇數。期間 2007-01～2024-11-22；SP／QT 保留集（含 2026-07 崩盤）不看。
QT 分位：月初 QT 股票（奇數）；①正報酬比例與分位數 ②同月內依 7 個特徵分 5 組。崩盤月只有約 21 個、分組多 → 只描述，附隨機分組對照（同月隨機排 1,000 次的最好一組）避免把運氣當規律。
陷阱：崩盤月是事後才知道，不可當進場規則；急跌型月份很少。"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore'); LAB = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(LAB / p) for p in ('exp', 'kit', 'core', 'data', 'workbench')]
import L311 as Q, L311B as R, engine, full, wb, io, contextlib
LX, AM, d, X0, dt = R.lists('A'); B = X0.B; i0 = int(dt.searchsorted(pd.Timestamp(Q.START))); T = int(dt.searchsorted(pd.Timestamp(Q.END), side='right')); ds = dt[i0:T]
s = Q.SP(engine.load_spec('x_dh5'), B); s.LX = LX; s.rd = sorted(LX); s.RD = set(s.rd); s.parity = np.asarray(d.parity); x = full.FullSim(engine.load_spec('x_dh5'), B)
def book(S):
    S.SLIP = .003; a = full.Account(S, 1., 0., np.random.default_rng(0)); r = np.zeros(T); e = np.zeros(T)
    for i in range(i0, T): r[i] = a.step(i, i0); e[i] = 1 - a.cash / a.eqp
    return r[i0:T], e[i0:T]
(rs, es), (rx, ex) = book(s), book(x); ms = np.r_[True, ds.month[1:] != ds.month[:-1]]
def mix(a, b):
    c = np.array([.5, .5]); o = []
    for i in range(len(a)):
        k = 0.
        if ms[i] and i: k = np.abs(c / c.sum() - .5).sum() * .0045; c = np.array([.5, .5])
        g = c * (1 + np.array([a[i], b[i]])); o.append(g.sum() / c.sum() * (1 - k) - 1); c = g / g.sum()
    return np.array(o)
rm = mix(rx, rs); D = pd.DataFrame(dict(組合=rm, X1=rx, SP=rs, 大盤=pd.Series(np.asarray(d.taiex_tr, float), index=dt).pct_change().reindex(ds).fillna(0).to_numpy()), index=ds)
dd = lambda r: (lambda n: (n / np.maximum.accumulate(np.r_[1, n])[1:] - 1).min())(np.cumprod(1 + np.asarray(r)))
for c in D: y = np.prod(1 + D[c]) ** (252 / len(D)) - 1; print(c, f'年化 {y:.1%} 回撤 {dd(D[c]):.1%} Calmar {y/-dd(D[c]):.2f}')
# 動能多空月報酬＋QT
um = wb._mask(wb.universe(min_amt_q=.2, parity='all')); C = pd.DataFrame(d.C); Cf = C.ffill().to_numpy(); O, Of = np.asarray(d.O), np.asarray(d.Ofill); LUL = np.asarray(d.LUL); odd = np.asarray(d.parity) == 1
e12 = C.ewm(span=12, adjust=False).mean().to_numpy(); e200 = C.ewm(span=200, adjust=False).mean().to_numpy(); SPd = np.where(C.expanding().count().to_numpy() >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, float) * 100
QT = um & (((SPd >= 10) & (AP < 2.5)) | ((SPd >= 30) & (SPd < 50) & (AP >= 2.5) & (AP < 4.26))); F = {'距50日高': wb.f('dist_high', n=50).a, '價差': SPd, 'ATR': AP, '20日漲幅': wb.f('ret', n=20).a, 'T_ld': wb.f('tld').a, '營收創高': wb.f('rev_high', m=3, lookback=24).a, '散戶變化': wb.f('retail_chg', weeks=4).a}
me = pd.Series(np.arange(len(dt)), index=dt).groupby(dt.to_period('M')).max(); me = me[(me.index >= '2006-12') & (me.index <= '2024-09')]; rows, qs = [], []
for p, t in me.items():
    u = int(me.get(p + 1, 0)) or int(pd.Series(np.arange(len(dt)), index=dt).groupby(dt.to_period('M')).max()[p + 1]); a, b = O[t + 1], Of[u + 1]; ok = um[t] & (a > 0) & ~LUL[t + 1] & np.isfinite(b); r = b / a - 1
    mo = Cf[t - 21] / Cf[t - 252] - 1; g = ok & np.isfinite(mo); lo, hi = np.quantile(mo[g], [.1, .9]); W, L = r[g & (mo >= hi)].mean(), r[g & (mo <= lo)].mean(); q = np.nonzero(ok & QT[t] & odd)[0]
    px = np.asarray(d.taiex, float); rows.append(dict(m=p + 1, 贏家=W, 輸家=L, 價差=W - L, 股池=r[ok].mean(), QT=r[q].mean() if len(q) else np.nan, QT檔=len(q), QT正=(r[q] > 0).mean() if len(q) else np.nan, 線上=px[t] > px[t - 199:t + 1].mean(), 前60=px[t] / px[t - 60] - 1))
    for j in q: qs.append(dict(m=p + 1, j=j, r=r[j], x=r[j] - r[ok].mean(), **{k: float(v[t, j]) for k, v in F.items()}))
M = pd.DataFrame(rows).set_index('m'); G = (1 + D).groupby(ds.to_period('M')).prod() - 1; M = M.join(G); per = M.index.year <= 2015; th = {v: M.價差[per == v].quantile(.1) for v in (True, False)}; M['崩'] = [r.價差 <= th[r.Index.year <= 2015] for r in M.itertuples()]; M['型'] = np.where(~M.崩, '平常', np.where(M.股池 > 0, '反彈型', '急跌型'))
cs = ['組合', 'X1', 'SP', 'QT', '大盤', '股池', '贏家', '輸家', '價差']; pc = lambda z: (z * 100).round(1).to_string()
print('\n一、每月平均 %（組合為日曆月、扣成本；股池等為隔日開盤口徑、未扣成本）'); A = M.groupby('型')[cs].mean(); A.insert(0, '月數', M.groupby('型').size() / 100); print(pc(A)); print('崩盤全部', (M[M.崩][cs].mean() * 100).round(1).to_dict()); print('正報酬月占比', (M[M.崩][['組合', 'X1', 'SP', 'QT', '大盤']] > 0).mean().round(2).to_dict())
for k, w in (('2007–15', per), ('2016–24', ~per)): print(k, int((M.崩 & w).sum()), '月', (M[M.崩 & w][cs].mean() * 100).round(1).to_dict())
print('\n崩盤月清單'); print(M[M.崩][['型', '價差', '贏家', '輸家', '股池', '大盤', '組合', 'X1', 'SP', 'QT', 'QT檔', '線上', '前60']].assign(**{k: lambda z, k=k: (z[k] * 100).round(1) for k in ['價差', '贏家', '輸家', '股池', '大盤', '組合', 'X1', 'SP', 'QT', '前60']}).to_string())
print('\n時機：崩盤月前後（月平均 %）'); ix = np.nonzero(M.崩.to_numpy())[0]; print(pd.DataFrame({f'{h:+d}月': (M[['組合', 'X1', 'SP', 'QT', '大盤', '價差']].iloc[[i + h for i in ix if 0 <= i + h < len(M)]].mean() * 100).round(1) for h in (-3, -2, -1, 0, 1, 2, 3)}).to_string()); print('全期平均', (M[['組合', 'X1', 'SP', 'QT', '大盤', '價差']].mean() * 100).round(1).to_dict())
# 二、組合自身回撤
n = np.cumprod(1 + rm); pk = np.maximum.accumulate(np.r_[1, n])[1:]; w = n / pk - 1; mk = np.cumprod(1 + D.大盤.to_numpy()); mdd_ = mk / np.maximum.accumulate(mk) - 1; px = pd.Series(np.asarray(d.taiex, float), index=dt); ma = px.rolling(200).mean(); E = []; i = 0
while i < len(n):
    if w[i] >= -1e-12: i += 1; continue
    a = i - 1; z = i
    while z < len(n) and w[z] < -1e-12: z += 1
    if w[i:z].min() <= -.10:
        e = i + int(np.argmin(w[i:z])); c = lambda v: np.prod(1 + v[a + 1:e + 1]) - 1; mm = M[(M.index >= ds[max(a, 0)].to_period('M')) & (M.index <= ds[e].to_period('M'))]
        E.append(dict(起=ds[max(a, 0)].date(), 底=ds[e].date(), 跌日=e - a, 回本日=(z - e) if z < len(n) else -1, 組合=w[e], X1=c(rx), SP=c(rs), 大盤=c(D.大盤.to_numpy()), 起點大盤離高=mdd_[max(a, 0)], 起點線上=bool(px[ds[max(a, 0)]] > ma[ds[max(a, 0)]]), 底線上=bool(px[ds[e]] > ma[ds[e]]), X1持股=ex[a + 1:e + 1].mean(), SP持股=es[a + 1:e + 1].mean(), 含崩盤月=int(mm.崩.sum()), 贏減輸=mm.價差.mean(), QT月均=mm.QT.mean(), 底後60日=np.prod(1 + rm[e + 1:e + 61]) - 1, 底後大盤=np.prod(1 + D.大盤.to_numpy()[e + 1:e + 61]) - 1))
    i = z
E = pd.DataFrame(E); show = E.copy(); [show.__setitem__(k, (show[k] * 100).round(1)) for k in ['組合', 'X1', 'SP', '大盤', '起點大盤離高', 'X1持股', 'SP持股', '贏減輸', 'QT月均', '底後60日', '底後大盤']]; print('\n二、組合回撤 ≥10%'); print(show.to_string()); print('平均', (E[['組合', 'X1', 'SP', '大盤', '底後60日', '底後大盤']].mean() * 100).round(1).to_dict(), '大盤跌不到組合一半', int((E.大盤 > E.組合 / 2).sum()), '／', len(E), '起點在200日線上', int(E.起點線上.sum()))
low = pd.Series(w < -.05, index=ds); print('組合低於前高 >5% 日子', f'{low.mean():.0%}', '；崩盤月裡', f'{low[ds.to_period("M").isin(M.index[M.崩])].mean():.0%}')
bm = M.組合 <= M.組合.quantile(.1); print('組合最差 10% 月', int(bm.sum()), '與崩盤月重疊', int((bm & M.崩).sum()), '（獨立期望', round(bm.sum() * M.崩.mean(), 1), '）', (M[bm][cs].mean() * 100).round(1).to_dict())
# 三、QT 分位
S = pd.DataFrame(qs).set_index('m').join(M[['型', '崩']]); S['差月'] = S.index.isin(M.index[bm]); print('\n三、QT（奇數）單檔月報酬分布 %'); f = lambda z: pd.Series({'檔月': len(z), '月數': z.index.nunique(), '正比例': (z.r > 0).mean() * 100, '平均': z.r.mean() * 100, **{f'P{q}': z.r.quantile(q / 100) * 100 for q in (10, 25, 40, 50, 60, 75, 90)}, '贏股池': z.x.mean() * 100})
print(pd.DataFrame({k: f(z) for k, z in (('平常', S[~S.崩]), ('反彈型', S[S.型 == '反彈型']), ('急跌型', S[S.型 == '急跌型']), ('組合最差月', S[S.差月]))}).round(1).to_string())
rng = np.random.default_rng(1); print('\nQT 同月分 5 組（低→高；每月 ≥10 檔）：月平均報酬 %，先月內平均再跨月')
for nm, msk in (('反彈型', S.型 == '反彈型'), ('急跌型', S.型 == '急跌型'), ('組合最差月', S.差月), ('平常', ~S.崩)):
    Z = S[msk].copy(); Z = Z[Z.groupby(level=0).r.transform('size') >= 10]; nM = Z.index.nunique()
    if nM < 2: print(nm, '月數不足', nM); continue
    out = {}
    for k in F: q = Z[Z[k].notna()].copy(); q['g'] = np.ceil(q.groupby(level=0)[k].rank(pct=True, method='first') * 5).clip(1, 5); out[k] = (q.groupby([q.index, 'g']).r.mean().unstack().mean() * 100).round(1).tolist()
    mx = []
    if nm != '平常':
        v = Z.r.to_numpy(); gid = Z.groupby(level=0).ngroup().to_numpy()
        for _ in range(300):
            z = []
            for _k in range(7): u = rng.random(len(v)); g5 = np.ceil(pd.Series(u).groupby(gid).rank(pct=True).to_numpy() * 5); z.append(pd.Series(v).groupby([gid, g5]).mean().unstack().mean().max())
            mx.append(max(z) * 100)
    print(f'{nm}（{nM} 月）', out, f'｜隨機 7 種分組最好一組 95% 上限 {np.quantile(mx, .95):+.1f}' if mx else '')
M.drop(columns=['型']).to_pickle(LAB / 'cache' / 'momcrash_M.pkl')
