"""觀察（奇數、2005-01～2024-08）：過去用「每月第一個交易日」得出的 11 項主張，換成每月第 1～18 個交易日＋全部交易日重算（接 O-186）
【執行前覆盤，寫於看結果之前】
選入：值得測／仍被引用、定義可用工作台重現、不看組合層、未結案。不選：X1／SP（換股日固定在 10 日後）、已結案規則、需要引擎的 O-062。
定義：全部沿用原紀錄（切點、60 日、每筆合併），只換取樣日；超額＝減同日奇數股池平均（O-025、O-033 原用全股池或同口徑，水準可能差 0.1～0.3）。另附 50 日。
檢查：第 1 個交易日須大致重現原紀錄數字，否則該項不下結論。
區間：全部交易日合併，年區塊抽樣 2000 次。
判準（事前固定，60 日平均；全部交易日合併）：
  站得住＝與原方向相同、95% 不含 0、兩期（2005–15、2016–24）同方向、≥16／18 個起點同方向；其中大小 < 原首日的 70% 者標「站得住但打折」
  不穩＝其他。左尾差用同一套標準另判。
事前預期：平均縮水約 25%；多數方向不變；最弱的是 C3、C5。
已知限制：營收類（C7、C8）依「離公布多遠」本來就會隨日期變，不能全算運氣；全部交易日高度重疊，所以只用年區塊；座標切點看過同一批奇數資料才定＝樣本內；11 項未做多重比較修正。偶數報酬與保留集不看（C5 的 T_ld 百分位門檻用全市場因子值，不用偶數報酬）。"""
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C = pd.DataFrame(d.C); odd = (d.parity == 1)[None, :]
with contextlib.redirect_stdout(io.StringIO()): UA = wb._mask(wb.universe(min_amt_q=.2, parity='all'))
um = UA & odd; A = lambda name, **k: np.asarray(wb.f(name, **k).a, np.float32)
e12 = C.ewm(span=12, adjust=False).mean().to_numpy(); e200 = C.ewm(span=200, adjust=False).mean().to_numpy(); cnt = C.expanding().count().to_numpy()
SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan).astype(np.float32); AP = A('atrp', n=20) * 100; TL = A('tld')
ds = d.dates; day = np.nonzero((ds >= '2005-01-01') & (ds <= '2024-08-31'))[0]; dts = ds[day]
k = pd.Series(1, index=dts).groupby(dts.to_period('M')).cumsum().to_numpy(); yr = dts.year.to_numpy()
FW = {h: wb._fwd(h)[day] for h in (60, 50)}; um, UA, SP, AP, TL = (x[day] for x in (um, UA, SP, AP, TL))
ok = um & np.isfinite(SP) & np.isfinite(AP)
def rk(x, m): return pd.DataFrame(np.where(m, x, np.nan)).rank(axis=1, pct=True).to_numpy(np.float32)
si = np.digitize(np.nan_to_num(SP), [-10, 0, 5, 10, 20, 30, 50]); ai = np.digitize(np.nan_to_num(AP), [1.80, 2.50, 3.24, 4.26])
ST = ok & (((si == 4) & (ai <= 1)) | ((si == 5) & (ai == 1)) | ((si == 6) & ((ai == 1) | (ai == 2))))
QT = ok & (((SP >= 10) & (AP < 2.5)) | ((SP >= 30) & (SP < 50) & (AP >= 2.5) & (AP < 4.26)))
RECT = ok & (SP >= 10) & (AP < 2.5); first = k == 1
ra = np.where(ok, SP / AP, np.nan); thr = np.nanquantile(ra[first], 1 - ST[first].sum() / ok[first].sum()); RATIO = ok & (np.nan_to_num(ra, nan=-9) >= thr)
tq = np.nanquantile(np.where(UA, TL, np.nan), .9, axis=1); T8 = um & (TL >= 8); T6 = um & (TL >= 6); T10 = um & (TL >= tq[:, None])
DH = A('dist_high', n=50)[day]; R4 = rk(A('rev_high', m=3, lookback=24)[day], ok); HV = ok & (si >= 5) & (ai >= 3); HV2 = ok & (si >= 4) & (ai >= 3)
hc = rk(A('holders_chg', weeks=4)[day], HV2); rc = rk(A('retail_chg', weeks=4)[day], HV2)
CL = {  # 名稱: (A 組, B 組, 原紀錄首日 60 日, 來源)
 'C1 階梯 − 股池': (ST, ok, 3.4, 'O-061'), 'C2 矩形(價差≥10,ATR<2.5) − 股池': (RECT, ok, 3.1, 'O-061'), 'C3 矩形 − 比值版(同覆蓋率)': (RECT, RATIO, .9, 'O-061'),
 'C4 T_ld≥6 − 股池': (T6, um, 2.8, 'O-025'), 'C5 T_ld≥8 − 前10%': (T8, T10, .9, 'O-025'), 'C6 QT內 距50日高≤3% − >3%': (QT & (DH >= -.03), QT & (DH < -.03), 2.33, 'O-067'),
 'C7 高價差高波動 R4前10% − 後40%': (HV & (R4 > .9), HV & (R4 <= .4), 4.9, 'O-054'), 'C8 階梯內 R4前10% − 後40%': (ST & (R4 > .9), ST & (R4 <= .4), 3.1, 'O-054'),
 'C9 高波動 股東人數增 − 減': (HV2 & (hc > .7), HV2 & (hc <= .3), -4.0, 'O-058'), 'C10 高波動 散戶增 − 減': (HV2 & (rc > .7), HV2 & (rc <= .3), -3.0, 'O-058')}
rng = np.random.default_rng(1); ys = np.unique(yr); W = np.stack([np.bincount(rng.integers(0, len(ys), len(ys)), minlength=len(ys)) for _ in range(2000)]); yi = np.searchsorted(ys, yr)
def run(a, b, h, key):   # key: 'x' 超額平均(%)、'L' 左尾(%)
    f = FW[h]; g = np.isfinite(f); bm = np.nanmean(np.where(um, f, np.nan), 1)[:, None]
    v = np.nan_to_num((f - bm) * 100 if key == 'x' else ((f - .0077) <= -.2) * 100.)
    S = np.stack([(v * (m & g)).sum(1) for m in (a, b)] + [(m & g).sum(1).astype(float) for m in (a, b)], 1)   # 日 × (sumA,sumB,nA,nB)
    r = lambda s: s[..., 0] / s[..., 2] - s[..., 1] / s[..., 3]
    Y = np.stack([S[yi == i].sum(0) for i in range(len(ys))]); bs = r(W @ Y); off = np.array([r(S[k == j].sum(0)) for j in range(1, 19)])
    dayv = r(S[(S[:, 2] >= 3) & (S[:, 3] >= 3)])
    return dict(first=off[0], all=r(S.sum(0)), lo=np.nanquantile(bs, .025), hi=np.nanquantile(bs, .975), p1=r(S[yr < 2016].sum(0)), p2=r(S[yr >= 2016].sum(0)), off=off, dayeq=dayv.mean(), nA=S[first, 2].sum(), A=S[:, 0].sum() / S[:, 2].sum(), B=S[:, 1].sum() / S[:, 3].sum())
def judge(r, s, ref):
    good = s * r['all'] > 0 and r['lo'] * r['hi'] > 0 and s * r['p1'] > 0 and s * r['p2'] > 0 and (s * r['off'] > 0).sum() >= 16
    return '不穩' if not good else ('站得住' if abs(r['all']) >= .7 * abs(ref) else '站得住但打折')
rows = []
for nm, (a, b, ref, src) in CL.items():
    s = np.sign(ref); x = run(a, b, 60, 'x'); y = run(a, b, 50, 'x'); L = run(a, b, 60, 'L')
    rk1 = int((s * x['off'] > s * x['off'][0]).sum()) + 1
    rows.append({'主張': nm, '原紀錄': ref, '首日重現': x['first'], '首日排第幾': rk1, '18起點平均': x['off'].mean(), '最小': x['off'].min(), '最大': x['off'].max(), '全部日': x['all'], '下': x['lo'], '上': x['hi'], '前期': x['p1'], '後期': x['p2'], '日等權': x['dayeq'], '判定': judge(x, s, x['first']),
      '50日全部': y['all'], '50下': y['lo'], '50上': y['hi'], '左尾A': L['A'], '左尾B': L['B'], '左尾差': L['all'], 'L下': L['lo'], 'L上': L['hi'], 'L同向起點': int((np.sign(L['off']) == np.sign(L['all'])).sum()), 'L兩期': f"{L['p1']:+.1f}/{L['p2']:+.1f}"})
    print(nm, '各起點', np.round(x['off'], 1).tolist())
# C11 個股動能 前20%−後20%，下 21 日（O-076；首日 +0.16／+1.31）
mo = rk(A('mom', n=125, skip=5)[day], um); f = wb._fwd(21)[day] * 100; ff = np.where(um & np.isfinite(mo), f, np.nan)
with np.errstate(all='ignore'): sp = np.nanmean(np.where(mo > .8, ff, np.nan), 1) - np.nanmean(np.where(mo <= .2, ff, np.nan), 1)
for p, m in (('2005–15', yr < 2016), ('2016–24', yr >= 2016)):
    o = [np.nanmean(sp[m & (k == j)]) for j in range(1, 19)]; u = np.unique(yr[m]); gg = {a: sp[yr == a] for a in u}; b = [np.nanmean(np.concatenate([gg[a] for a in rng.choice(u, len(u))])) for _ in range(2000)]
    print(f'C11 個股動能 21 日 {p}：首日 {o[0]:+.2f}（排第 {sum(x > o[0] for x in o)+1}）18 起點 {np.mean(o):+.2f}（{min(o):+.2f}～{max(o):+.2f}）全部日 {np.nanmean(sp[m]):+.2f}（{np.quantile(b,.025):+.2f}～{np.quantile(b,.975):+.2f}）')
R = pd.DataFrame(rows).set_index('主張'); pd.set_option('display.width', 250, 'display.max_columns', 40)
print(R.iloc[:, :13].round(2).to_string()); print(R.iloc[:, 13:].round(2).to_string())
# 首日整體是否特別：所有主張 首日÷18 起點平均
z = R['首日重現'] / R['18起點平均']; print('首日 ÷ 18 起點平均', z.round(2).to_dict(), '中位', round(z.median(), 2))
