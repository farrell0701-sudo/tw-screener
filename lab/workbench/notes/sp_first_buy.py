# 觀察 O-228：SP 股＋纏論「一買」——同樣是 SP、同樣離一年高點超過 20%，跌勢變弱（底背馳）的是否比沒背馳的好（使用者提出並同意）
# 事前寫定（2027-01-02，看任何報酬之前；先跑 --count 只數次數）：
#   SP 股＝O-163 定義（年增驚喜、營收＋毛利÷市值 都在奇數股池前 1/3），名單日改用 L-311B 修正版（10 日收盤；10 日非交易日用之後第一個交易日），有效到下次名單日前一天
#   筆＝日 K 還原價，先做包含處理；頂底分型中心相隔 ≥4 根合併 K（舊筆，同 M-035）；分型在第三根合併 K 出現那天收盤才確認，隔日開盤買 → 沒有事後畫線
#   力道＝該下跌筆期間 MACD(12,26,9) 綠柱（負柱）面積
#   寬鬆版（普通底背馳）＝最後一筆下跌創新低（低於前一個底），且綠柱面積小於前一筆下跌
#   嚴格版（趨勢背馳＝標準一買）＝兩個依序下移、不重疊的筆中樞（各 ≥3 筆重疊），離開第二個中樞的那筆創新低，且面積小於離開第一個中樞的那筆
#   主版本：嚴格版在 SP＋離高 >20% 內若 ≥150 次就用嚴格版，否則用寬鬆版（另一版只報告）
#   事件＝確認日在 SP 名單內、離 250 日高 < −20%、隔日可買（非漲停鎖死、非停牌）；同一檔 50 日冷卻
#   對照 1（主）＝同一天其他「SP＋離高 >20%、近 50 日沒有任何一版事件」的股票（≥3 檔才算）；對照 2＝創新低但面積沒有變小的底（同樣有反彈確認，只差背馳）；對照 3＝同日全部 SP
#   通過（跟使用者講好的）：①50、250 日 事件 − 對照 1 都 >0，且 2007–15、2016–24 兩期都 >0 ②50 日 事件 − 對照 3 ≥0
#   再加（看結果前自己補，較嚴）：③50 日差的 95% 範圍（年區塊）不含 0 ④50 日大跌（≤−20%）比例不高於對照 1。①②過但③或④沒過＝只算線索
#   資料：奇數、2007～2024-11-24、排除 2013～2014；不用偶數、不用保留集。不調參數（筆長、MACD、20% 都不改）
#   副題（只報告）：同樣事件在「全股池離高 >20%」（樣本大，直接看一買有沒有用）；大盤 200 日線上／下；SP 近高不到 3 檔的月份
#   事前預期：通過 15%；50 日差 −1～+1.5；寬鬆版次數約為嚴格版的 5 倍以上
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(LAB / 'exp'), str(LAB / 'core')]
import L311B as B
G = B.env('A'); X, d, dt, U, DH, rk, A2, y1, S12, LS, GP, dls, qi, allm = (G[k] for k in ('X', 'd', 'dt', 'U', 'DH', 'rk', 'A2', 'y1', 'S12', 'LS', 'GP', 'dls', 'qi', 'allm'))
T = int(dt.searchsorted(pd.Timestamp('2024-11-24'), side='right')); N = len(G['keys']); odd = np.asarray(d.parity) == 1; S_ = G['FT']['年增驚喜']; yrs = np.array([t.year for t in dt[:T]]); OKY = (yrs >= 2007) & ~np.isin(yrs, (2013, 2014))
H_, L_, C_ = (np.asarray(getattr(d, k))[:T] for k in 'HLC')


def strokes_events(h, l, c, pos):
    """回傳 [(確認日, 版本旗標 dict, 底部日, 底價)]；只用確認日以前資料。"""
    s = pd.Series(c); dif = s.ewm(span=12, adjust=False).mean() - s.ewm(span=26, adjust=False).mean(); hist = (dif - dif.ewm(span=9, adjust=False).mean()).to_numpy(); cum = np.concatenate([[0], np.cumsum(np.maximum(-hist, 0))]); area = lambda a, b: cum[b + 1] - cum[a + 1]
    mh, ml, mx, mn = [], [], [], []; up = True; pts = []; out = []
    for p in range(len(c)):
        hi, lo = h[p], l[p]
        if mh and ((hi <= mh[-1] and lo >= ml[-1]) or (hi >= mh[-1] and lo <= ml[-1])):
            if up:
                if hi > mh[-1]: mh[-1] = hi; mx[-1] = p
                if lo > ml[-1]: ml[-1] = lo; mn[-1] = p
            else:
                if hi < mh[-1]: mh[-1] = hi; mx[-1] = p
                if lo < ml[-1]: ml[-1] = lo; mn[-1] = p
            continue
        if mh: up = hi > mh[-1]
        mh.append(hi); ml.append(lo); mx.append(p); mn.append(p); k = len(mh) - 2
        if k < 1: continue
        if mh[k] > mh[k - 1] and mh[k] > mh[k + 1] and ml[k] > ml[k - 1] and ml[k] > ml[k + 1]: f = ('T', k, mh[k], mx[k])
        elif ml[k] < ml[k - 1] and ml[k] < ml[k + 1] and mh[k] < mh[k - 1] and mh[k] < mh[k + 1]: f = ('B', k, ml[k], mn[k])
        else: continue
        if pts and pts[-1][0] == f[0]:
            if (f[0] == 'T') == (f[2] > pts[-1][2]) and f[2] != pts[-1][2]: pts[-1] = f
            else: continue
        elif pts and (f[1] - pts[-1][1] < 4 or (f[2] <= pts[-1][2] if f[0] == 'T' else f[2] >= pts[-1][2])): continue
        else: pts.append(f)
        if f[0] != 'B' or len(pts) < 4 or p < 250: continue
        ac = area(pts[-2][3], f[3]); ap = area(pts[-4][3], pts[-3][3]); nl = f[2] < pts[-3][2]; fl = dict(loose=nl and ac < ap, nodiv=nl and ac >= ap, strict=False, strict_no=False)
        P = pts[-60:]; st = [(min(P[i][2], P[i + 1][2]), max(P[i][2], P[i + 1][2]), P[i + 1][0]) for i in range(len(P) - 1)]; n = len(st); hubs = []; k0 = 0
        while k0 + 2 < n - 1:
            zd, zg = max(x[0] for x in st[k0:k0 + 3]), min(x[1] for x in st[k0:k0 + 3])
            if zg <= zd: k0 += 1; continue
            e = k0 + 2
            while e + 1 < n and st[e + 1][1] >= zd and st[e + 1][0] <= zg: e += 1
            hubs.append((k0, e, zd, zg)); k0 = e + 1
        if len(hubs) >= 2:
            a, b = hubs[-2], hubs[-1]
            if b[1] == n - 1 and a[1] == b[0] - 1 and st[a[1]][2] == 'B' and b[3] < a[2] and f[2] < min(x[0] for x in st[b[0]:n - 1]):
                i = a[1]; ab = area(P[i][3], P[i + 1][3]); fl['strict'] = ac < ab; fl['strict_no'] = ac >= ab
        if nl or fl['strict'] or fl['strict_no']: out.append((pos[p], fl, pos[f[3]], f[2]))
    return out


CA = LAB / 'cache' / 'sp_first_buy.pkl'
if CA.exists() and '--rebuild' not in sys.argv: EV = pickle.load(open(CA, 'rb'))
else:
    EV = {k: np.zeros((T, N), bool) for k in ('loose', 'nodiv', 'strict', 'strict_no')}; BD = np.zeros((T, N), np.int32)
    for j in np.nonzero(odd & U[:T].any(0))[0]:
        ix = np.nonzero(np.isfinite(H_[:, j]) & np.isfinite(L_[:, j]) & np.isfinite(C_[:, j]))[0]
        if len(ix) < 300: continue
        for t, fl, b, _ in strokes_events(H_[ix, j].astype(float), L_[ix, j].astype(float), C_[ix, j].astype(float), ix):
            for k, v in fl.items():
                if v: EV[k][t, j] = True
            BD[t, j] = b
    EV['BD'] = BD; pickle.dump(EV, open(CA, 'wb'))

SP = np.zeros((T, N), bool); near = {}
for i in allm:
    a, b_ = A2[i], min(A2.get(i + 1, T), T)
    if a + 1 >= T or not OKY[a]: continue
    j = np.nonzero(U[a] & odd & np.isfinite(y1[i]))[0]; k = max([x for x in range(len(qi)) if dls[x] <= dt[a]], default=-1); mv = S12[i, j] / np.exp(LS[i, j]); gp = rk(GP[k, j] / mv) if k >= 0 else np.full(len(j), np.nan); m_ = (rk(rk(LS[i, j]) + gp) > .67) & (rk(S_[i, j]) > .67); SP[a:b_, j[m_]] = True; near[a] = ((DH[a, j[m_]] >= -.05).sum(), a, b_)
OA = X.OA[:T]; BUY = np.zeros((T, N), bool); BUY[:T - 1] = X.V[1:T] & (OA[1:] > 0) & ~X.LU[1:T] & ~X.OS[1:T]; Uo = U[:T] & odd & BUY; FAR = (DH[:T] < -.2) & BUY & odd


def cool(M):
    tt, kk = np.nonzero(M); last = np.full(N, -999); keep = np.zeros(len(tt), bool)
    for z, (t, k) in enumerate(zip(tt, kk)):
        if t - last[k] > 50: keep[z] = True; last[k] = t
    return tt[keep], kk[keep]


ACT = OKY[:, None]; POOL = {'SP＋離高>20%': SP & FAR & ACT, '全股池＋離高>20%': Uo & FAR & ACT}; E_ = {(p, v): cool(EV[v] & M) for p, M in POOL.items() for v in ('strict', 'loose', 'strict_no', 'nodiv')}
NM = dict(strict='嚴格一買', loose='寬鬆底背馳', strict_no='嚴格版但沒背馳', nodiv='創新低但沒背馳')
print('一、只數次數（奇數、2007～2024-11-24、排除 2013～2014）'); print(f'  SP＋離高>20% 每天平均 {POOL["SP＋離高>20%"][SP.any(1)].sum(1).mean():.0f} 檔')
for (p, v), (t, k) in E_.items():
    y = yrs[t]; lag = t - EV['BD'][t, k]; print(f'  {p}｜{NM[v]}：{len(t)} 次（2007–15 {(y <= 2015).sum()}、2016–24 {(y > 2015).sum()}）、{len(set(k))} 檔、{len(set(t // 21))} 個月；底部到確認中位 {np.median(lag) if len(t) else 0:.0f} 個日曆列、確認時已反彈中位 {np.nanmedian(C_[t, k] / L_[EV["BD"][t, k], k] - 1) * 100 if len(t) else 0:.1f}%')
MAIN = 'strict' if len(E_['SP＋離高>20%', 'strict'][0]) >= 150 else 'loose'; print('  主版本：', NM[MAIN])
if '--count' in sys.argv: sys.exit()

# ── 檢查：截斷資料重算，截斷日以前的訊號必須完全相同（沒有偷看未來）
if '--check' in sys.argv:
    rg0 = np.random.default_rng(1); js = rg0.choice(np.unique(E_['SP＋離高>20%', 'strict'][1]), 12, replace=False); bad = tot = 0
    for j in js:
        ix = np.nonzero(np.isfinite(H_[:, j]) & np.isfinite(L_[:, j]) & np.isfinite(C_[:, j]))[0]; g = lambda m: strokes_events(H_[ix[:m], j].astype(float), L_[ix[:m], j].astype(float), C_[ix[:m], j].astype(float), ix[:m]); full = g(len(ix))
        for m in rg0.integers(400, len(ix), 15): cut = g(m); ref = [e for e in full if e[0] <= ix[m - 1]]; bad += cut != ref; tot += 1
    print(f'  截斷檢查：{tot} 次中不一致 {bad} 次'); sys.exit()

# ── 二、報酬
FW = {}
for h in (20, 50, 250): z = np.full((T, N), np.nan, np.float32); z[:T - h - 1] = OA[h + 1:] / np.where(OA[1:T - h] > 0, OA[1:T - h], np.nan) - 1; FW[h] = z
rec = np.zeros((T, N), bool); cs = np.cumsum((EV['strict'] | EV['loose']).astype(np.int32), 0); rec[:] = (cs - np.vstack([np.zeros((51, N), np.int32), cs[:-51]])[:T]) > 0
rg = np.random.default_rng(228); E0 = {h: np.nanmean(np.where(Uo, FW[h], np.nan), 1) for h in FW}


def bs(v, y):
    q = pd.DataFrame(dict(v=np.asarray(v, float), y=np.asarray(y))).dropna()
    if len(q) < 5: return (np.nan,) * 5
    M = q.groupby('y').v.agg(['sum', 'size']).to_numpy(); z = np.array([M[i].sum(0) for i in rg.integers(0, len(M), (4000, len(M)))]); z = z[:, 0] / z[:, 1]; return q.v.mean(), *np.percentile(z, [2.5, 97.5]), q.v[q.y <= 2015].mean(), q.v[q.y > 2015].mean()


fm = lambda b: f'{b[0] * 100:+.1f}（{b[1] * 100:+.1f}～{b[2] * 100:+.1f}；{b[3] * 100:+.1f}／{b[4] * 100:+.1f}）'


def ctrl(M, h, mn=3): w = np.where(M, FW[h], np.nan); c = np.isfinite(w).sum(1); return np.where(c >= mn, np.nanmean(w, 1), np.nan)


np.seterr(all='ignore'); import warnings; warnings.filterwarnings('ignore'); R = {}
for p, M in POOL.items():
    C1 = {h: ctrl(M & ~rec, h) for h in FW}; C3 = {h: ctrl(SP & BUY & ACT if p[0] == 'S' else Uo & ACT, h) for h in FW}; TL_ = np.where(M & ~rec, np.where(np.isfinite(FW[50]), FW[50] <= -.2, np.nan), np.nan); T1 = np.nanmean(TL_, 1)
    print(f'\n二、{p}（報酬點；括號＝95% 範圍；2007–15／2016–24）')
    for v in ('strict', 'strict_no', 'loose', 'nodiv'):
        t, k = E_[p, v]; y = yrs[t]; print(f'  【{NM[v]}】{len(t)} 次；離高平均 {np.nanmean(DH[t, k]) * 100:.0f}%（同日對照 {np.nanmean([np.nanmean(DH[a][(M & ~rec)[a]]) for a in np.unique(t) if (M & ~rec)[a].any()]) * 100:.0f}%）')
        for h in (20, 50, 250):
            r = FW[h][t, k]; R[p, v, h] = (r, r - C1[h][t], r - C3[h][t], y, t, k); print(f'    {h} 日：贏股池 {fm(bs(r - E0[h][t], y))}｜減對照 1（同日、沒訊號）{fm(bs(r - C1[h][t], y))}｜減{"全部 SP" if p[0] == "S" else "全股池"} {fm(bs(r - C3[h][t], y))}｜中位減對照 {np.nanmedian(r - C1[h][t]) * 100:+.1f}')
        r = FW[50][t, k]; ok = np.isfinite(r) & np.isfinite(T1[t]); print(f'    50 日大跌 ≤−20%：{(r[ok] <= -.2).mean():.1%}（對照 1 {T1[t][ok].mean():.1%}）；大漲 ≥30% {(r[ok] >= .3).mean():.1%}')
P0 = 'SP＋離高>20%'; d50, d250 = (bs(R[P0, MAIN, h][1], R[P0, MAIN, h][3]) for h in (50, 250)); s50 = bs(R[P0, MAIN, 50][2], R[P0, MAIN, 50][3]); r = R[P0, MAIN, 50][0]; C_t = np.where(POOL[P0] & ~rec, np.where(np.isfinite(FW[50]), FW[50] <= -.2, np.nan), np.nan); T1 = np.nanmean(C_t, 1)[R[P0, MAIN, 50][4]]; ok = np.isfinite(r) & np.isfinite(T1)
k1 = min(d50[0], d50[3], d50[4], d250[0], d250[3], d250[4]) > 0; k2 = s50[0] >= 0; k3 = d50[1] > 0; k4 = (r[ok] <= -.2).mean() <= T1[ok].mean(); print(f'\n三、判定（{NM[MAIN]}）：①兩種天期、兩期都較好 {"✓" if k1 else "✗"} ②50 日不輸全部 SP {"✓" if k2 else "✗"} ③50 日範圍不含 0 {"✓" if k3 else "✗"} ④大跌不較多 {"✓" if k4 else "✗"}')
t, k = E_[P0, MAIN]; x = R[P0, MAIN, 50][1]; x2 = R[P0, MAIN, 250][1]; q = pd.DataFrame(dict(y=yrs[t], a=x, b=x2)).groupby('y').agg(n=('a', 'size'), a=('a', 'mean'), b=('b', 'mean')); print('  逐年（次數｜50 日差｜250 日差）：' + '；'.join(f'{y} {int(z.n)}｜{z.a * 100:+.0f}｜{z.b * 100:+.0f}' for y, z in q.iterrows())); print(f'  50 日差為正的年 {(q.a > 0).sum()}／{q.a.notna().sum()}；去掉最好 5 次 {np.nanmean(np.sort(x[np.isfinite(x)])[:-5]) * 100:+.1f}、去掉最差 5 次 {np.nanmean(np.sort(x[np.isfinite(x)])[5:]) * 100:+.1f}')
tx = pd.Series(np.asarray(d.taiex)[:T], dtype=float).ffill(); bear = (tx < tx.rolling(200).mean()).shift(1, fill_value=False).to_numpy(bool); few = np.zeros(T, bool)
for c, a, b_ in near.values(): few[a:b_] = c < 3
print('\n四、副題（嚴格版｜寬鬆版，減對照 1；50 日、250 日）')
for nm, m in (('大盤 200 日線下', bear), ('大盤 200 日線上', ~bear), ('SP 近高不到 3 檔的月份', few), ('其他月份', ~few)):
    o = []
    for v in ('strict', 'loose'): t = R[P0, v, 50][4]; g = m[t]; o.append(f'{NM[v]} {g.sum()} 次 50 日 {fm(bs(R[P0, v, 50][1][g], yrs[t][g]))}、250 日 {fm(bs(R[P0, v, 250][1][g], yrs[t][g]))}、50 日絕對平均 {np.nanmean(R[P0, v, 50][0][g]) * 100:+.1f}%')
    print(f'  {nm}：' + '｜'.join(o))
print('\n五、手算核對 3 筆（主版本）'); t, k = E_[P0, MAIN]
for z in np.random.default_rng(3).choice(len(t), 3, replace=False): a, b = t[z], k[z]; print(f'  {d.sid[b]}：底 {dt[EV["BD"][a, b]].date()} 低 {L_[EV["BD"][a, b], b]:.2f}、確認 {dt[a].date()} 收 {C_[a, b]:.2f}、隔日開盤 {OA[a + 1, b]:.2f}、第 51 日開盤 {OA[a + 51, b] if a + 51 < T else np.nan:.2f} → {FW[50][a, b] * 100:+.1f}%')


# ── 六、看完判定後補的直接比較（觀察）：同樣是「確認反彈的新低底」，有背馳 − 沒背馳（各自減同日股池後相減；年區塊）
print('\n六、有背馳 − 沒背馳（贏股池的差）')
for p in POOL:
    for a_, b_ in (('strict', 'strict_no'), ('loose', 'nodiv')):
        o = []
        for h in (20, 50, 250):
            xa, xb = (R[p, v, h][0] - E0[h][R[p, v, h][4]] for v in (a_, b_)); ya, yb = yrs[R[p, a_, h][4]], yrs[R[p, b_, h][4]]; ys = np.unique(np.r_[ya, yb]); A, B_ = ({y: x[(w == y) & np.isfinite(x)] for y in ys} for x, w in ((xa, ya), (xb, yb))); z = [np.concatenate([A[y] for y in s_]).mean() - np.concatenate([B_[y] for y in s_]).mean() for s_ in (rg.choice(ys, len(ys)) for _ in range(2000))]; g = lambda m, n_: np.nanmean(xa[m(ya)]) - np.nanmean(xb[m(yb)]); o.append(f'{h} 日 {(np.nanmean(xa) - np.nanmean(xb)) * 100:+.1f}（{np.percentile(z, 2.5) * 100:+.1f}～{np.percentile(z, 97.5) * 100:+.1f}；{g(lambda y: y <= 2015, 0) * 100:+.1f}／{g(lambda y: y > 2015, 0) * 100:+.1f}）')
        print(f'  {p}｜{NM[a_]} − {NM[b_]}：' + '、'.join(o))


print('\n七、補查：大盤 200 日線下，四種底各自減對照 1（看優勢是不是背馳帶來的）')
for p in POOL: print(f'  {p}：' + '｜'.join(f'{NM[v]} {bear[R[p, v, 50][4]].sum()} 次 50 日 {fm(bs(R[p, v, 50][1][bear[R[p, v, 50][4]]], yrs[R[p, v, 50][4]][bear[R[p, v, 50][4]]]))}' for v in ('strict', 'strict_no', 'loose', 'nodiv')))
