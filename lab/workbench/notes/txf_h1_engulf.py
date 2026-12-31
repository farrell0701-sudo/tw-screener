"""O-213：60 分 K「長紅吞噬」——大黑 K 之後，紅 K 收盤吃掉黑 K 高點就做多（使用者規則，2026-12-31）
【執行前覆盤，寫於看任何結果之前】
查舊：O-205（同週期、同樣「長紅收盤吃掉前一根高點」，但要先突破再回測 60MA、停損放紅 K 低點）161～183 筆都賠、只勝過 13% 隨機進場。本次不同：不看 60MA、前一根須為大黑 K、停損在紅 K 一半、停利 1R／2R。O-204：順勢＋停利全賠。M-472（股票關鍵 K 棒）隔日進場為負。
資料：主＝TX 全日盤 2017-05-15～2020-12-31（一天 19 根：夜 14、日 5；探索段，2021 年起不讀）。重現＝TX 日盤 2011～2016（一天 5 根；50 根＝10 天，尺度不同，只看方向）。近月連續、換月等比還原，點數成本照當時真實價換算。
訊號：第 t 根黑 K（收<開），實體 > 前 50 根（不含自己）實體的 75 百分位；第 t+1 根紅 K（收>開）且收盤 > 第 t 根最高價。
進場：紅 K 收完的下一分鐘開盤買。停損：紅 K 高低點的中點（使用者說「紅 K 棒一半」，沒寫實體 → 主定義用高低中點；「實體中點」只當檢查）。盤中觸價就賣，成交＝停損價再不利 5 點；跳空越過停損用開盤價再減 5 點。進場價已在停損之下（跳空）→ 不做。
停利：進場價＋1R 或 2R（R＝進場價−停損價），掛限價、碰到成交、不加滑價；同一分鐘兩邊都碰算停損。不設時間出場，可跨日。
成本：手續費 8 元／邊＝來回 1.6 點、期交稅十萬分之四、進場滑價 1 點、停損滑價 5 點（使用者指定）、趨勢結束出場滑價 1 點。
觀察（使用者指定）：①延續：紅 K 之後第一次「收盤跌破前一根低點」為止，撐了幾根（結束那根不算）②攫取率：理論最大獲利＝進場後到延續結束那根收完的最高價−進場價；攫取率＝實際每筆毛利 ÷ 理論最大獲利（報逐筆平均〔夾在 ±100%〕與總和比兩種）；換算風險報酬比＝理論最大獲利 ÷ R，並報實際平均賺 ÷ 平均賠 ③洗出場：停損的單，之後先有 60 分收盤跌破紅 K 最低點＝真失敗；先碰到 1R（2R）＝被洗出場。
我加的觀察（事前列完）：a 對照組：同時段（同一根小時）、前後 60 個交易日內隨機一根收盤後進場，停損與紅 K 低點距離按前 95 根平均振幅換算，其餘出場完全相同，2,000 次；①②③也都對照。b 拆條件：大黑 K＋吞噬／普通黑 K（實體不到 75 百分位）＋吞噬／大黑 K 但沒吞噬。c 換停損：60 分收盤跌破紅 K 低點才出（使用者的失敗定義）、停利價不變；延續結束就出（停損照舊、無停利）。d 分組：收盤在 60MA 之上／之下、日盤／夜盤進場、R 大／小（除以平均振幅）。e 鏡像：長黑吞噬做空。f 賺賠打平需要的勝率。
格數：主 2（1R、2R）；檢查 6（實體中點停損 2、換停損 2、延續結束出場 1、鏡像 2 → 共 7）；其餘為描述。
【判準】「吞噬有用」：1R 或 2R 至少一個同時 ①每筆淨報酬勝過 ≥97.5% 的隨機進場 ②前後半段（2019-01-01 切）淨報酬皆正 ③2011～2016 對隨機的差也 >0。可交易（使用者標準）：淨夏普 >1.5、與 X1＋SP 相關 <0.40、X1＋SP 最差 10% 週平均 >0。
陷阱：無記憶的隨機走勢下，1R 勝率本來就約 50%、2R 約 33%，被停損後「先回到 1R、還沒收破低點」也本來就有三成左右 → 勝率與洗出場比例都要跟對照比，不能單看。多單在多頭段本來就占便宜 → 對照組同期間抵銷。
【小量試跑（隨機 20 次）後補的檢查，標明事後】主規則、標準不變。發現「延續」對吞噬天生有利（紅 K 大 → 低點遠 → 第一根不易跌破），補：f 對照 2＝一樣大的紅 K（停損距離÷平均振幅差 ±25% 內、同為日盤／夜盤、前後 120 個交易日、不是本訊號），各用自己的中點與低點；g 固定看之後 5 根、19 根的報酬與最大漲跌；h「收破低點才停損」也配隨機對照（多頭段放寬停損本來就會變好）；i 訊號落在哪一根小時；j 停損滑價 0 點時的結果。
事前預期：約 200 筆；1R 勝率 47%～52%、淨每筆為負（75%）；勝過隨機 97.5% 的機會 8%；延續中位 2～3 根、與隨機差 <1 根；洗出場 30%～40%、與隨機差不多。"""
import numpy as np, pandas as pd, sys; from pathlib import Path; from numba import njit
LAB = Path(__file__).resolve().parents[2]; TW = Path('/home/claude/tw-data/staged/TaiwanFuturesTX1min'); s_ = pd.read_parquet('/home/claude/tw-data-v1.1.1/staged/TaiwanFuturesFinalSettlementPrice/all.parquet'); s_ = s_[(s_.futures_id == 'TX') & s_.contract_month.astype(str).str.fullmatch(r'\d{6}')]; EX = {str(m): pd.Timestamp(str(d)[:10]) for m, d in zip(s_.contract_month, s_.date)}
def load(y0, y1, a, z, ses, m=60):   # m＝K 棒分鐘數；夜盤 0～840/m−1、日盤接在後面
    assert pd.Timestamp(z) <= pd.Timestamp('2020-12-31'); x = pd.concat([pd.read_parquet(TW / f'{y}.parquet') for y in range(y0, y1 + 1)]); x = x[(x.trade_date >= a) & (x.trade_date <= z) & x.session.isin(ses)].copy(); x['e'] = x.contract_date.map(EX); h = x[x.e > x.trade_date].groupby('trade_date').e.min(); u = x[x.e == x.trade_date.map(h)].sort_values('ts').reset_index(drop=True)
    days = pd.DatetimeIndex(sorted(u.trade_date.unique())); last = x.sort_values('ts').groupby(['trade_date', 'contract_date']).close.last(); hc = u.groupby('trade_date').contract_date.first(); F = {days[0]: 1.}
    for p, q in zip(days[:-1], days[1:]): F[q] = F[p] * (last[(p, hc[p])] / last[(p, hc[q])] if hc[p] != hc[q] else 1.)
    f = u.trade_date.map(F).to_numpy(float); mi = (u.ts.dt.hour * 60 + u.ts.dt.minute).to_numpy(); ng = (u.session == 'night').to_numpy(); b = np.where(ng, np.minimum(((mi - 900) % 1440) // m, 840 // m - 1), 840 // m + np.minimum((mi - 525) // m, 300 // m - 1)); d = days.get_indexer(u.trade_date); M = [np.ascontiguousarray(u[k].to_numpy(float) * f) for k in ('open', 'high', 'low', 'close')]
    key = d * 100 + b; bs = np.r_[0, np.nonzero(np.diff(key))[0] + 1]; be = np.r_[bs[1:] - 1, len(key) - 1]; B = dict(O=M[0][bs], H=np.maximum.reduceat(M[1], bs), L=np.minimum.reduceat(M[2], bs), C=M[3][be]); A = pd.Series(B['H'] - B['L']).rolling(5 * (1140 // m)).mean().to_numpy()
    return dict(M=M, f=f, d=d, days=days, ts=u.ts.to_numpy(), bs=bs, be=be, b=b[bs], bd=d[bs], A=A, **B, bar=np.repeat(np.arange(len(bs)), be - bs + 1))
@njit(cache=True)
def sim(mo, mh, ml, mc, be, bar, HC, i0, p, stop, low, tgt, mode, slip, slip1, kc):
    """多單（空單先鏡像）。mode 0 觸價停損；1 收盤跌破 low 才出；kc>=0：延續結束那根收完就出（無停利）。回傳 出場分鐘、毛價、類型(1停利 -1停損 0結束)"""
    n = len(mo)
    for i in range(i0, n - 1):
        if mode == 0:
            if ml[i] <= stop:
                q = stop if (i == i0 or mo[i] > stop) else mo[i]; return i, q - slip, -1
        if kc < 0 and mh[i] >= tgt: return i, (tgt if (i == i0 or mo[i] < tgt) else mo[i]), 1
        k = bar[i]
        if i == be[k]:
            if mode == 1 and HC[k] < low: return i + 1, mo[i + 1] - slip1, -1
            if kc >= 0 and k == kc: return i + 1, mo[i + 1] - slip1, 0
    return n - 1, mc[n - 1], 0
@njit(cache=True)
def after(mh, be, bar, HC, i, low, tgt):   # 停損之後：1 先碰停利價（被洗）、-1 先收破紅K低點（真失敗）、0 未定
    n = len(mh); st = i
    while i < n:
        if i > st and mh[i] >= tgt: return 1
        k = bar[i]
        if i == be[k] and HC[k] < low: return -1
        i += 1
    return 0
def mirror(D): m = D['M']; E = dict(D); E['M'] = [-m[0], -m[2], -m[1], -m[3]]; E.update(O=-D['O'], H=-D['L'], L=-D['H'], C=-D['C']); return E
def prep(D):
    O, H, L, C = D['O'], D['H'], D['L'], D['C']; bd = np.abs(C - O); q = pd.Series(bd).rolling(50).quantile(.75).shift(1).to_numpy(); n = len(C); end = np.full(n, -1); nxt = -1   # end[t]：t 之後第一根收盤跌破前一根低點
    br = np.r_[False, C[1:] < L[:-1]]
    for t in range(n - 1, -1, -1): end[t] = nxt; nxt = t if br[t] else nxt
    blk = (C < O) & (bd > q); wk = (C < O) & (bd <= q); eng = np.r_[False, (C[1:] > O[1:]) & (C[1:] > H[:-1])]; p1 = lambda v: np.r_[False, v[:-1]]; ok = np.zeros(n, bool); ok[150:n - 40] = True; ok &= end >= 0
    D.update(end=end, sig=np.nonzero(p1(blk) & eng & ok)[0], weak=np.nonzero(p1(wk) & eng & ok)[0], noeng=np.nonzero(p1(blk) & ~eng & ok)[0], ok=ok, ma=pd.Series(C).rolling(60).mean().to_numpy()); return D
def run(D, T, sd, lw, k=None, mode=0, trend=False, sgn=1):
    """T 訊號根、sd＝停損距紅K收盤、lw＝紅K低點距收盤（價格單位）。k＝停利倍數"""
    m = D['M']; r = []
    for t, a, l in zip(T, sd, lw):
        i0 = D['be'][t] + 1; g = D['f'][i0]; p0 = m[0][i0]; st = D['C'][t] - a; low = D['C'][t] - l; R = p0 - st
        if R <= 0: continue
        p = p0 + g * 1.; tg = p0 + (k or 0) * R; x, q, ty = sim(*m, D['be'], D['bar'], D['C'], i0, p0, st, low, tg, mode, 5. * g, 1. * g, D['end'][t] if trend else -1); raw = abs(p0) / g; e = D['end'][t]; mfe = m[1][i0:D['be'][e] + 1].max() - p0; w = after(m[1], D['be'], D['bar'], D['C'], x, low, tg) if (ty == -1 and mode == 0 and not trend) else 9
        r.append((t, i0, x, ty, (q - p) / abs(p0) * 100 - (1.6 / raw + 4e-5) * 100, (q - p0) / abs(p0) * 100, R / abs(p0) * 100, R / g, mfe / R, (q - p0) / R, w, e - t - 1, raw))
    return pd.DataFrame(r, columns='t i0 x ty net gross Rp Rpt mfeR gR w dur raw'.split())
def stat(q): W, S = q.net > 0, q.net <= 0; return dict(筆=len(q), 勝率=W.mean() * 100, 毛R=q.gR.mean(), 每筆毛=q.gross.mean(), 每筆淨=q.net.mean(), 賺賠比=q.net[W].mean() / -q.net[S].mean() if W.any() and S.any() else np.nan, 合計淨=q.net.sum(), 抱小時=float(np.nan))
def rnd(D, T, sd, lw, rng, N, cells):
    """隨機進場：同一根小時、前後 60 個交易日內；距離按平均振幅換算"""
    by = {b: np.nonzero(D['ok'] & (D['b'] == b))[0] for b in np.unique(D['b'])}; J = np.zeros((N, len(T)), int)
    for i, t in enumerate(T): c = by[D['b'][t]]; c = c[(np.abs(D['bd'][c] - D['bd'][t]) <= 60) & (c != t)]; J[:, i] = rng.choice(c, N)
    out = {c: [] for c in cells}
    for z in range(N):
        j = J[z]; s = D['A'][j] / D['A'][T]
        for c, kw in cells.items(): q = run(D, j, sd * s, lw * s, **kw); fl = q[q.w != 9]; out[c].append((q.net.mean(), (q.net > 0).mean() * 100, q.gR.mean(), q.mfeR.mean(), q.mfeR.median(), q.dur.mean(), (fl.w == 1).mean() * 100 if len(fl) else np.nan, q.gR.sum() / q.mfeR.clip(lower=0).sum() * 100, (q.mfeR >= 1).mean() * 100, (q.mfeR >= 2).mean() * 100, q.dur.median(), q.gross.mean()))
    return {c: np.array(v) for c, v in out.items()}
def wboot(v, w, rng, B=2000):   # 以週為單位重抽
    _, c = np.unique(w, return_inverse=True); S, N_ = np.bincount(c, v), np.bincount(c); k = rng.integers(0, len(S), (B, len(S))); return S[k].sum(1) / N_[k].sum(1)
COL = ['每筆淨', '勝率', '毛R', '理論最大R', '理論最大R中位', '延續平均', '洗出場%', '攫取率總和', '達1R%', '達2R%', '延續中位', '每筆毛']
if __name__ == '__main__':
    pd.set_option('display.width', 250); pd.set_option('display.unicode.east_asian_width', True); rng = np.random.default_rng(213); N = 2000 if len(sys.argv) < 2 else int(sys.argv[1]); X = pd.read_pickle(LAB / 'cache/x1sp_daily.pkl')['組合']
    SETS = [('主：全日盤 2017-05～2020', load(2017, 2020, '2017-05-15', '2020-12-31', ['day', 'night']), '2019-01-01'), ('重現：日盤 2011～2016', load(2011, 2016, '2011-01-01', '2016-12-31', ['day']), '2014-01-01')]; CELL = {'1R': dict(k=1), '2R': dict(k=2)}
    for nm, D0, cut in SETS:
        for side in ('多', '空'):
            D = prep(dict(D0) if side == '多' else mirror(D0)); T = D['sig']; C, H, L, O = D['C'], D['H'], D['L'], D['O']; sd = C[T] - (H[T] + L[T]) / 2; lw = C[T] - L[T]; yrs = len(D['days']) / 246; print(f'\n================ {nm}｜{"長紅吞噬做多" if side == "多" else "鏡像：長黑吞噬做空"}｜小時K {len(C)} 根、訊號 {len(T)} 次（一年 {len(T) / yrs:.0f}）')
            Q = {c: run(D, T, sd, lw, **kw) for c, kw in CELL.items()}; q = Q['1R']; print(f'跳空越過停損不做 {len(T) - len(q)}；R 中位 {q.Rpt.median():.0f} 點（{q.Rp.median():.2f}%）、25～75 百分位 {q.Rpt.quantile(.25):.0f}～{q.Rpt.quantile(.75):.0f} 點')
            for c, k in (('1R', 1), ('2R', 2)): r = Q[c].Rpt; cL = 5 + 1 + 1.6 + Q[c].raw * 4e-5; cW = 1 + 1.6 + Q[c].raw * 4e-5; print(f'  {c} 打平勝率（中位 R）{np.median((r + cL) / ((k + 1) * r + cL - cW)) * 100:.0f}%（不計成本 {100 / (k + 1):.0f}%）')
            RN = rnd(D, T, sd, lw, rng, N if side == '多' else N // 4, CELL); hf = np.asarray(D['days'] < cut)
            for c in CELL:
                q = Q[c]; z = RN[c]; fl = q[q.w != 9]; me = [q.net.mean(), (q.net > 0).mean() * 100, q.gR.mean(), q.mfeR.mean(), q.mfeR.median(), q.dur.mean(), (fl.w == 1).mean() * 100, q.gR.sum() / q.mfeR.clip(lower=0).sum() * 100, (q.mfeR >= 1).mean() * 100, (q.mfeR >= 2).mean() * 100, q.dur.median(), q.gross.mean()]
                print(f'【{c}】'); print(pd.DataFrame(dict(項目=COL, 吞噬=me, 隨機平均=np.nanmean(z, 0), 隨機5=np.nanquantile(z, .05, 0), 隨機95=np.nanquantile(z, .95, 0), 勝過隨機=[(z[:, i] < me[i]).mean() * 100 for i in range(len(COL))])).round(3).to_string(index=False))
                a = hf[D['d'][q.i0]]; cap = (q.gR / q.mfeR.where(q.mfeR > 0)).clip(-1, 1); st = stat(q); dly = np.bincount(D['d'][q.x], q.net / 100, len(D['days'])); sh = dly.mean() / dly.std() * 246 ** .5; bx = X.reindex(D['days']).fillna(0).to_numpy(); wk = pd.Series(D['days']).dt.to_period('W').astype(str).to_numpy(); w1, bw = pd.Series(dly).groupby(wk).sum(), pd.Series(bx).groupby(wk).sum(); y = D['days'].year.to_numpy()[D['d'][q.i0]]; eq = np.cumprod(1 + dly); boot = wboot(q.net.to_numpy(), wk[D['d'][q.i0]], rng)
                print(f'  筆 {len(q)}、賺賠比 {st["賺賠比"]:.2f}、每筆淨 {q.net.mean():+.3f}%（95% {np.quantile(boot, .025):+.3f}～{np.quantile(boot, .975):+.3f}）、合計 {q.net.sum():+.1f}%、前半 {q.net[a].mean():+.3f}／後半 {q.net[~a].mean():+.3f}；攫取率逐筆平均 {cap.mean() * 100:.0f}%、中位 {cap.median() * 100:.0f}%；抱 中位 {np.median((D["ts"][q.x] - D["ts"][q.i0]) / np.timedelta64(1, "h")):.1f} 小時；淨夏普 {sh:.2f}、回撤 {(eq / np.maximum.accumulate(eq) - 1).min() * 100:.1f}%、與X1＋SP相關 {np.corrcoef(dly, bx)[0, 1]:+.2f}、X1＋SP最差10%週 {w1[bw <= bw.quantile(.1)].mean() * 100:+.2f}%；分年淨 {dict((int(k), round(float(v), 1)) for k, v in q.net.groupby(y).sum().items())}')
                print(f'  停損 {len(fl)} 筆：被洗 {(fl.w == 1).sum()}、真失敗 {(fl.w == -1).sum()}、未定 {(fl.w == 0).sum()}')
            q = Q['1R']; print('延續根數分布 %', {k: round(float(v), 0) for k, v in zip(['0', '1', '2', '3～5', '6～10', '>10'], np.histogram(q.dur, [0, 1, 2, 3, 6, 11, 1e9])[0] / len(q) * 100)}, '最長', q.dur.max()); 
            if side == '多':
                rows = []; add = lambda n_, q_: rows.append(dict(格=n_, **{k: v for k, v in stat(q_).items() if k != '抱小時'}, R點=q_.Rpt.median(), 延續=q_.dur.mean(), 達1R=(q_.mfeR >= 1).mean() * 100, 攫取總和=q_.gR.sum() / q_.mfeR.clip(lower=0).sum() * 100))
                bd = C[T] - (O[T] + C[T]) / 2; [add(f'停損＝實體中點 {c}', run(D, T, bd, lw, **kw)) for c, kw in CELL.items()]; [add(f'收破紅K低點才停損 {c}', run(D, T, sd, lw, mode=1, **kw)) for c, kw in CELL.items()]; add('延續結束就出（無停利）', run(D, T, sd, lw, trend=True))
                for n_, S in (('普通黑K＋吞噬', D['weak']), ('大黑K沒吞噬', D['noeng'])):
                    a_ = (C[S] - (H[S] + L[S]) / 2) if '普通' in n_ else D['A'][S] * np.median(sd / D['A'][T]); l_ = (C[S] - L[S]) if '普通' in n_ else D['A'][S] * np.median(lw / D['A'][T]); [add(f'{n_} {c}', run(D, S, a_, l_, **kw)) for c, kw in CELL.items()]
                up = C[T] > D['ma'][T]; dy = D['b'][T] >= 13; big = sd / D['A'][T] > np.median(sd / D['A'][T])
                for n_, g in (('60MA 之上', up), ('60MA 之下', ~up), ('日盤時段進場', dy), ('夜盤時段進場', ~dy), ('R 大的一半', big), ('R 小的一半', ~big)):
                    if g.sum() > 5: [add(f'{n_} {c}', run(D, T[g], sd[g], lw[g], **kw)) for c, kw in CELL.items()]
                print(pd.DataFrame(rows).round(3).to_string(index=False)); i = [3, len(q) // 2]; 
                for v in i: r = q.iloc[v]; t = int(r.t); g = D['f'][int(r.i0)]; pr = lambda x_: round(float(x_ / g)); print('抽查', str(D['ts'][D['bs'][t - 1]])[:16], '黑K 開高低收', [round(float(D[k][t - 1] / D['f'][D['bs'][t - 1]])) for k in 'OHLC'], '紅K', [pr(D[k][t]) for k in 'OHLC'], '進', str(D['ts'][int(r.i0)])[:16], pr(D['M'][0][int(r.i0)]), '停損', pr((H[t] + L[t]) / 2), '出', str(D['ts'][int(r.x)])[:16], {1: '停利', -1: '停損', 0: '結束'}[int(r.ty)], '毛點', round(float(r.gR * r.Rpt), 1), '淨%', round(float(r.net), 3), '延續', int(r.dur), '理論最大點', round(float(r.mfeR * r.Rpt)))
    print('\n================ 事後補的檢查（主樣本，多單）'); D = prep(dict(SETS[0][1])); T = D['sig']; C, H, L, O, A = D['C'], D['H'], D['L'], D['O'], D['A']; sd = C[T] - (H[T] + L[T]) / 2; lw = C[T] - L[T]; q1, q2 = run(D, T, sd, lw, k=1), run(D, T, sd, lw, k=2)
    print('i 訊號根落在哪個小時（根號 0＝15:00、13＝04:00、14＝08:45）', {int(k): int(v) for k, v in zip(*np.unique(D['b'][T], return_counts=True))}, '黑K實體中位點', round(float(np.median((np.abs(C - O) / D['f'][D['bs']])[T - 1])), 1), '紅K振幅中位點', round(float(np.median(((H - L) / D['f'][D['bs']])[T])), 1))
    for c, q in (('1R', q1), ('2R', q2)): ns = q.gR + np.where(q.ty == -1, 5 / q.Rpt, 0); print(f'j {c} 停損滑價 0：毛 {ns.mean():+.3f}R、每筆淨 {(q.net + np.where(q.ty == -1, 5 / q.raw * 100, 0)).mean():+.3f}%；滑價 5 點平均吃掉 {np.where(q.ty == -1, 5 / q.Rpt, 0).mean():.3f}R')
    bars = np.r_[False, (C[1:] > O[1:])] & D['ok']; bars[T] = False; ca = np.nonzero(bars & (C - (H + L) / 2 > 0))[0]; ra = (C[ca] - (H[ca] + L[ca]) / 2) / A[ca]; dyb = lambda v: D['b'][v] >= 14; pool = [ca[(np.abs(ra / (sd[i] / A[t]) - 1) <= .25) & (np.abs(D['bd'][ca] - D['bd'][t]) <= 120) & (dyb(ca) == dyb(t))] for i, t in enumerate(T)]; has = np.array([len(z) > 0 for z in pool]); print('f 一樣大的紅K：配得到', int(has.sum()), '／', len(T), '，候選中位', int(np.median([len(z) for z in pool])))
    fw = lambda t, h: np.c_[(C[t + h] / C[t] - 1) * 100 if h else 0]
    def fix(t): r = []; [r.extend(((C[t + h] / C[t] - 1).mean() * 100, np.mean([(H[a + 1:a + h + 1].max() / C[a] - 1) for a in t]) * 100, np.mean([(L[a + 1:a + h + 1].min() / C[a] - 1) for a in t]) * 100)) for h in (5, 19)]; return r
    Th = T[has]; ph = [z for z in pool if len(z)]; m1, m2 = run(D, Th, sd[has], lw[has], k=1), run(D, Th, sd[has], lw[has], k=2); summ = lambda a, b, t: [a.net.mean(), (a.net > 0).mean() * 100, b.net.mean(), (b.net > 0).mean() * 100, a.dur.mean(), a.dur.median(), a.mfeR.mean(), a.mfeR.median(), (a.mfeR >= 1).mean() * 100, (a.mfeR >= 2).mean() * 100, (a.w[a.w != 9] == 1).mean() * 100, (b.w[b.w != 9] == 1).mean() * 100] + fix(t); me = summ(m1, m2, Th); Z = []
    for _ in range(1000): t = np.array([rng.choice(z) for z in ph]); a_, l_ = C[t] - (H[t] + L[t]) / 2, C[t] - L[t]; Z.append(summ(run(D, t, a_, l_, k=1), run(D, t, a_, l_, k=2), t))
    Z = np.array(Z); NM = ['1R 每筆淨', '1R 勝率', '2R 每筆淨', '2R 勝率', '延續平均', '延續中位', '理論最大R平均', '理論最大R中位', '達1R%', '達2R%', '1R洗出場%', '2R洗出場%', '後5根報酬%', '後5根最大漲%', '後5根最大跌%', '後19根報酬%', '後19根最大漲%', '後19根最大跌%']; print(pd.DataFrame(dict(項目=NM, 吞噬=me, 同大小紅K=np.nanmean(Z, 0), 低5=np.nanquantile(Z, .05, 0), 高95=np.nanquantile(Z, .95, 0), 勝過=(Z < np.array(me)).mean(0) * 100)).round(3).to_string(index=False))
    W = {'收破低點才停損 1R': dict(k=1, mode=1), '收破低點才停損 2R': dict(k=2, mode=1)}; RW = rnd(D, T, sd, lw, rng, 1000, W); wk = pd.Series(D['days']).dt.to_period('W').astype(str).to_numpy(); hf = np.asarray(D['days'] < '2019-01-01')
    for c, kw in W.items(): q = run(D, T, sd, lw, **kw); z = RW[c]; bt = wboot(q.net.to_numpy(), wk[D['d'][q.i0]], rng); a = hf[D['d'][q.i0]]; dly = np.bincount(D['d'][q.x], q.net / 100, len(D['days'])); print(f'h {c}：每筆淨 {q.net.mean():+.3f}%（95% {np.quantile(bt, .025):+.3f}～{np.quantile(bt, .975):+.3f}）、隨機 {z[:, 0].mean():+.3f}%、勝過隨機 {(z[:, 0] < q.net.mean()).mean() * 100:.0f}%；前半 {q.net[a].mean():+.3f}／後半 {q.net[~a].mean():+.3f}；勝率 {(q.net > 0).mean() * 100:.0f}%（隨機 {z[:, 1].mean():.0f}%）；最慘一筆 {q.net.min():.2f}%；淨夏普 {dly.mean() / dly.std() * 246 ** .5:.2f}；賠的平均 {q.gR[q.net <= 0].mean():.2f}R')
