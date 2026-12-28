"""觀察 O-202：台指期小時 K × 60MA 順勢（使用者 2026-12-28 規則），全日盤（日＋夜）
【執行前覆盤，寫於看結果之前】
使用者原文：60MA 向上且價格從均線下方突破 → 收盤價做多，直到價格跌破 60MA；收盤超過 60MA 1% 以上不做。空單反之。
測試期（使用者決定全日盤）：**探索 2017-05-15～2020-12-31；確認 2021～2024-11-24（只看一次）；保留集 2024-11-25～2026-11-13。本程式只讀 2017～2020 的檔。**
舊紀錄：M-463（200 日線）、M-464（EMA12／200）、M-465（SMA14／28）日線順勢確認段皆未勝一直做多；O-200 台指期 1～3 日無延續、5 日略反轉；小時 K 沒測過。
K 棒：夜盤 15:00 起每 60 分一根（14 根）、日盤 08:45 起每 60 分一根（5 根），一天 19 根 → 60MA 約 3 個交易日。
合約：到期日在當天之後的最近月（結算前一天日盤收盤換月）；價格用同合約報酬連續調整（換月價差不算損益）；換月時有部位多收一次來回成本。
定義：MA＝含本根的 60 根收盤平均；向上＝MA > 前一根 MA。
  做多：前一根收盤 ≤ 前一根 MA、本根收盤 > MA、MA 向上、收盤 ≤ MA×1.01 → 本根收盤價買進；出場：之後任一根收盤 < MA，以該收盤價賣出。做空對稱。同一根可以先出再反手。
  「跌破」用小時收盤認定（主）；盤中碰到就出＝檢查。會留倉過夜。1 倍。
成本：每邊 1.8 點（手續費 0.8＋滑價 1）＋期交稅十萬分之二。
檢查（事前列完 7 個，不挑最好的）：MA 48、MA 72、不設 1% 上限、上限 0.5%、不看均線方向、盤中碰線就出、改下一分鐘開盤成交。
合格（使用者標準，全過才打開確認段）：①淨夏普 >1.5 ②與 X1＋SP 日相關 <0.40 ③X1＋SP 最差 10% 週平均為正；另需前後半皆正、勝過 95% 的「部位整段平移」隨機對照。
事前預期：每年 100～200 筆、勝率 25%～35%、淨夏普 −0.5～+0.5；全過機率約 3%。"""
import numpy as np, pandas as pd
from pathlib import Path
LAB = Path(__file__).resolve().parents[2]; TW = Path('/home/claude/tw-data/staged'); END_ = pd.Timestamp('2020-12-31')
x = pd.concat([pd.read_parquet(TW / f'TaiwanFuturesTX1min/{y}.parquet') for y in range(2017, 2021)]); x = x[(x.trade_date <= END_) & (x.trade_date >= '2017-05-01')]; assert x.ts.max() <= pd.Timestamp('2020-12-31 13:45')
s = pd.read_parquet(TW / 'TaiwanFuturesFinalSettlementPrice/all.parquet'); s = s[(s.futures_id == 'TX') & s.contract_month.astype(str).str.fullmatch(r'\d{6}')]; EX = {str(m): pd.Timestamp(str(d)[:10]) for m, d in zip(s.contract_month, s.date)}
x['exp'] = x.contract_date.map(EX); assert x.exp.notna().all(); h = x[x.exp > x.trade_date].groupby('trade_date').exp.min(); u = x[x.exp == x.trade_date.map(h)].sort_values('ts').copy()
days = pd.DatetimeIndex(sorted(u.trade_date.unique())); last = x.sort_values('ts').groupby(['trade_date', 'contract_date']).close.last(); hc = u.groupby('trade_date').contract_date.first(); F = {days[0]: 1.}; roll = set()
for a, b in zip(days[:-1], days[1:]):
    f = 1.
    if hc[a] != hc[b]: f = last[(a, hc[a])] / last[(a, hc[b])]; roll.add(b)
    F[b] = F[a] * f
u['f'] = u.trade_date.map(F); mi = u.ts.dt.hour * 60 + u.ts.dt.minute; night = (u.session == 'night').to_numpy(); u['b'] = np.where(night, ((mi - 900) % 1440) // 60, 14 + np.minimum((mi - 525) // 60, 4)); g = u.groupby(['trade_date', 'b'], sort=True)
K = g.agg(ts=('ts', 'first'), te=('ts', 'last'), raw=('close', 'last'), o=('open', 'first'), h=('high', 'max'), l=('low', 'min'), f=('f', 'first')).reset_index(); K = K.sort_values('ts').reset_index(drop=True)
for c in ('raw', 'o', 'h', 'l'): K[c] = K[c].astype(float)
K['c'] = K.raw * K.f; K['oa'] = K.o * K.f; K['ha'] = K.h * K.f; K['la'] = K.l * K.f; assert (np.diff(K.ts.to_numpy()) > np.timedelta64(0)).all()
start = pd.Timestamp('2017-05-15'); D = days[days >= start]; print('K 棒', len(K), '｜夜盤開始後每日根數 中位', int(K[K.trade_date > '2017-05-16'].groupby('trade_date').size().median()), '｜交易日', len(D), str(D[0])[:10], str(D[-1])[:10], '｜換月', len([r for r in roll if r >= start]))
c, oa, raw = K.c.to_numpy(), K.oa.to_numpy(), K.raw.to_numpy(); isroll = K.trade_date.isin(roll).to_numpy() & ~K.trade_date.duplicated().to_numpy(); td = K.trade_date.to_numpy(); side = 1.8 / raw + 2e-5
def sim(n=60, cap=.01, slope=True, touch=False, nxt=False):
    ma = pd.Series(c).rolling(n).mean().to_numpy(); N = len(c); pnl = np.zeros(N); cst = np.zeros(N); posv = np.zeros(N); pos = 0; T = []; e = None
    for t in range(n + 1, N):
        # 本根：前一根收盤以來的損益
        ref = c[t - 1]; px = c[t]; pend = None
        if isroll[t] and pos: cst[t] += 2 * side[t]
        if touch and pos:                                   # 盤中碰前一根均線就出
            m = ma[t - 1]; hitp = (min(m, oa[t]) if K.la[t] <= m else None) if pos > 0 else (max(m, oa[t]) if K.ha[t] >= m else None)
            if hitp is not None: pnl[t] += pos * (hitp / ref - 1); cst[t] += side[t]; T.append((e[0], t, pos, pos * (hitp / e[1] - 1))); pos = 0
        pnl[t] += pos * (px / ref - 1); posv[t] = pos
        new = pos
        if pos > 0 and px < ma[t] or pos < 0 and px > ma[t]: new = 0
        if new == 0:
            up, dn = ma[t] > ma[t - 1], ma[t] < ma[t - 1]
            if c[t - 1] <= ma[t - 1] and px > ma[t] and (up or not slope) and px <= ma[t] * (1 + cap): new = 1
            elif c[t - 1] >= ma[t - 1] and px < ma[t] and (dn or not slope) and px >= ma[t] * (1 - cap): new = -1
        if new != pos and td[t] >= np.datetime64(start) and t < N - 1:
            fill = oa[t + 1] if nxt else px; adj = fill / px - 1        # 下一分鐘開盤成交：差額記在本根
            pnl[t] += (pos - new) * adj
            if pos: cst[t] += side[t]; T.append((e[0], t, pos, pos * (fill / e[1] - 1)))
            if new: cst[t] += side[t]; e = (t, fill)
            pos = new
    d = lambda v: pd.Series(v).groupby(td).sum().reindex(D).fillna(0).to_numpy(); return d(pnl), d(pnl - cst), T, posv
sh = lambda v: v.mean() / v.std() * 246 ** .5; eq = lambda v: np.cumprod(1 + v); mdd = lambda v: (eq(v) / np.maximum.accumulate(np.r_[1, eq(v)])[1:] - 1).min(); ann = lambda v: eq(v)[-1] ** (246 / len(v)) - 1
B = pd.read_pickle(LAB / 'cache/x1sp_daily.pkl')['組合'].reindex(D).fillna(0).to_numpy(); wk = pd.Series(D).dt.to_period('W').astype(str).to_numpy(); w = lambda v: pd.Series(np.log1p(v)).groupby(wk).sum(); bw = w(B); worst = bw <= bw.quantile(.1); hf = np.arange(len(D)) < len(D) // 2; cri = np.asarray((D >= '2020-02-01') & (D <= '2020-04-30'))
def show(nm, r, full=False):
    G, Nn, T, P = r; R = np.array([z[3] for z in T]) * 100; s_ = np.array([z[2] for z in T]); q = dict(規則=nm, 筆=len(R), 勝率=(R > 0).mean() * 100, 每筆毛=R.mean(), 毛夏普=sh(G), 淨夏普=sh(Nn), 年化=ann(Nn) * 100, 回撤=mdd(Nn) * 100, 前半=sh(Nn[hf]), 後半=sh(Nn[~hf]), 去20年2到4月=sh(Nn[~cri]), 多每筆=R[s_ > 0].mean(), 空每筆=R[s_ < 0].mean(), 相關=np.corrcoef(Nn, B)[0, 1], 最差週=np.expm1(w(Nn)[worst]).mean() * 100); return q
main = sim(); V = [('主規則', main)] + [(n, sim(**k)) for n, k in (('MA48', dict(n=48)), ('MA72', dict(n=72)), ('不設上限', dict(cap=9)), ('上限0.5%', dict(cap=.005)), ('不看均線方向', dict(slope=False)), ('盤中碰線就出', dict(touch=True)), ('下一分鐘開盤成交', dict(nxt=True)))]
al = pd.Series(np.r_[0, c[1:] / c[:-1] - 1]).groupby(td).sum().reindex(D).fillna(0).to_numpy(); pd.set_option('display.width', 260); pd.set_option('display.unicode.east_asian_width', True); T_ = pd.DataFrame([show(*v) for v in V]); print(T_.round(2).to_string(index=False)); print(f'一直做多：年化 {ann(al):.1%} 夏普 {sh(al):.2f} 回撤 {mdd(al):.1%}；與 X1＋SP 相關 {np.corrcoef(al, B)[0, 1]:.2f}')
G, Nn, T, P = main; R = np.array([z[3] for z in T]) * 100; hold = np.array([z[1] - z[0] for z in T]); y = np.asarray(D.year); print('\n主規則：每年筆數', round(len(R) / (len(D) / 246)), '｜賺的平均 %.2f%%、賠的平均 %.2f%%｜持有根數 中位 %d、平均 %.1f｜最好 5 筆占毛利 %.0f%%｜在場比例 多 %.0f%% 空 %.0f%%' % (R[R > 0].mean(), R[R <= 0].mean(), np.median(hold), hold.mean(), np.sort(R)[-5:].sum() / R[R > 0].sum() * 100, (P > 0).mean() * 100, (P < 0).mean() * 100)); print('分年淨報酬', {int(a): f'{np.prod(1 + Nn[y == a]) - 1:+.1%}' for a in np.unique(y)}, '｜一年成本', f'{(G - Nn).sum() / (len(D) / 246):.1%}'); print('最差 10% 週', int(worst.sum()), '週，X1＋SP 平均', f'{np.expm1(bw[worst]).mean():.1%}')
rr = np.r_[0, c[1:] / c[:-1] - 1]; k0 = int(np.argmax(td >= np.datetime64(start))); p_, r_ = P[k0:], rr[k0:]; rng = np.random.default_rng(202); bs = (p_ * r_); z0 = bs.mean() / bs.std(); sf = np.array([(lambda q: q.mean() / q.std())(np.roll(p_, int(j)) * r_) for j in rng.integers(200, len(p_) - 200, 2000)]); print(f'部位平移對照：真實毛表現勝過 {(sf < z0).mean():.0%} 的隨機平移')
m = T_.iloc[0]; J = [m.淨夏普 > 1.5, m.相關 < .4, m.最差週 > 0, m.前半 > 0 and m.後半 > 0, (sf < z0).mean() >= .95]; print('合格 ①夏普②相關③互補④兩半⑤勝隨機', ['✓' if a else '✗' for a in J])
ma = pd.Series(c).rolling(60).mean().to_numpy()
for z in (T[50], T[400] if len(T) > 400 else T[-5]): print('抽查', '多' if z[2] > 0 else '空', K.te[z[0]], '進', round(raw[z[0]]), '均線', round(ma[z[0]] / K.f[z[0]]), '前根收', round(c[z[0] - 1] / K.f[z[0]]), '前根均線', round(ma[z[0] - 1] / K.f[z[0]]), '｜出', K.te[z[1]], round(raw[z[1]]), '均線', round(ma[z[1]] / K.f[z[1]]), f'{z[3] * 100:+.2f}%')
