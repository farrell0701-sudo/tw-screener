"""觀察 O-201：台指期日內三種機制的探索（接 O-200；使用者 2026-12-28 決定的合格標準：淨夏普 >1.5、與 X1＋SP 相關 <0.40、X1＋SP 最差 10% 週平均為正）
【執行前覆盤，寫於看任何分鐘報酬之前】
舊紀錄：rq「開盤區間／日內動能／分鐘」無測試；O-200 只用日線。
切分：**只讀 2011～2016 的檔案（探索）**；2017～2024-11-24 確認（只看一次、最多 2 個規則）、2024-11-25～2026-11-13 保留集，本程式不開這些檔。
資料：tw-data staged/TaiwanFuturesTX1min 日盤；合約＝到期日在當天之後的最近月（結算日改用下月，避開 13:30 提早收盤）；缺分鐘用前一分鐘收盤補。前收＝同一合約前一交易日最後一分鐘收盤。
執行：訊號用第 k 分鐘收盤，**下一分鐘開盤進場**，13:44 該分鐘收盤出場，不留倉（O-200：漂移在隔夜，空單只做日盤）。1 倍、每天最多一筆。
成本：微台來回 3.6 點＋期交稅十萬分之二×2（當時指數約 8,500 → 約 0.046%）；另列「現在指數水準」約 0.02% 的敏感度，不當判準。
格子（事前列完，共 22 格，不增加）：
 H1 日內動能（10 格）：訊號 a 前收→09:15、b 08:45 開→09:15、c 前收→13:15；做同方向。
    結果：最後半小時（a、b、c）、09:16→收盤（a、b）＝5；各有「全部」與「只做訊號大於過去 60 日中位的日子」＝10
 H2 開盤區間突破（6 格）：前 15／30／60 分鐘的高低點，之後第一次收盤突破就順勢進場；無停損、或碰到區間另一端停損
 H3 盤中大漲大跌（6 格）：相對前收第一次達到 ±1%、±1.5%、±2%（08:45～13:00 之間）→ 順勢到收盤（跌的做空、漲的做多）；延續為正、反彈為負
輸出：次數、每次毛／淨%、t、淨夏普（含沒交易的日子＝0）、多空各自、2011–13｜2014–16、與 X1＋SP 日相關、X1＋SP 最差 10% 週的平均。
運氣範圍：每天隨機翻轉正負（22 格同一天用同一個翻轉，保留彼此相關）2,000 次，取「22 格中最高的毛夏普」95 百分位。
提名（事前固定）：淨夏普 >1.5、兩半都為正、毛夏普超過運氣範圍、相鄰參數同號 → 才去確認（最多 2 個）。淨夏普 1.0～1.5＝觀察，不提名。
事前預期：毛報酬 H1 最後半小時為正但小（每次 <0.05%）、扣成本後約 0 或負；H2 毛約 0；H3 跌 2% 後續跌一半機會。提名 0 個的機率 80%。"""
import sys, glob, numpy as np, pandas as pd
from pathlib import Path
LAB = Path(__file__).resolve().parents[2]; TW = Path('/home/claude/tw-data/staged'); YS = range(2011, 2017)
x = pd.concat([pd.read_parquet(TW / f'TaiwanFuturesTX1min/{y}.parquet') for y in YS]); assert x.ts.max() < pd.Timestamp('2017-01-01'); x = x[x.session == 'day']
s = pd.read_parquet(TW / 'TaiwanFuturesFinalSettlementPrice/all.parquet'); s = s[(s.futures_id == 'TX') & s.contract_month.astype(str).str.fullmatch(r'\d{6}')]; EX = {str(m): pd.Timestamp(str(d)[:10]) for m, d in zip(s.contract_month, s.date)}
x['exp'] = x.contract_date.map(EX); assert x.exp.notna().all(), x[x.exp.isna()].contract_date.unique(); days = pd.DatetimeIndex(sorted(x.trade_date.unique())); h = x[x.exp > x.trade_date].groupby('trade_date').exp.min(); x['held'] = x.trade_date.map(h)
u = x[x.exp == x.held].copy(); u['k'] = (u.ts.dt.hour * 60 + u.ts.dt.minute - 525); u = u[u.k.between(0, 299)]; n = len(days); di = {d: i for i, d in enumerate(days)}; ii = u.trade_date.map(di).to_numpy(); kk = u.k.to_numpy(); M = {}
for v in ('open', 'high', 'low', 'close'): a = np.full((n, 300), np.nan); a[ii, kk] = u[v].to_numpy(float); M[v] = a
C = pd.DataFrame(M['close']).ffill(axis=1).to_numpy(); O = np.where(np.isfinite(M['open']), M['open'], np.c_[np.full(n, np.nan), C[:, :-1]]); H = np.where(np.isfinite(M['high']), M['high'], C); L = np.where(np.isfinite(M['low']), M['low'], C)
last = x.sort_values('ts').groupby(['trade_date', 'contract_date']).close.last(); hc = u.groupby('trade_date').contract_date.first(); PC = np.array([np.nan] + [last.get((days[i - 1], hc[days[i]]), np.nan) for i in range(1, n)], float)
print('探索段', str(days[0])[:10], str(days[-1])[:10], n, '日；前收缺', int(np.isnan(PC).sum()), '；第一分鐘缺', int(np.isnan(C[:, 0]).sum())); END = C[:, 299]; cost = 3.6 / END + 4e-5; cnow = 3.6 / 22000 + 4e-5; print('平均成本 %.3f%%、現在水準 %.3f%%' % (cost.mean() * 100, cnow * 100))
P = {}
def add(nm, side, ent, ex=END): side = np.where(np.isfinite(side) & np.isfinite(ent) & np.isfinite(ex), side, 0.); P[nm] = (side, np.where(side != 0, side * (ex / ent - 1), 0.))
r = {'a 前收→09:15': C[:, 29] / PC - 1, 'b 開→09:15': C[:, 29] / O[:, 0] - 1, 'c 前收→13:15': C[:, 269] / PC - 1}
for k, v in r.items():
    big = np.abs(v) > pd.Series(np.abs(v)).rolling(60, min_periods=40).median().shift(1).to_numpy()
    for g, m in (('全部', np.ones(n, bool)), ('大', big)):
        add(f'H1 {k}→最後半小時 {g}', np.where(m, np.sign(v), 0), O[:, 270])
        if k[0] != 'c': add(f'H1 {k}→09:16到收盤 {g}', np.where(m, np.sign(v), 0), O[:, 30])
for N in (15, 30, 60):
    hi, lo = np.nanmax(H[:, :N], 1), np.nanmin(L[:, :N], 1); sd = np.zeros(n); en = np.full(n, np.nan); ex2 = END.copy()
    for i in range(n):
        up, dn = C[i, N:298] > hi[i], C[i, N:298] < lo[i]; b = np.nonzero(up | dn)[0]
        if not len(b): continue
        k = N + b[0]; sd[i] = 1 if C[i, k] > hi[i] else -1; en[i] = O[i, k + 1]; q = np.nonzero((L[i, k + 1:] <= lo[i]) if sd[i] > 0 else (H[i, k + 1:] >= hi[i]))[0]
        if len(q): j = k + 1 + q[0]; ex2[i] = min(lo[i], O[i, j]) if sd[i] > 0 else max(hi[i], O[i, j])
    add(f'H2 前{N}分突破', sd, en); add(f'H2 前{N}分突破＋停損', sd, en, ex2)
for th in (-.01, -.015, -.02, .01, .015, .02):
    sd = np.zeros(n); en = np.full(n, np.nan); R_ = C[:, :256] / PC[:, None] - 1; hit = (R_ <= th) if th < 0 else (R_ >= th)
    for i in np.nonzero(hit.any(1))[0]: k = int(np.argmax(hit[i])); sd[i] = np.sign(th); en[i] = O[i, k + 1]
    add(f'H3 盤中{"跌" if th < 0 else "漲"}{abs(th) * 100:g}%後順勢', sd, en)
assert len(P) == 22; B = pd.read_pickle(LAB / 'cache/x1sp_daily.pkl')['組合'].reindex(days).fillna(0).to_numpy(); wk = pd.Series(days).dt.to_period('W').astype(str).to_numpy(); w = lambda v: pd.Series(np.log1p(v)).groupby(wk).sum(); bw = w(B); worst = bw <= bw.quantile(.1); e = np.asarray(days < '2014-01-01'); sh = lambda v: v.mean() / v.std() * 246 ** .5 if v.std() > 0 else np.nan
rows = []
for k, (sd, g) in P.items():
    t = sd != 0; net = g - t * cost; G = g[t] * 100; rows.append(dict(格=k, 次=int(t.sum()), 毛=G.mean(), 淨=net[t].mean() * 100, t=G.mean() / G.std() * len(G) ** .5, 勝=(G > 0).mean() * 100, 毛夏普=sh(g), 淨夏普=sh(net), 現在成本夏普=sh(g - t * cnow), 前半淨=sh(net[e]), 後半淨=sh(net[~e]), 多=G[sd[t] > 0].mean(), 空=G[sd[t] < 0].mean(), 相關=np.corrcoef(net, B)[0, 1], 最差週=np.expm1(w(net)[worst]).mean() * 100, 最差週毛=np.expm1(w(g)[worst]).mean() * 100))
T = pd.DataFrame(rows); pd.set_option('display.width', 260); pd.set_option('display.unicode.east_asian_width', True); print(T.round(3).to_string(index=False)); rng = np.random.default_rng(201); GG = np.array([g for _, g in P.values()]); sdv = GG.std(1); mx = []; mn = []
for _ in range(2000): z = (GG * rng.choice([-1, 1], n)).mean(1) / sdv * 246 ** .5; mx.append(z.max()); mn.append(z.min())
print(f'\n運氣：22 格最高毛夏普 中位 {np.median(mx):.2f}、95 百分位 {np.quantile(mx, .95):.2f}；最低 5 百分位 {np.quantile(mn, .05):.2f}｜實際最高 {T.毛夏普.max():.2f}（{T.格[T.毛夏普.idxmax()]}）、最低 {T.毛夏普.min():.2f}（{T.格[T.毛夏普.idxmin()]}）')
print('X1＋SP 最差 10% 週', int(worst.sum()), '週、平均', f'{np.expm1(bw[worst]).mean():.1%}'); q = (T.淨夏普 > 1.5) & (T.前半淨 > 0) & (T.後半淨 > 0) & (T.毛夏普 > np.quantile(mx, .95)); print('提名：', list(T.格[q]) or '無', '｜淨夏普 1.0～1.5：', list(T.格[(T.淨夏普 > 1) & (T.淨夏普 <= 1.5)]) or '無')
# 抽查 2 天
for i in (300, 900): print('抽查', str(days[i])[:10], '合約', hc[days[i]], '前收', PC[i], '09:14收', C[i, 29], '09:15開', O[i, 30], '13:15開', O[i, 270], '13:44收', END[i], '→ a全日', round(float(P['H1 a 前收→09:15→09:16到收盤 全部'][1][i]) * 100, 3))
