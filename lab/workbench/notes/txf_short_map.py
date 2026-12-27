"""觀察（使用者 2026-12-28：短週期、多空都做、台指期、從最初開始研發獨立策略）——第 0 步：台指期短週期地圖，看報酬在哪個時間尺度、哪種狀態
【執行前覆盤，寫於看結果之前】
舊紀錄：M-463（多空點、200 日線多空，確認段不勝隨機）、M-464／M-465（日線趨勢策略不過）、M-466（部位水準無用、變化有方向）、M-467（123 訊號不提名）、O-194（放空條件涵蓋太少）。沒測過：1～10 日的延續／反轉、隔夜 vs 日盤、跳空、連漲連跌、星期、結算、夜盤。均值回歸 RSI(2) 使用者決定不做 → 本項不是在提它，只描述；若落點是「反轉」，由使用者決定要不要走。
切分：單一商品不能分奇偶 → 用時間。日盤只看 **2007～2015（探索）**；夜盤 2017-05-16 才有 → 只看 **2017-05～2020**。**2016～2024-11（夜盤 2021～2024-11）留作確認、2024-11-25 起保留集，都不看。**
資料：TX 日盤，M-463 的連續合約（結算前一日換月，報酬用同一合約計，不跨月）；cprev＝前一日收盤、o、c、h、l。
報酬三段：隔夜＝前收→開；日盤＝開→收；整天＝前收→收。訊號一律用前一日收盤以前（或當日開盤跳空）→ 之後的報酬；超額＝減同期全部日子平均，避免把大盤漲跌當成訊號。
格子（事前列完，不增加）：
 A 隔夜／日盤各自平均
 B 過去 k 日方向 → 之後 h 日（k＝1,2,3,5,10,20；h＝1,2,3,5,10）迴歸斜率，30 格（正＝延續、負＝反轉）
 C 狀態 14 個 × 兩種之後報酬（隔日日盤、隔日整天）＝28 格：前日大漲／大跌（>1.5 倍 20 日波動）、收在當日最高 20%／最低 20%、連漲 ≥3／連跌 ≥3、創 5 日新高／新低、創 20 日新高／新低、高波動日（20 日波動在過去一年前 20%）、低波動日、結算日前一日～當日、月初 3 日
 D 跳空：開盤跳空 >+0.5%／<−0.5% → 當日日盤（2 格）；星期 5 格（整天）
 E 夜盤（2017-05～2020）：夜盤漲跌 → 日盤；夜盤本身平均；日盤漲跌 → 當晚夜盤（3 格）
共約 70 格；純運氣下 |t|>2 約 3～4 格。
標準（只用來挑出要不要繼續）：|t| ≥2.5 且每次 |超額| ≥ 來回成本 3 倍、前後半（2007–11、2012–15）同號 → 列候選；候選要有市場機制說法才登記。
成本：微台 8 元／邊＝0.8 點、滑價 1 點／邊、期交稅十萬分之二／邊 → 來回約 3.6 點＋0.004%。
事前預期：B 幾乎全弱（|t|<2 佔九成以上）；A 隔夜為正、日盤約 0；候選 1～3 個。"""
import sys, numpy as np, pandas as pd
from pathlib import Path
LAB = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(LAB / p) for p in ('exp', 'core', 'data')]; import M463
f, exp, ix, tr = M463.load(); f = f[f.date <= '2015-12-31']; df = M463.continuous(f, exp)
pv = {k: f.pivot_table(index='date', columns='contract_date', values=v, aggfunc='first') for k, v in (('h', 'max'), ('l', 'min'))}
for k, M in pv.items(): df[k] = [M.at[d, c] if c in M.columns else np.nan for d, c in zip(df.index, df.held)]
df = df[(df.index >= '2005-06-01')]; ON = (df.o / df.cprev - 1) * 100; ID = (df.c / df.o - 1) * 100; CC = (df.c / df.cprev - 1) * 100; IX = np.exp(np.log1p(CC / 100).cumsum()); inn = np.asarray(df.index >= '2007-01-01'); early = np.asarray(df.index < '2012-01-01'); cost = float(((3.6 / df.c + 4e-5) * 100)[inn].mean())
print('探索段', str(df.index[inn][0])[:10], str(df.index[inn][-1])[:10], inn.sum(), '日；來回成本平均', round(cost, 3), '%；整天波動', round(CC[inn].std(), 2), '%'); NC = []
def hac(x, h):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x); e = x - x.mean(); v = (e ** 2).mean() + 2 * sum((1 - j / (h + 1)) * (e[j:] * e[:-j]).mean() for j in range(1, h + 1) if n > j); return x.mean(), x.mean() / (v / n) ** .5, n
def cell(nm, m, y, h=1):   # 超額＝條件日 − 全部日
    y = np.asarray(y, float); m = np.asarray(m, bool) & inn & np.isfinite(y); al = inn & np.isfinite(y); mu = y[al].mean(); a, t, n = hac(y[m] - mu, 0 if h == 1 else h); p = [np.mean(y[m & q]) - np.mean(y[al & q]) for q in (early, ~early)]; w = (y[m] > 0).mean(); ok = abs(t) >= 2.5 and abs(a) >= 3 * cost and p[0] * p[1] > 0; NC.append((nm, a, t, n, p, w, ok)); return f'{nm}：{a:+.3f}%（t {t:+.1f}，{n} 次，前半 {p[0]:+.2f}｜後半 {p[1]:+.2f}，漲 {w:.0%}）' + (' ★' if ok else '')
print('\nA 平均每日（%）'); 
for k, s in (('隔夜', ON), ('日盤', ID), ('整天', CC)): a, t, n = hac(s[inn], 0); print(f'  {k} {a:+.3f}（t {t:+.1f}）年化約 {a * 247:+.1f}%；波動 {s[inn].std():.2f}；前半 {s[inn & early].mean():+.3f}｜後半 {s[inn & ~early].mean():+.3f}')
print('\nB 過去 k 日報酬 → 之後 h 日：標準化斜率×100（t）；正＝延續、負＝反轉'); lg = np.log(IX).to_numpy(); T = len(lg); rowsB = []; cntB = 0
for k in (1, 2, 3, 5, 10, 20):
    r = []
    for h in (1, 2, 3, 5, 10):
        x = np.full(T, np.nan); y = x.copy(); x[k:] = lg[k:] - lg[:-k]; y[:-h] = lg[h:] - lg[:-h]; m = inn & np.isfinite(x) & np.isfinite(y); a, b = x[m] - x[m].mean(), y[m] - y[m].mean(); be = (a * b).sum() / (a * a).sum(); e = a * (b - be * a); v = (e ** 2).sum() + 2 * sum((1 - j / (h + 1)) * (e[j:] * e[:-j]).sum() for j in range(1, h + 1)); t = be * (a * a).sum() / v ** .5; cntB += abs(t) > 2; r.append(f'{np.corrcoef(a, b)[0, 1] * 100:+.1f}（{t:+.1f}）')
    rowsB.append([k] + r)
print(pd.DataFrame(rowsB, columns=['k＼h', 1, 2, 3, 5, 10]).to_string(index=False)); print('  |t|>2：', cntB, '／30')
VR = {q: np.var([lg[i + q] - lg[i] for i in np.nonzero(inn)[0] if i + q < T]) / (q * np.var(np.diff(lg)[inn[1:]])) for q in (2, 3, 5, 10, 20)}; print('  變異比（>1 延續、<1 反轉）', {k: round(float(v), 2) for k, v in VR.items()})
s20 = CC.rolling(20).std(); vr = s20.rolling(250, min_periods=200).rank(pct=True); clv = (df.c - df.l) / (df.h - df.l).where(df.h > df.l); up = (CC > 0).astype(int); st = up.groupby((up != up.shift()).cumsum()).cumcount() + 1; pc = IX; exd = set(pd.to_datetime(exp.values)); nx = lambda s: s.shift(-1)
dd = df.index; isx = pd.Series([d in exd for d in dd], dd); dom = pd.Series(np.arange(len(dd)), dd).groupby(dd.to_period('M')).cumcount()
S = {'前日大漲': CC > 1.5 * s20.shift(1), '前日大跌': CC < -1.5 * s20.shift(1), '收在當日最高20%': clv >= .8, '收在當日最低20%': clv <= .2, '連漲≥3日': (up == 1) & (st >= 3), '連跌≥3日': (up == 0) & (st >= 3), '創5日新高': pc >= pc.rolling(5).max(), '創5日新低': pc <= pc.rolling(5).min(), '創20日新高': pc >= pc.rolling(20).max(), '創20日新低': pc <= pc.rolling(20).min(), '高波動(前20%)': vr >= .8, '低波動(後20%)': vr <= .2, '隔日是結算日': nx(isx.astype(float)) == 1, '隔日是月初前3日': nx(dom) <= 2}
print('\nC 狀態（收盤已知）→ 隔日：日盤 ／ 整天（超額）'); [print('  ' + cell(k + '→日盤', m, nx(ID)) + '\n  ' + cell(k + '→整天', m, nx(CC))) for k, m in S.items()]
print('\nD'); [print('  ' + cell(k, m, ID)) for k, m in (('跳空>+0.5%→當日日盤', ON > .5), ('跳空<−0.5%→當日日盤', ON < -.5))]; [print('  ' + cell(f'星期{"一二三四五"[w]}整天', dd.weekday == w, CC)) for w in range(5)]
sel = [c for c in NC if abs(c[2]) > 2]; print('\nC＋D 共', len(NC), '格，|t|>2：', len(sel), '，★候選：', [c[0] for c in NC if c[6]])
# E 夜盤
D = M463.twd(); g = pd.concat([pd.read_parquet(D / f'staged/TaiwanFuturesDaily/{y}.parquet') for y in range(2017, 2021)]); g = g[(g.futures_id == 'TX') & g.contract_date.astype(str).str.fullmatch(r'\d{6}')]; g['date'] = pd.to_datetime(g.date.astype(str)); g = g[g.date <= '2020-12-31']
Dy, Nt = (g[g.trading_session == s] for s in ('position', 'after_market')); P_ = lambda q, v: q.pivot_table(index='date', columns='contract_date', values=v, aggfunc='first'); dc, do, nc, no = P_(Dy, 'close'), P_(Dy, 'open'), P_(Nt, 'close'), P_(Nt, 'open'); days = dc.index; R = []
for i in range(1, len(days)):
    d, p = days[i], days[i - 1]
    if d not in nc.index: continue
    ms = [m for m in sorted(exp.index) if exp[m] > d]; m = ms[0]
    try: a, b, c1, e, z = dc.at[p, m], no.at[d, m], nc.at[d, m], do.at[d, m], dc.at[d, m]
    except KeyError: continue
    if min(a, b, c1, e, z) > 0: R.append((d, (b / a - 1) * 100, (c1 / b - 1) * 100, (e / c1 - 1) * 100, (z / e - 1) * 100))
R = pd.DataFrame(R, columns='d 收→夜開 夜盤 夜收→日開 日盤'.split()).set_index('d'); print('\nE 夜盤', len(R), '日', str(R.index[0])[:10], str(R.index[-1])[:10], '（夜盤日期標的是隔天交易日；收→夜開 平均絕對值', round(R['收→夜開'].abs().mean(), 3), '%，很小＝對齊正確）')
for k in R: a, t, n = hac(R[k], 0); print(f'  {k} 平均 {a:+.3f}（t {t:+.1f}）波動 {R[k].std():.2f}')
for k, a, b in (('夜盤→接下來日盤', R['夜盤'], R['日盤']), ('日盤→當晚夜盤', R['日盤'].shift(1), R['夜盤']), ('夜盤＋跳空→日盤', R['夜盤'] + R['夜收→日開'], R['日盤'])):
    q = np.isfinite(a) & np.isfinite(b); c = np.corrcoef(a[q], b[q])[0, 1]; big = a.abs() > 1; print(f'  {k} 相關 {c:+.3f}（t {c * (q.sum() - 2) ** .5 / (1 - c * c) ** .5:+.1f}）；前一段 >+1%：{b[a > 1].mean():+.2f}%（{int((a > 1).sum())}）、<−1%：{b[a < -1].mean():+.2f}%（{int((a < -1).sum())}）')
