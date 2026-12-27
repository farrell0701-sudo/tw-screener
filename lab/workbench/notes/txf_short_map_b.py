"""O-200 第二輪（看過第一輪後才加；仍只看探索段）
 1 夜盤兩個關係（日盤→當晚夜盤 延續、夜盤→隔天日盤 反轉）查證。事前標準：①異常值穩健 t ≥2.5 ②拿掉 2020-02～04 後同號且 t ≥2 ③2017–18、2019–20 同號 ④每次平均 ≥ 來回成本 3 倍 → 四項全過＝登記候選（確認段 2021～2024-11 只看一次）
 2 X1＋SP 的回撤有多快：高點→低點天數、最快 5 日占多少（策略資料已看過；判斷短週期來不來得及補）
 3 三個策略的週期不同，相關就低嗎"""
import io, contextlib
s = open('txf_short_map.py', encoding='utf-8').read()
with contextlib.redirect_stdout(io.StringIO()): exec(s.replace('Path(__file__)', "Path('txf_short_map.py')"))
H = np.asarray(R.index < '2019-01-01'); crisis = np.asarray((R.index >= '2020-02-01') & (R.index <= '2020-04-30')); cst = .035
def rob(a, b, q): a, b = a[q] - a[q].mean(), b[q] - b[q].mean(); be = (a * b).sum() / (a * a).sum(); e = b - be * a; return np.corrcoef(a, b)[0, 1], be * (a * a).sum() / ((a * e) ** 2).sum() ** .5
def spr(a, b, q): x, y = a[q].rank(), b[q].rank(); c = np.corrcoef(x, y)[0, 1]; return c, c * (q.sum() - 2) ** .5
for nm, a, b, sg in (('日盤→當晚夜盤（延續）', R['日盤'].shift(1), R['夜盤'], 1), ('夜盤→隔天日盤（反轉）', R['夜盤'], R['日盤'], -1), ('夜盤→日盤開盤跳空', R['夜盤'], R['夜收→日開'], 1), ('日盤→當晚到隔天開盤（延續）', R['日盤'].shift(1), R['夜盤'] + R['夜收→日開'], 1), ('跳空→當日日盤', R['夜收→日開'], R['日盤'], 1)):
    q = np.asarray(np.isfinite(a) & np.isfinite(b)); print(f'\n{nm}\n  全部 相關 {rob(a, b, q)[0]:+.3f} 穩健t {rob(a, b, q)[1]:+.1f}｜去 2020-02～04 {rob(a, b, q & ~crisis)[0]:+.3f} t {rob(a, b, q & ~crisis)[1]:+.1f}｜排名相關 {spr(a, b, q)[0]:+.3f} t {spr(a, b, q)[1]:+.1f}｜17–18 {rob(a, b, q & H)[0]:+.3f}、19–20 {rob(a, b, q & ~H)[0]:+.3f}')
    for th in (0, .5, 1): 
        m = q & np.asarray(a.abs() > th); pnl = (sg * np.sign(a) * b)[m]; m2 = m & ~crisis; p2 = (sg * np.sign(a) * b)[m2]; L_, S_ = (sg * np.sign(a) > 0)[m], (sg * np.sign(a) < 0)[m]; print(f'  前段 |變動|>{th}%：{m.sum()} 次、每次 {pnl.mean():+.3f}%（t {pnl.mean() / pnl.std() * len(pnl) ** .5:+.1f}）、勝率 {(pnl > 0).mean():.0%}、做多 {pnl[L_].mean():+.3f}／做空 {pnl[S_].mean():+.3f}；去危機 {p2.mean():+.3f}（t {p2.mean() / p2.std() * len(p2) ** .5:+.1f}）；成本約 {cst}')
x = pd.read_pickle(LAB / 'cache' / 'x1sp_daily.pkl'); r = x['組合'].to_numpy(); mk = x['大盤'].to_numpy(); e = np.cumprod(1 + r); pk = np.maximum.accumulate(e); u = e / pk - 1; o = []; j = 0
while j < len(e):
    if u[j] > -1e-9: j += 1; continue
    k = j
    while k < len(e) and u[k] < -1e-9: k += 1
    b = j + int(np.argmin(u[j:k]))
    if u[b] <= -.1: w = r[j:b + 1]; s5 = min(np.log1p(w[i:i + 5]).sum() for i in range(max(1, len(w) - 4))); o.append((str(x.index[j - 1])[:10], u[b] * 100, len(w), s5 / np.log1p(w).sum() * 100, (np.prod(1 + mk[j:b + 1]) - 1) * 100))
    j = k
o = pd.DataFrame(o, columns='高點 深度% 跌幾日 最快5日占% 大盤%'.split()); print('\n2 X1＋SP ≥10% 回撤段'); print(o.round(1).to_string(index=False)); print('  中位 跌', o['跌幾日'].median(), '日、最快 5 日占', round(o['最快5日占%'].median()), '%')
import pickle; CD = LAB / 'cache' / 'o183'; N = {k: np.mean([pickle.loads((CD / f'{k}_1000_{p}_30.pkl').read_bytes())[0] for p in range(100)], 0) for k in ('T1', 'T2', 'X1', 'SP')}; m = np.asarray(x.index.to_period('M').astype('int64')); g = pd.DataFrame({k: np.log1p(v) for k, v in N.items()}).groupby(m).sum(); print('\n3 月相關'); print(g.corr().round(2).to_string())
