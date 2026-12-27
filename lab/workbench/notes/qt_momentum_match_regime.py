"""觀察（奇數、2005-01～2024-08）：QT 減「同日動能配對」的優勢，是否集中在大盤多空點之下（接 O-186）
【執行前覆盤，寫於看結果之前】
假說：O-186 看到優勢多在「之後大盤下跌」時；換成進場當天就知道的多空點，還成立嗎？
舊紀錄：O-142 用 ATR 配對、階梯五格，多空點之下比同波動 +2.4、200 日線下 −0.4；沒有用動能配對過。
定義：QT、配對（價差相差 ≤ max(2 點, 10%)、同日最近 5 檔非 QT）、50 日報酬、左尾，全部同 O-186 主口徑，不改。
狀態：主＝wb mkt_bull（訊號日收盤在多空點上／下，只用當日以前收盤，隔日開盤進 → 無偷看）；對照＝加權指數 200 日線。
取樣：主＝每月第一個交易日、當天配到 ≥3 檔；穩健＝每 5 個交易日取樣（重疊多，只看方向）、≥1 檔版本。
區間：年區塊抽樣 2000 次；「空−多」在同一次抽樣內相減。
判準（事前固定，主口徑）：
  集中在空方＝(空−多) >0、95% 下界 >0、兩期皆 >0
  全時段可用＝(空−多) 區間含 0，且多、空各自的差 95% 下界皆 >0
  只在多方可靠＝多方下界 >0、空方區間含 0
  其他＝不下結論。左尾分開報，不列判準。
事前預期：不集中在空方（約 65%）。
已知陷阱：空方月份 QT 檔數少（O-142：37→7 檔），≥3 檔會排除最差的月份；非同日比較，含市場環境差異；樣本內；偶數與保留集不看。"""
import io, contextlib, sys
src = open('qt_momentum_match.py', encoding='utf-8').read()
exec(src.split("idx = wb._sample_idx")[0])
par = d.parity == 1; bull = np.asarray(wb.f('mkt_bull').a, bool); tx = pd.Series(np.asarray(d.taiex, float)); ma = (tx >= tx.rolling(200).mean()).to_numpy()
OKp = um & par[None, :] & np.isfinite(SP) & np.isfinite(AP) & np.isfinite(F) & np.isfinite(R120)
def day(t):
    p = OKp[t]; q = np.nonzero(p & QT[t])[0]; o = np.nonzero(p & ~QT[t])[0]; r = []
    for j in q:
        ds = np.abs(SP[t, o] - SP[t, j]); c = np.nonzero(ds <= max(2, .1 * SP[t, j]))[0]
        if len(c): x = F[t, o[c[np.argsort(ds[c], kind='stable')[:5]]]]; r.append((F[t, j], x.mean(), F[t, j] - .77 <= -20, (x - .77 <= -20).mean()))
    base = dict(date=d.dates[t], n=len(r), nq=len(q), pool=F[t, p].mean(), mk=MK[t], bull=bull[t], ma=ma[t])
    if r: base.update(zip(('q', 'c', 'qL', 'cL'), np.mean(np.array(r, float), 0)))
    return base
def table(idx): return pd.DataFrame([day(t) for t in idx]).set_index('date')
rng = np.random.default_rng(1)
def bs(D, st):
    y = D.index.year; ys = np.unique(y); s = (D.q - D.c).to_numpy(); b = D[st].to_numpy(bool); g = [np.nonzero(y == a)[0] for a in ys]; out = []
    for _ in range(2000):
        i = np.concatenate([g[k] for k in rng.integers(0, len(ys), len(ys))]); u, v = s[i][~b[i]], s[i][b[i]]
        if len(u) and len(v): out.append((u.mean(), v.mean(), u.mean() - v.mean()))
    e = (s[~b].mean(), s[b].mean(), s[~b].mean() - s[b].mean()); q = np.quantile(out, [.025, .975], axis=0)
    return [f'{e[k]:+.2f}（{q[0][k]:+.2f}～{q[1][k]:+.2f}）' for k in range(3)]
M = table(wb._sample_idx('2005-01-01', '2024-08-31', 'M')); W = table(wb._sample_idx('2005-01-01', '2024-08-31', 'W'))
def show(nm, D, st, k=3):
    E = D[D.n >= k]; r = bs(E, st); print(f'\n## {nm}：空 {(~E[st]).sum()}／多 {E[st].sum()} 個取樣日\n 空 {r[0]}｜多 {r[1]}｜空−多 {r[2]}')
    for a, x in (('2005–15', E[E.index < '2016']), ('2016–24', E[E.index >= '2016'])): r = bs(x, st); print(f' {a}（空 {(~x[st]).sum()} 日）空 {r[0]}｜多 {r[1]}｜空−多 {r[2]}')
show('主：每月、多空點', M, 'bull'); show('每月、200 日線', M, 'ma'); show('每月、多空點、≥1 檔', M, 'bull', 1); show('每 5 日、多空點', W, 'bull'); show('每 5 日、200 日線', W, 'ma')
E = M[M.n >= 3].copy(); E['s'] = E.q - E.c
print('\n## 內容（主口徑，逐日平均）'); A = M.groupby('bull').agg(月數=('nq', 'size'), QT檔數平均=('nq', 'mean'), 中位=('nq', 'median'), 不到3檔=('n', lambda x: (x < 3).sum())); print(A.round(2))
print(E.groupby('bull').agg(QT=('q', 'mean'), 對照=('c', 'mean'), 股池=('pool', 'mean'), 大盤=('mk', 'mean'), QT左尾=('qL', 'mean'), 對照左尾=('cL', 'mean'), 為正=('s', lambda x: (x > 0).mean()), 中位差=('s', 'median')).round(3))
for a, x in (('空', E[~E.bull]), ('多', E[E.bull])):
    print(a, '之後大盤漲／跌：', {k: (len(v), round(v.s.mean(), 2)) for k, v in x.groupby(np.where(x.mk > 0, '漲', '跌'))}, '跌的機率', f'{(x.mk<=0).mean():.0%}')
    y = x.groupby(x.index.year).s.agg(['size', 'mean']); print('  分年', ' '.join(f'{i}:{r["mean"]:+.1f}({int(r["size"])})' for i, r in y.iterrows()))
# 對稱極端值與檢查
for a, x in (('空', E[~E.bull]), ('多', E[E.bull])): lo, hi = x.s.quantile([.05, .95]); print(a, '月差兩端各 5% 壓平後', f'{x.s.clip(lo, hi).mean():+.2f}')
t = E.sample(3, random_state=3).index
for u in t:
    i = int(np.nonzero(d.dates == u)[0][0]); first = np.nonzero(d.dates.to_period('M') == (u.to_period('M') - 1))[0][0]; w = tx.iloc[first:i + 1]; print('抽查多空點', str(u)[:10], f'收盤 {tx[i]:.0f} 中點 {(w.max()+w.min())/2:.0f} 程式判', '多' if bull[i] else '空')
