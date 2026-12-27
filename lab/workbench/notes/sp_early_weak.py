# 觀察 O-168：SP 股一開始就弱的，到下一次月營收公布期會不會補上（使用者提問；分 5 批）
# 事前寫定（奇數；2007～2024-11-24、排除 2013～2014 訊號月；名單同 O-166；超額＝減同日奇數股池 U 平均）：
#   A 先驗證我上次的說法：「第 11～20 天加速＝營收公布」——持有 21～60 天時，同一個持有天數在月初 1～10 日 vs 其他日子的日超額（這時「天數」與「公布期」不再重疊）
#   B 每月把名單依「買進後前 10 天漲跌」分 5 批（1＝最弱）；看第 11～20、21～40、41～60 天（第 11 天開盤起算，避免買賣價跳動）。SP 與 X1池 都做
#     對照＝不在 SP／X1池 的 U 股，用同一批切點分組（分辨「補漲」與一般跌多反彈）
#     「會表現」＝最弱批第 11～20 天超額 >0、90%（年區塊）下緣 >0、兩期皆 >0；「比一般反彈強」＝減對照組也同樣三項
#   C 每批再依「下次公布的驚喜是否仍在前 1/3」分好、壞消息（事後才知道，只解釋原因，不能交易）
#   D 另一種「弱」：依驚喜強度分 5 批（全股池、SP 內）
#   事前預期（先反駁）：最弱批補漲多半只是反彈；真正的差別在下次營收好不好
from pathlib import Path
s0 = Path(__file__).with_name('sp_hold_curve.py').read_text(encoding='utf-8'); exec(s0[:s0.index("def path(a, s, h=H)")]); rng = np.random.default_rng(168); PC = lambda v: f'{v * 100:+.1f}'
def bs(v, y): z = pd.DataFrame(dict(v=np.asarray(v, float), y=np.asarray(y))).dropna(); Z = z.groupby('y').v.agg(['sum', 'size']).to_numpy(); w = np.array([Z[ix].sum(0) for ix in rng.integers(0, len(Z), (4000, len(Z)))]); w = w[:, 0] / w[:, 1]; return z.v.mean(), *np.percentile(w, [5, 95]), z.v[z.y <= 2015].mean(), z.v[z.y > 2015].mean()
fm = lambda b, k=100: f'{b[0] * k:+.1f}（{b[1] * k:+.1f}～{b[2] * k:+.1f}；{b[3] * k:+.1f}／{b[4] * k:+.1f}）'; st = lambda b: '★' if b[1] > 0 and min(b[3:]) > 0 else ''
SU = {i: pd.Series(rk(S_[i, (j := np.nonzero(U[A2[i]] & odd & np.isfinite(y1[i]))[0])]), j) for i in allm if A2[i] + 1 < T}
# A
rec = []
for i in L:
    a = A2[i]
    if a + 62 >= T: continue
    m = np.arange(a + 1, a + 61)
    for c in ('SP', 'X1池', 'T_ld池'):
        z = [np.nanmean(Cx[m][:, s] / op(a + 1, s), axis=1) for s in (L[i][c][1], L[i]['U'][1])]; e = np.r_[z[0][0], z[0][1:] / z[0][:-1]] - np.r_[z[1][0], z[1][1:] / z[1][:-1]]; rec.append(pd.DataFrame(dict(c=c, y=dt[a].year, h=np.arange(1, 61), dd=np.asarray(dt.day)[m], e=e, i=i)))
R = pd.concat(rec); print('A 日超額（基點／天）：持有天數 × 月內日期'); 
for c in ('SP', 'X1池', 'T_ld池'):
    for n, lo, hi in (('持有 1～20 天', 1, 20), ('持有 21～60 天', 21, 60)):
        q = R[(R.c == c) & (R.h >= lo) & (R.h <= hi)]; g = {k: bs((v := q[m_].groupby('i').agg(e=('e', 'mean'), y=('y', 'first'))).e, v.y) for k, m_ in (('1～10 日（公布期）', q.dd <= 10), ('11～20 日', (q.dd > 10) & (q.dd <= 20)), ('21 日～月底', q.dd > 20))}; w = q.assign(w=q.dd <= 10).groupby(['i', 'w']).e.mean().unstack(); w = (w[True] - w[False]).dropna(); b = bs(w, q.groupby('i').y.first()[w.index]); print(f'  {c}｜{n}：' + '、'.join(f'{k} {fm(v, 1e4)}' for k, v in g.items()) + f'；公布期 − 其他 {fm(b, 1e4)}{st(b)}')
# B、C
def seg(a, s, p, q): return op(a + 1 + q, s) / op(a + 1 + p, s) - 1 if a + 1 + q < T else np.full(len(s), np.nan)      # 第 p+1 天開盤 → 第 q+1 天開盤
o = []
for i in L:
    a = A2[i]; u = L[i]['U'][1]
    if a + 22 >= T: continue
    D = pd.DataFrame({'j': u, 'i': i, 'y': dt[a].year, 'r1': seg(a, u, 0, 10), 'r2': seg(a, u, 10, 20), 'r3': seg(a, u, 20, 40), 'r4': seg(a, u, 40, 60), 'SP': np.isin(u, L[i]['SP'][0]), 'X1池': np.isin(u, L[i]['X1池'][0]), 'su': SU[i].reindex(u).to_numpy(), 'nx': (SU[i + 1].reindex(u) > .67).to_numpy(float) if i + 1 in SU else np.nan, 'nxok': SU[i + 1].reindex(u).notna().to_numpy() if i + 1 in SU else False}); D[['e1', 'e2', 'e3', 'e4']] = D[['r1', 'r2', 'r3', 'r4']] - D[['r1', 'r2', 'r3', 'r4']].mean(); o.append(D)
Q = pd.concat(o, ignore_index=True).dropna(subset=['r1']); yr_ = Q.groupby('i').y.first(); N5 = ('1 最弱', '2', '3', '4', '5 最強'); ms = lambda m, c: Q[m].groupby('i')[c].mean(); B_ = lambda v: bs(v, yr_[v.index])
for c in ('SP', 'X1池'):
    e_ = Q[Q[c]].groupby('i').r1.quantile([.2, .4, .6, .8]).unstack(); cu = e_.reindex(Q.i).to_numpy(); Q['g'] = np.where(np.isfinite(cu[:, 0]), (Q.r1.to_numpy()[:, None] > cu).sum(1), -1); print(f'\nB {c} 依前 10 天漲跌分 5 批（贏 U，點）')
    for k in range(5):
        m, m0 = Q[c] & (Q.g == k), ~Q.SP & ~Q['X1池'] & (Q.g == k); x = {h: ms(m, h) for h in ('e1', 'e2', 'e3', 'e4')}; d0 = {h: (x[h] - ms(m0, h)).dropna() for h in ('e2', 'e3', 'e4')}; b = {h: B_(v.dropna()) for h, v in x.items()}; bd = {h: B_(v) for h, v in d0.items()}
        print(f'  {N5[k]}（每月 {m.sum() / Q.i.nunique():.0f} 檔）：前 10 天 {PC(b["e1"][0])}（絕對 {PC(ms(m, "r1").mean())}%）→ 11～20 天 {fm(b["e2"])}{st(b["e2"])}、21～40 天 {fm(b["e3"])}{st(b["e3"])}、41～60 天 {fm(b["e4"])}{st(b["e4"])}｜減同批一般股：11～20 {fm(bd["e2"])}{st(bd["e2"])}、21～40 {fm(bd["e3"])}{st(bd["e3"])}、41～60 {fm(bd["e4"])}{st(bd["e4"])}｜勝率（11～20 天贏 U）{(Q.e2[m] > 0).mean():.0%}')
    print(f'  對照（一般股）11～20 天：' + '、'.join(f'{N5[k]} {PC(ms(~Q.SP & ~Q["X1池"] & (Q.g == k), "e2").mean())}' for k in range(5)))
    print(f'  C 下次營收仍在驚喜前 1/3（好）vs 掉出（壞）：11～20 天｜21～40 天')
    for k in range(5):
        m = Q[c] & (Q.g == k) & Q.nxok; g_, b_ = m & (Q.nx == 1), m & (Q.nx == 0); r = [(ms(g_, h) - ms(b_, h)).dropna() for h in ('e2', 'e3')]; print(f'    {N5[k]}：好 {g_.sum() / max(m.sum(), 1):.0%}；11～20 天 好 {PC(ms(g_, "e2").mean())}、壞 {PC(ms(b_, "e2").mean())}、差 {fm(B_(r[0]))}{st(B_(r[0]))}｜21～40 天 好 {PC(ms(g_, "e3").mean())}、壞 {PC(ms(b_, "e3").mean())}、差 {fm(B_(r[1]))}{st(B_(r[1]))}')
    z = Q[Q[c] & Q.nxok]; print(f'    合計：前 10 天 好 {PC(z[z.nx == 1].groupby("i").e1.mean().mean())}、壞 {PC(z[z.nx == 0].groupby("i").e1.mean().mean())}（公布前就分得出來嗎）')
print('\nD 依驚喜強度分 5 批（贏 U，點）：前 10 天｜11～20 天｜21～40 天')
for n, m0 in (('全股池', Q.su.notna()), ('SP 內', Q.SP)):
    g = Q[m0].groupby('i').su.rank(pct=True); print(f'  {n}：' + '；'.join(f'{N5[k]} ' + '｜'.join(PC(Q.loc[g.index[(np.ceil(g * 5) - 1).clip(0) == k]].groupby('i')[h].mean().mean()) for h in ('e1', 'e2', 'e3')) for k in range(5)))
