# 觀察 O-225：反 SP（SP 反面：營收驚喜低＋貴）裡，「剛進名單」比「續留」跌得多嗎？跌勢集中在前幾天嗎？（使用者 2027-01-01 同意；接 O-223、O-224）
# 【執行前覆盤，寫於看結果之前】
#   舊紀錄：SP近高 續榜與新進差不多、第 3 次以上仍贏（O-169）→ 多方那邊「新」沒有比較好；O-167 SP 的優勢是慢慢累積（20～250 日），不是前幾天 → 反面大概也是慢的
#   反駁：①營收 1～10 日陸續公布，名單日是最後一天，股價可能早就反應 → 前幾天沒有剩 ②「剛進」一半是因為變貴（股價剛漲），不是營收變差，短線動能反而對空單不利 → 要分開看
#   資料：奇數、名單 2007～2024-11、排除 2013～2014；前一個月沒有名單的月份（每段第一個月）不用
#   定義：剛進＝上個月不在反 SP；續留＝上個月也在。剛進再分：因營收（上月驚喜排名 >1/3、本月 ≤1/3）、只因變貴（驚喜上月就 ≤1/3，貴的條件本月才成立）
#   報酬：a+1 開盤起算，減大盤報酬指數；累計到第 1、3、5、10、15、20、50 日；另看名單日前 10 日（公布期）已經跌多少
# 標準：「剛變差跌得多」＝剛進 − 續留 20 日 ≤ −0.5 點、90% 上緣 <0、兩期皆 <0；「集中在前幾天」＝剛進 前 5 日減大盤 ≤ −0.5%、兩期皆 <0，且每天的跌幅 ≥ 第 6～20 日的 2 倍
# 事前預期：前者過 30%、後者過 20%；因營收者比因變貴者弱 60%；公布期已跌 1～2%
from pathlib import Path
SRC = Path(__file__).with_name('weak_stocks_timed.py').read_text(encoding='utf-8'); exec(SRC[:SRC.index("S, A, B, sig = state(); L = legs(W2)")]); rng = np.random.default_rng(225)
SU = {}
for i in allm:
    a = int(dt.searchsorted((mi[i] + 1).start_time + pd.Timedelta(days=9), side='left'))
    if a < T: j = np.nonzero(U[a] & odd & np.isfinite(y1[i]) & np.isfinite(R4F[i]))[0]; SU[a] = pd.Series(rk(S_[i, j]), j)
TS = sorted(Q.t.unique()); pv = {b: a for a, b in zip(TS[:-1], TS[1:]) if b - a < 30}; O = []; H = (1, 3, 5, 10, 15, 20, 50)
for t, q in Q[Q.t.isin(pv)].groupby('t'):
    p = Q[(Q.t == pv[t]) & Q.G3].j; g = q[q.G3 | q.al]; j = g.j.to_numpy(); inp = np.isin(j, p); su0 = SU[pv[t]].reindex(j).to_numpy(); e = OA_[t + 1, j]; D = dict(t=t, j=j, G3=g.G3.to_numpy(), am=g.am.to_numpy(), stay=inp, rev=~inp & (su0 > 1 / 3), dear=~inp & (su0 <= 1 / 3), pre=C_[t, j] / C_[t - 10, j] - TR[t] / TR[t - 10], gap=OA_[t + 1, j] / C_[t, j] - 1)
    for h in H: D[f'm{h}'] = C_[t + h, j] / e - TR[t + h] / TR[t]
    D['m6_20'] = C_[t + 20, j] / C_[t + 5, j] - TR[t + 20] / TR[t + 5]; D['m21_50'] = C_[t + 50, j] / C_[t + 20, j] - TR[t + 50] / TR[t + 20]; O.append(pd.DataFrame(D))
O = pd.concat(O, ignore_index=True); K = O[O.G3]
def bs(v): z = pd.DataFrame(dict(v=v.to_numpy(float), y=dt[v.index].year)).dropna(); M = z.groupby('y').v.agg(['sum', 'size']).to_numpy(); w = np.array([M[x].sum(0) for x in rng.integers(0, len(M), (4000, len(M)))]); w = w[:, 0] / w[:, 1]; return z.v.mean() * 100, *(np.percentile(w, [5, 95]) * 100), z.v[z.y <= 2015].mean() * 100, z.v[z.y > 2015].mean() * 100
fm = lambda b: f'{b[0]:+.2f}（{b[1]:+.2f}～{b[2]:+.2f}；{b[3]:+.2f}／{b[4]:+.2f}）'; mt = lambda m, c: K[m].groupby('t')[c].mean()
GR = {'剛進（全部）': ~K.stay, '  剛進：營收變差': K.rev, '  剛進：只因變貴': K.dear, '續留': K.stay, '反 SP 全部': K.G3}
print(f'{K.t.nunique()} 個月；減大盤，%\n組｜每月檔數｜公布期（前 10 日）｜' + '｜'.join(f'{h} 日' for h in H)); [print(f'{n}｜{m.sum() / K.t.nunique():.0f}｜{mt(m, "pre").mean() * 100:+.2f}｜' + '｜'.join(f'{mt(m, f"m{h}").mean() * 100:+.2f}' for h in H)) for n, m in GR.items()]
print('\n分段（90%；07–15／16–24）'); [print(f'{n}｜第 1～5 日 {fm(bs(mt(m, "m5")))}｜第 6～20 日 {fm(bs(mt(m, "m6_20")))}｜第 21～50 日 {fm(bs(mt(m, "m21_50")))}') for n, m in GR.items()]
print('\n相減'); 
for n, a, b in (('剛進 − 續留', ~K.stay, K.stay), ('營收變差 − 續留', K.rev, K.stay), ('營收變差 − 只因變貴', K.rev, K.dear)): print(f'{n}：5 日 {fm(bs((mt(a, "m5") - mt(b, "m5")).dropna()))}｜20 日 {fm(bs((mt(a, "m20") - mt(b, "m20")).dropna()))}｜50 日 {fm(bs((mt(a, "m50") - mt(b, "m50")).dropna()))}')
big = K.am > 2 / 3; print('成交額前 1/3：剛進 − 續留 20 日 ' + fm(bs((mt(~K.stay & big, 'm20') - mt(K.stay & big, 'm20')).dropna())) + f'；剛進 {mt(~K.stay & big, "m20").mean() * 100:+.2f}、續留 {mt(K.stay & big, "m20").mean() * 100:+.2f}')
d20, d5, r = bs((mt(~K.stay, 'm20') - mt(K.stay, 'm20')).dropna()), bs(mt(~K.stay, 'm5')), mt(~K.stay, 'm6_20').mean() * 100; print('\n標準：剛變差跌得多', '✓' if d20[0] <= -.5 and d20[2] < 0 and max(d20[3:]) < 0 else '✗', '｜集中在前幾天', '✓' if d5[0] <= -.5 and max(d5[3:]) < 0 and d5[0] / 5 <= 2 * r / 15 else '✗')
# 連續在名單第幾個月
run = {}; c = []
for t in TS:
    cur = Q[(Q.t == t) & Q.G3].j; old = run if t in pv else {}; run = {j: old.get(j, 0) + 1 for j in cur}
    if t in pv: c += [(t, j, n) for j, n in run.items()]
c = pd.DataFrame(c, columns=['t', 'j', 'n']); K = K.merge(c, on=['t', 'j']); print('連續第幾個月：' + '｜'.join(f'{l} {mt(m, "m20").mean() * 100:+.2f}（{m.sum() / K.t.nunique():.0f} 檔）' for l, m in (('第 1', K.n == 1), ('第 2', K.n == 2), ('第 3', K.n == 3), ('第 4～6', K.n.between(4, 6)), ('第 7 以上', K.n > 6))))
s_ = K.sample(3, random_state=5); print('抽查：', '；'.join(f'{sid[r.j]} {str(dt[r.t])[:10]} {"續留" if r.stay else "剛進"}、20 日減大盤 {r.m20 * 100:+.1f}（手算 {(C_[r.t + 20, r.j] / OA_[r.t + 1, r.j] - TR[r.t + 20] / TR[r.t]) * 100:+.1f}）' for r in s_.itertuples()))
