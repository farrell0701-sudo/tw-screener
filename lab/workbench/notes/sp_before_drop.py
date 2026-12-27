# 觀察 O-171：SP近高 訊號被踢掉的前一個月（最後一次在名單上的那個月）表現如何；提早賣有沒有用（使用者提問）
# 事前寫定（奇數；名單與超額同 O-167、O-169；2007～2024-11-24、排除 2013～2014）：
#   這個月在名單、下次換股日的結局：續留／只因離高 >5%／只因驚喜不在／只因不便宜（或兩者）／離高與 SP 都不符
#   ①那個月（a+1 開盤 → 下次 a+1 開盤）贏股池、絕對、勝率、跌 ≥10% 比例 ②拆兩段：月底以前、月初公布期（月底收盤 → 下次換股）③被踢掉之後 20、50 日（對照）
#   結局事後才知道，①②只描述。離高類的跌幅是定義造成
#   ④可操作：第 10 天收盤、月底收盤，若已離高 >5%（另 >10%）→ 隔日開盤賣 vs 抱到換股；看「剩下那段」贏股池。提早賣有用＝剩下那段 <0、90% 上緣 <0、兩期皆 <0
#   事前預期（先反駁）：掉出者前一個月輸股池，主要是離高類；驚喜不在者前一個月約 0～+1；提早賣沒用（O-145、O-168）
from pathlib import Path
s0 = Path(__file__).with_name('sp_hold_curve.py').read_text(encoding='utf-8'); exec(s0[:s0.index("def path(a, s, h=H)")]); rng = np.random.default_rng(171); P = lambda v: f'{v * 100:+.1f}'
def bs(v, y): z = pd.DataFrame(dict(v=np.asarray(v, float), y=np.asarray(y))).dropna(); Z = z.groupby('y').v.agg(['sum', 'size']).to_numpy(); w = np.array([Z[ix].sum(0) for ix in rng.integers(0, len(Z), (4000, len(Z)))]); w = w[:, 0] / w[:, 1]; return z.v.mean(), *np.percentile(w, [5, 95]), z.v[z.y <= 2015].mean(), z.v[z.y > 2015].mean()
fm = lambda b: f'{P(b[0])}（{P(b[1])}～{P(b[2])}；{P(b[3])}／{P(b[4])}）'; o, PTH = [], {}
mend = pd.Series(np.arange(len(dt)), index=pd.PeriodIndex(dt, freq='M')).groupby(level=0).max()
for i in L:
    if i + 1 not in L: continue
    a, b_ = A2[i], A2[i + 1]; u = L[i]['U'][1]; e_ = int(mend[pd.Period(dt[a], 'M')])
    if b_ + 1 >= T: continue
    e_ = max(e_, a + 1); k = max([q for q in range(len(qi)) if dls[q] <= dt[b_]], default=-1); j = np.nonzero(U[b_] & odd & np.isfinite(y1[i + 1]))[0]; mv = S12[i + 1, j] / np.exp(LS[i + 1, j]); gp = rk(GP[k, j] / mv) if k >= 0 else np.full(len(j), np.nan); val, su = pd.Series(rk(rk(LS[i + 1, j]) + gp), j), pd.Series(rk(S_[i + 1, j]), j)
    seg = lambda p, q: q / p - 1; O1, ON = op(a + 1, u), op(b_ + 1, u); D = pd.DataFrame({'j': u, 'i': i, 'y': dt[a].year, 'r': seg(O1, ON), 'r1': seg(O1, Cx[e_, u]), 'r2': seg(Cx[e_, u], ON), 'n20': op(b_ + 21, u) / ON - 1 if b_ + 21 < T else np.nan, 'n50': op(b_ + 51, u) / ON - 1 if b_ + 51 < T else np.nan})
    for nm, t in (('d10', a + 10), ('me', e_)): D['h' + nm] = DH[t, u]; D['s' + nm] = ON / op(t + 1, u) - 1 if t + 1 < b_ + 1 else np.nan
    for c in ('r', 'r1', 'r2', 'n20', 'n50', 'sd10', 'sme'): D['e' + c] = D[c] - D[c].mean()
    for c in ('SP近高', 'SP'):
        s = set(L[i][c][0].tolist()); q = D[D.j.isin(s)].copy(); q['c'] = c; near = DH[b_, q.j.to_numpy()] >= -.05; vs, ss = val.reindex(q.j).to_numpy() > .67, su.reindex(q.j).to_numpy() > .67; isSP = vs & ss
        q['w'] = np.select([isSP & near, isSP & ~near, ~isSP & near & ~ss & vs, ~isSP & near, ~isSP & ~near], ['續留', '只因離高 >5%', '只因驚喜不在', '只因不便宜（含兩者）', '離高＋SP 都不符'], '其他') if c == 'SP近高' else np.select([isSP, ~ss & vs, ss & ~vs], ['續留', '驚喜不在', '不便宜了'], '兩者都不在'); o.append(q)
Q = pd.concat(o, ignore_index=True); yr_ = Q.groupby('i').y.first(); m_ = lambda q, c: (lambda v: bs(v, yr_[v.index]))(q.groupby('i')[c].mean().dropna())
for c, W in (('SP近高', ['續留', '只因離高 >5%', '只因驚喜不在', '只因不便宜（含兩者）', '離高＋SP 都不符']), ('SP', ['續留', '驚喜不在', '不便宜了', '兩者都不在'])):
    q = Q[Q.c == c]; print(f'\n■ {c}：{len(q)} 筆、{q.i.nunique()} 個月；整體那個月贏股池 {fm(m_(q, "er"))}'); G = [(w, q.w == w) for w in W[:1]] + [('被踢掉（全部）', q.w != '續留')] + [(w, q.w == w) for w in W[1:]]
    for n, m in G: x = q[m]; print(f'  {n}（{m.mean():.0%}）：被踢前那個月 {fm(m_(x, "er"))}、絕對 {P(x.groupby("i").r.mean().mean())}%、贏股池比率 {(x.er > 0).mean():.0%}、月跌 ≥10% {(x.r <= -.1).mean():.0%}、中位 {P(x.er.median())}｜月底前 {fm(m_(x, "er1"))}、公布期 {fm(m_(x, "er2"))}｜之後 20 日 {fm(m_(x, "en20"))}、50 日 {fm(m_(x, "en50"))}')
    t = q.er.sum(); print('  超額來源（占全部筆數加總）：' + '、'.join(f'{n} {q.er[m].sum() / t:.0%}' for n, m in G))
q = Q[Q.c == 'SP近高']; print('\n■ 可操作：已變弱就提早賣（剩下那段到換股日，贏股池；SP近高）')
for nm, tx in (('d10', '第 10 天收盤'), ('me', '月底收盤')):
    for th in (-.05, -.10, -.15):
        x = q[q['h' + nm].notna() & q['s' + nm].notna()]; w, s_ = x[x['h' + nm] < th], x[x['h' + nm] >= th]; b = m_(w, 'es' + nm); v = (w.groupby('i')['es' + nm].mean() - s_.groupby('i')['es' + nm].mean()).dropna(); print(f'  {tx} 離高 >{-th:.0%}（{len(w) / len(x):.0%}）：剩下那段 {fm(b)}、絕對 {P(w.groupby("i")["s" + nm].mean().mean())}%；沒變弱者 {fm(m_(s_, "es" + nm))}；差 {fm(bs(v, yr_[v.index]))}；變弱者後來續留 {(w.w == "續留").mean():.0%}{"  ✓提早賣有用" if b[2] < 0 and max(b[3:]) < 0 else ""}')
# ⑤ 事件曲線：從換股日起到踢掉後 40 天
print('\n■ 曲線（SP近高，贏 U；第 0 天＝上次換股買進，換股日對齊到第 21 天）'); cur = {}
for w in ['續留', '只因離高 >5%', '只因驚喜不在', '離高＋SP 都不符']:
    A_ = []
    for i, g in q[q.w == w].groupby('i'):
        a, b_ = A2[i], A2[i + 1]; u = L[i]['U'][1]; s = g.j.to_numpy(); n = b_ - a
        if b_ + 41 >= T: continue
        f = lambda v: np.r_[1., np.nanmean(Cx[a + 1:b_ + 1][:, v] / op(a + 1, v), axis=1)]; z = f(s) - f(u); p1 = np.interp(np.arange(0, 22), np.linspace(0, 21, n + 1), z); g_ = lambda v: np.nanmean(Cx[b_ + 1:b_ + 41][:, v] / op(b_ + 1, v), axis=1) - 1; A_.append(np.r_[p1, p1[-1] + g_(s) - g_(u)])
    cur[w] = np.nanmean(A_, 0); print(f'  {w}：' + '、'.join(f'{d_}日 {P(cur[w][d_])}' for d_ in range(0, 62, 3)))
print('  整數序列 JS ', {k: [round(float(x) * 100, 1) for x in v[::3]] for k, v in cur.items()})
# ⑥ 補充（看過結果後追問）：同一換股日，賣掉的各類 vs 新換進來的股票，之後 20／50／到下次換股；換股要多付一次來回 1.07%
print('\n■ 同一換股日：新入選 − 被踢掉（贏 U 的差，點；換股成本 1.07）'); new = {}
for i in L:
    if i - 1 not in L or i - 1 not in set(q.i): continue
    b_ = A2[i]; u = L[i]['U'][1]; s = np.array([v for v in L[i]['SP近高'][1] if v not in set(L[i - 1]['SP近高'][0].tolist())], int); st_ = np.array([v for v in L[i]['SP近高'][1] if v in set(L[i - 1]['SP近高'][0].tolist())], int); ON = lambda v: op(b_ + 1, v); f = lambda v, h: (np.nanmean(op(b_ + h, v) / ON(v)) - np.nanmean(op(b_ + h, u) / ON(u))) if len(v) and b_ + h < T else np.nan; new[i - 1] = dict(n20=f(s, 21), n50=f(s, 51), k20=f(st_, 21), k50=f(st_, 51))
N_ = pd.DataFrame(new).T
for w in ['只因離高 >5%', '只因驚喜不在', '只因不便宜（含兩者）', '離高＋SP 都不符']:
    x = q[q.w == w].groupby('i')[['en20', 'en50']].mean(); r = [(N_[a_] - x[b0]).dropna() for a_, b0 in (('n20', 'en20'), ('n50', 'en50'))]; print(f'  {w}：20 日 {fm(bs(r[0], yr_[r[0].index]))}、50 日 {fm(bs(r[1], yr_[r[1].index]))}（{len(r[0])} 月）；扣成本後 {P(r[0].mean() - .0107)}、{P(r[1].mean() - .0107)}')
print(f'  參考：新入選 20 日 {fm(bs(N_.n20, yr_.reindex(N_.index)))}、50 日 {fm(bs(N_.n50, yr_.reindex(N_.index)))}'); x = q[q.w == '只因離高 >5%'].copy(); x['dh2'] = [DH[A2[i + 1], j_] for i, j_ in zip(x.i, x.j)]; print('  只因離高：踢掉當天離高 中位', P(x.dh2.median()), '；依距離 −5～−10% / <−10%：50 日', fm(m_(x[x.dh2 >= -.1], 'en50')), '／', fm(m_(x[x.dh2 < -.1], 'en50')), f'；下下次又回到名單 {np.mean([float(j_ in set(L[i + 2]["SP近高"][0].tolist())) for i, j_ in zip(x.i, x.j) if i + 2 in L]):.0%}')
