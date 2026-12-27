# 觀察 O-160：營收池、X1 名單裡有沒有「年增高但放慢」的陷阱，特別是連續入選次數多的（使用者提問）
# 事前寫定：放慢＝單月年增在奇數股池前 1/3、年增驚喜在後 1/3（同 O-159）；另用寬鬆版＝驚喜在股池後 1/2。連續次數＝每月換股日連續在營收池（U 內 R4 前 10%）的次數，本次算 1
#   報酬＝隔日開盤 → 下次換股／60／250 日，減同日奇數股池；「有現象」＝放慢 − 其他 <0、95% 不含 0、兩期同號
#   再問：連續次數多者較弱（O-085），扣掉放慢後還弱嗎
#   資料：奇數、2007～2024-11-24、排除 2013～2014 訊號；年區塊
from pathlib import Path
s = Path(__file__).with_name('rev_facets_map.py').read_text(encoding='utf-8'); exec(s[:s.index("TT = pd.DataFrame(NI)")])
Y1, SU = FT['單月年增'], FT['年增驚喜']; stk = np.zeros(X.OA.shape[1], int); rows = []; rd = X.rd
for t, u in zip(rd, rd[1:]):
    if dt[t] < pd.Timestamp('2005-06-01'): continue
    q = np.nonzero(U[t] & np.isfinite(R4[t]))[0]; P = np.zeros(len(stk), bool); P[q[R4[t, q] >= np.quantile(R4[t, q], .9)]] = True; stk = np.where(P, stk + 1, 0); yr = dt[t].year
    if yr < 2007 or yr in (2013, 2014) or u + 1 >= T: continue
    i = int(mi.get_loc(pd.Period(dt[t], 'M') - 1)) if pd.Period(dt[t], 'M') - 1 in mi else None
    if i is None: continue
    j = np.nonzero(U[t] & odd & X.V[t + 1] & (X.OA[t + 1] > 0) & ~X.LU[t + 1] & np.isfinite(Y1[i]) & np.isfinite(SU[i]))[0]; ry, rs = rk(Y1[i, j]), rk(SU[i, j]); xl = set(np.asarray(X.lists(t)).tolist()); D = dict(t=t, y=yr, j=j, pool=P[j], x1=[k in xl for k in j], c=stk[j], ry=ry, rs=rs, yoy=Y1[i, j], dh=DH[t, j])
    for nm, e in (('m', u + 1), ('60', t + 61), ('250', t + 251)): z = op(e, j) / op(t + 1, j) - 1 if e < T else np.full(len(j), np.nan); D['e' + nm] = z - np.nanmean(z) if e < T else z; D['r' + nm] = z
    rows.append(pd.DataFrame(D))
D = pd.concat(rows, ignore_index=True); D['slow'] = (D.ry > .67) & (D.rs <= .33); D['slow2'] = D.rs <= .5; Pq = D[D.pool]; XQ = D[D.x1]
def bs(v, y): d_ = pd.DataFrame(dict(v=np.asarray(v), y=np.asarray(y))).dropna(); M = d_.groupby('y').v.agg(['sum', 'size']).to_numpy(); z = np.array([M[ix].sum(0) for ix in rg.integers(0, len(M), (3000, len(M)))]); z = z[:, 0] / z[:, 1]; return d_.v.mean(), *np.percentile(z, [2.5, 97.5]), d_.v[d_.y <= 2015].mean(), d_.v[d_.y > 2015].mean()
fm = lambda b, k=100, p=1: f'{b[0] * k:+.{p}f}（{b[1] * k:+.{p}f}～{b[2] * k:+.{p}f}；{b[3] * k:+.{p}f}／{b[4] * k:+.{p}f}）'
def dif(Q, m, c, other=None): a = Q[m].groupby('t')[c].mean(); b = Q[~m if other is None else other].groupby('t')[c].mean(); v = (a - b).dropna(); return fm(bs(v, dt[v.index].year)) + f'［{len(v)} 月］'
lab = lambda Q: f'下次換股 {Q.em.mean() * 100:+.1f}、60 日 {Q.e60.mean() * 100:+.1f}、250 日 {Q.e250.mean() * 100:+.1f}'
for nm, Q in (('全股池', D), ('營收池', Pq), ('X1', XQ)):
    print(f'\n{nm}：{len(Q)} 筆；放慢 {Q.slow.sum()} 筆（{Q.slow.mean():.1%}）、寬鬆版 {(Q.slow2).sum()} 筆（{Q.slow2.mean():.1%}）'); print('  放慢：', lab(Q[Q.slow]), '｜其他：', lab(Q[~Q.slow]))
    for c, l in (('em', '下次換股'), ('e60', '60 日'), ('e250', '250 日')): print(f'   {l} 放慢 − 其他 {dif(Q, Q.slow, c)}；寬鬆版 {dif(Q, Q.slow2, c)}')
    q = Q[Q.slow]; o = Q[~Q.slow]; print(f'   250 日跌 ≥30%：放慢 {(q.r250 <= -.3).sum() / q.r250.notna().sum():.0%}、其他 {(o.r250 <= -.3).sum() / o.r250.notna().sum():.0%}；下次換股 ≤−10%：{(q.rm <= -.1).mean():.0%}、{(o.rm <= -.1).mean():.0%}')
print('\n連續入選次數'); bn = lambda c: pd.cut(c, [0, 1, 3, 6, 12, 99], labels=['1', '2～3', '4～6', '7～12', '≥13'])
for nm, Q in (('營收池', Pq), ('X1', XQ)):
    print(' ', nm)
    for b, q in Q.groupby(bn(Q.c), observed=True): a, o = q[q.slow2], q[~q.slow2]; print(f'   {b} 次：{len(q)} 筆、年增中位 {q.yoy.median() * 100:+.0f}%、驚喜排名 {q.rs.mean():.2f}、放慢 {q.slow.mean():.0%}（寬鬆 {q.slow2.mean():.0%}）｜{lab(q)}｜驚喜仍在前半：{lab(o)}（{len(o)}）｜驚喜掉到後半：{lab(a)}（{len(a)}）')
    L = Q.c >= 4; print(f'   連續 ≥4 次 − 1～3 次：下次換股 {dif(Q, L, "em")}、60 日 {dif(Q, L, "e60")}、250 日 {dif(Q, L, "e250")}'); q = Q[~Q.slow2]; print(f'   只看驚喜仍在前半者：下次換股 {dif(q, q.c >= 4, "em")}、60 日 {dif(q, q.c >= 4, "e60")}、250 日 {dif(q, q.c >= 4, "e250")}'); q = Q[Q.c >= 4]; print(f'   連續 ≥4 次者中，驚喜掉到後半 − 前半：下次換股 {dif(q, q.slow2, "em")}、60 日 {dif(q, q.slow2, "e60")}、250 日 {dif(q, q.slow2, "e250")}')

# 看過結果後補查（非事前）：連續 ≥7 次
for nm, Q in (('營收池', Pq), ('X1', XQ)):
    L = Q.c.between(7, 12); q = Q[L]; print(f'\n{nm} 連續 7～12 次 − 其他：下次換股 {dif(Q, L, "em")}、60 日 {dif(Q, L, "e60")}、250 日 {dif(Q, L, "e250")}；{q.j.nunique()} 檔、{q.y.nunique()} 年；250 日中位 {q.e250.median() * 100:+.1f}、逐年', '、'.join(f'{y} {v * 100:+.0f}' for y, v in q.groupby('y').e250.mean().items()))
L = Pq.c >= 7; print(f'營收池 連續 ≥7 次 − 其他：250 日 {dif(Pq, L, "e250")}')
