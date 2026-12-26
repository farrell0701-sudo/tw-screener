# 觀察 O-155 補充：飆股（上期 ≥+20%）在換股日被換掉的原因（使用者追問）；各條件可同時成立，故同時報「單獨／同時」
from pathlib import Path
s = Path(__file__).with_name('x1_winner_count_next.py').read_text(encoding='utf-8'); exec(s[:s.index('rows, stk = [], []')].replace('__file__', repr(str(Path(__file__).resolve()))))
WR = np.asarray(B.get('WR50'), float); rows = []
for t, u, v in zip(rd, rd[1:], rd[2:]):
    if v + 1 >= T: continue
    x0 = buy(t, np.asarray(X.lists(t))); x1 = set(np.asarray(X.lists(u)).tolist())
    if not len(x0): continue
    g = X.Cf[u, x0] / X.OA[t + 1, x0] - 1; j = np.nonzero(U[u] & np.isfinite(R4[u]))[0]; q = np.quantile(R4[u, j], .9); rk = pd.Series(R4[u, j], index=j).rank(pct=True)
    a1 = buy(u, np.nonzero(U[u])[0]); um = np.mean(op(v + 1, a1) / X.OA[u + 1, a1] - 1)
    can = X.V[u + 1, x0] & (X.OA[u + 1, x0] > 0) & ~X.LU[u + 1, x0] & ~X.OS[u + 1, x0]
    rows.append(pd.DataFrame(dict(u=u, y=dt[u].year, j=x0, g=g, win=g >= .2, stay=[k in x1 for k in x0], noU=~U[u, x0], rev=~(R4[u, x0] >= q), rk=rk.reindex(x0).to_numpy(), far=~(DH[u, x0] >= -.05), dh=DH[u, x0], wr=~(WR[u, x0] < 20), x=np.where(can, op(v + 1, x0) / np.where(X.OA[u + 1, x0] > 0, X.OA[u + 1, x0], np.nan) - 1, np.nan) - um)))
D = pd.concat(rows, ignore_index=True); D['near_no'] = D.far | D.wr
for nm, Q in (('飆股', D[D.win]), ('非飆股', D[~D.win])):
    K = Q[~Q.stay]; print(f'\n{nm}：{len(Q)} 筆，留在新名單 {Q.stay.mean():.0%}、被換掉 {len(K)} 筆（{1 - Q.stay.mean():.0%}）'); n = len(K)
    A, Bn = K.rev, K.near_no
    for lab, m in (('只有營收掉出前 10%（仍貼高）', A & ~Bn), ('只有不貼高（營收仍在）', ~A & Bn), ('兩個都不符', A & Bn), ('其他（不在可交易池）', ~A & ~Bn)): z = K[m]; print(f'  {lab}：{len(z)} 筆 {len(z) / n:.0%}｜下一期贏股池 {z.x.mean() * 100:+.2f}（{z.x[z.y <= 2015].mean() * 100:+.2f}／{z.x[z.y > 2015].mean() * 100:+.2f}）、中位 {z.x.median() * 100:+.2f}、≤−10% {(z.x <= -.1).mean():.0%}')
    print(f'  營收不符合計 {A.mean():.0%}、不貼高合計 {Bn.mean():.0%}（離高 >5% {K.far.mean():.0%}、W%R ≥20 {K.wr.mean():.0%}）、不在 U {K.noU.mean():.0%}；營收不符者的營收排名中位 {K.rk[A].median():.0%}、離高 >5% 者中位 {K.dh[K.far].median():.1%}'); [print(f'   {e}：只營收 {(A & ~Bn)[m].mean():.0%}、只不貼高 {(~A & Bn)[m].mean():.0%}、兩個都 {(A & Bn)[m].mean():.0%}（{m.sum()} 筆）') for e, m in (('2005–15', K.y <= 2015), ('2016–24', K.y > 2015))]
W = D[D.win]; print('\n飆股在換股日：仍離高 ≤5%', f'{(~W.far).mean():.0%}', '、營收仍在前 10%', f'{(~W.rev).mean():.0%}', '｜非飆股：', f'{(~D[~D.win].far).mean():.0%}', f'{(~D[~D.win].rev).mean():.0%}')
