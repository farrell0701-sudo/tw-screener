# 觀察 O-156：營收池、X1 主候選買進後一年內，獲利實際成長多少與股價漲幅是否成正比；曾經的飆股後來如何（使用者提問）
# 事前寫定（描述，無提名）：
#   獲利＝歸屬母公司淨利（缺則稅後淨利）；q0＝訊號日前最近一個季底；前四季 B＝q0−3..q0、後四季 A＝q0+1..q0+4；成長 g＝A/B−1（B>0）；B≤0 分虧轉盈、持續虧。A 是事後資訊，不可用來選股
#   股價＝訊號隔日開盤 → 250 個交易日後開盤（還原含息）；超額＝減同日全股池 U（同口徑平均）
#   「成正比」：①各成長組報酬單調、兩期都是；②同月排名相關 > 0 且年區塊 95% 不含 0；③跟上程度＝(1+漲幅)÷(1+成長)−1（本益比變化），≈0 才是「正比」
#   飆股＝訊號隔日開盤 → 下次換股日收盤 ≥+20%；追蹤起點＝下次換股隔日開盤，21／63／125／250 日；對照＝同名單非飆股
#   資料：奇數、訊號 2005-01～2023-11（250 日後與四季財報都在 2024-11-24 以前）；同一檔每月重複入選，抽樣以年為單位
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
from M494 import setup
import M120
d, B, X, dt, SUR, wb = setup(); U, R4, DH = np.asarray(B.get('U'), bool), np.asarray(B.get('R4M'), float), np.asarray(B.get('DHC250'), float); odd = np.asarray(d.parity) == 1; T = int(dt.searchsorted(pd.Timestamp('2024-11-24'), side='right')); keys = np.asarray(B.keys).astype(str); fs = []
for y in range(2003, 2025):
    f = pd.read_parquet(M120.TWD / 'derived' / 'financials' / f'{y}.parquet'); f = f[(f.statement == 'income') & f.type.isin(['EquityAttributableToOwnersOfParent', 'IncomeAfterTaxes', 'NetIncome', 'OperatingIncome'])]; fs.append(f[['security_key', 'period_end', 'type', 'value']])
f = pd.concat(fs); f = f[f.security_key.isin(set(keys))]; f['period_end'] = pd.to_datetime(f.period_end.astype(str)); f = f[f.period_end <= '2024-09-30']; W = f.pivot_table(index=['security_key', 'period_end'], columns='type', values='value', aggfunc='last'); W['ni'] = W.EquityAttributableToOwnersOfParent.where(W.index.get_level_values(1) >= '2013-01-01').fillna(W.IncomeAfterTaxes).fillna(W.NetIncome)
qi = pd.date_range('2003-03-31', '2024-09-30', freq='QE'); ttm = lambda c: W[c].unstack(0).reindex(index=qi, columns=keys).rolling(4, min_periods=4).sum().to_numpy(); NI, OI = ttm('ni'), ttm('OperatingIncome')
op = lambda i, s: np.where(X.OA[i, s] > 0, X.OA[i, s], X.Cf[i, s]); buy = lambda t, s: s[X.V[t + 1, s] & (X.OA[t + 1, s] > 0) & ~X.LU[t + 1, s] & ~X.OS[t + 1, s]]; H = (21, 63, 125, 250); rd = [t for t in X.rd if dt[t] >= pd.Timestamp('2005-01-01')]; S, E = [], []
for t, u in zip(rd, rd[1:]):
    if t + 251 >= T: continue
    a = buy(t, np.nonzero(U[t] & odd)[0]); j = np.nonzero(U[t] & np.isfinite(R4[t]))[0]; top = set(j[R4[t, j] >= np.quantile(R4[t, j], .9)]); xl = set(np.asarray(X.lists(t)).tolist()); ret = op(t + 251, a) / X.OA[t + 1, a] - 1; k = int(qi.searchsorted(dt[t], side='right')) - 1
    if k < 3 or k + 4 >= len(qi): continue
    S.append(pd.DataFrame(dict(t=t, y=dt[t].year, j=a, r=ret, x=ret - ret.mean(), b=NI[k, a], a=NI[k + 4, a], ob=OI[k, a], oa=OI[k + 4, a], pool=[s in top for s in a], x1=[s in xl for s in a], g1=X.Cf[u, a] / X.OA[t + 1, a] - 1)))
    if u + 251 < T:
        c = np.array([s for s in a if s in top or s in xl], int); c = c[X.V[u + 1, c] & (X.OA[u + 1, c] > 0)]; base = buy(u, np.nonzero(U[u] & odd)[0]); q = dict(t=t, y=dt[t].year, j=c, x1=[s in xl for s in c], g1=X.Cf[u, c] / X.OA[t + 1, c] - 1); k2 = int(qi.searchsorted(dt[u], side='right')) - 1
        for h in H: q[f'r{h}'] = op(u + 1 + h, c) / X.OA[u + 1, c] - 1; q[f'x{h}'] = q[f'r{h}'] - np.mean(op(u + 1 + h, base) / X.OA[u + 1, base] - 1)
        P = X.Cf[u + 1:u + 252, c] / X.OA[u + 1, c]; q |= dict(mx=P.max(0) - 1, tp=P.argmax(0) + 1, tot=op(u + 251, c) / X.OA[t + 1, c] - 1, b=NI[k2, c], a=NI[min(k2 + 4, len(qi) - 1), c], u=u); E.append(pd.DataFrame(q))
S, E = pd.concat(S, ignore_index=True), pd.concat(E, ignore_index=True); rg = np.random.default_rng(156); LB = ['轉虧', '衰退 >20%', '衰退 0～20%', '成長 0～20%', '成長 20～50%', '成長 50～100%', '成長 >100%', '虧轉盈', '持續虧']
def grp(b, a): g = np.where(b > 0, a / np.where(b > 0, b, 1) - 1, np.nan); return np.select([~(np.isfinite(a) & np.isfinite(b)), (b > 0) & (a <= 0), g < -.2, g < 0, g < .2, g < .5, g < 1, g >= 1, (b <= 0) & (a > 0)], [-1, 0, 1, 2, 3, 4, 5, 6, 7], 8), g
S['k'], S['g'] = grp(S.b.to_numpy(), S.a.to_numpy()); S['ok'], S['og'] = grp(S.ob.to_numpy(), S.oa.to_numpy()); E['k'], E['g'] = grp(E.b.to_numpy(), E.a.to_numpy()); p = lambda v: f'{v * 100:+.1f}'
def yb(D, fn, N=2000): ys = D.y.unique(); G = {y: q for y, q in D.groupby('y')}; z = [fn(pd.concat([G[y] for y in rg.choice(ys, len(ys))])) for _ in range(N)]; return np.nanpercentile(z, [2.5, 97.5])
def ic(D, c='g', y='r'): q = D.dropna(subset=[c, y]); q = q[q.groupby('t').j.transform('size') >= 5]; a = q.groupby('t')[c].rank(pct=True) - .5; b = q.groupby('t')[y].rank(pct=True) - .5; m = pd.DataFrame(dict(t=q.t, ab=a * b, aa=a * a, bb=b * b, y=q.y)).groupby('t').agg(ab=('ab', 'sum'), aa=('aa', 'sum'), bb=('bb', 'sum'), y=('y', 'first')); return (m.ab / np.sqrt(m.aa * m.bb)), m.y
SETS = (('全股池', S), ('營收池', S[S.pool]), ('X1 主候選', S[S.x1]))
for nm, D in SETS:
    D = D[D.k >= 0]; print(f'\n══ {nm}：{len(D)} 筆、{D.j.nunique()} 檔、{D.t.nunique()} 個月；一年漲幅平均 {p(D.r.mean())}% 中位 {p(D.r.median())}%，贏股池 {p(D.x.mean())}；獲利實際成長 {D.k.isin((3, 4, 5, 6, 7)).mean():.0%}、成長 >20%（含虧轉盈） {D.k.isin((4, 5, 6, 7)).mean():.0%}、衰退或虧 {D.k.isin((0, 1, 2, 8)).mean():.0%}；成長中位 {p(D.g.median())}%')
    for i, l in enumerate(LB): q = D[D.k == i]; e = q.y <= 2014; pe = (1 + q.r) / (1 + q.g) - 1 if i in range(1, 7) else None; print(f'  {l}：{len(q) / len(D):.0%}（{len(q)}）｜漲幅平均 {p(q.r.mean())} 中位 {p(q.r.median())}｜贏股池 {p(q.x.mean())}（{p(q.x[e].mean())}／{p(q.x[~e].mean())}）｜上漲 {(q.r > 0).mean():.0%}、≥+50% {(q.r >= .5).mean():.0%}、≤−30% {(q.r <= -.3).mean():.0%}' + (f'｜成長中位 {p(q.g.median())}、本益比變化中位 {p(pe.median())}' if pe is not None else ''))
    v, y = ic(D); vb = pd.DataFrame(dict(v=v, y=y)); c = yb(vb, lambda q: q.v.mean()); o, oy = ic(D, 'og'); w = D[(D.b > 0) & (D.a > 0)]; lg, lr = np.log(w.a / w.b).clip(-2, 2), np.log1p(w.r).clip(-2, 2); lg = lg - lg.groupby(w.t).transform('mean'); lr = lr - lr.groupby(w.t).transform('mean'); print(f'  同月排名相關 {v.mean():+.2f}（{c[0]:+.2f}～{c[1]:+.2f}；{v[y <= 2014].mean():+.2f}／{v[y > 2014].mean():+.2f}）、用營業利益 {o.mean():+.2f}；獲利每多 1%（對數）股價多 {(lg * lr).sum() / (lg ** 2).sum():.2f}%；解釋力 R² {np.corrcoef(lg, lr)[0, 1] ** 2:.0%}')
print('\n══ 飆股後來（起點＝飆股那個月結束後的隔日開盤）')
for nm, D in (('X1 飆股', E[E.x1 & (E.g1 >= .2)]), ('X1 非飆股', E[E.x1 & (E.g1 < .2)]), ('營收池飆股', E[E.g1 >= .2]), ('營收池非飆股', E[E.g1 < .2])):
    print(f'{nm}：{len(D)} 筆 {D.j.nunique()} 檔，當月漲幅中位 {p(D.g1.median())}'); print('  之後', '；'.join(f'{h} 日 平均 {p(D[f"r{h}"].mean())} 中位 {p(D[f"r{h}"].median())} 贏股池 {p(D[f"x{h}"].mean())}（{p(D[D.y <= 2014][f"x{h}"].mean())}／{p(D[D.y > 2014][f"x{h}"].mean())}）' for h in H)); ci = yb(D, lambda q: q.x250.mean()); print(f'  一年贏股池 95% {p(ci[0])}～{p(ci[1])}｜一年後：比飆股月底更高 {(D.r250 > 0).mean():.0%}、再漲 ≥50% {(D.r250 >= .5).mean():.0%}、跌 ≥30% {(D.r250 <= -.3).mean():.0%}、跌回最初買價以下 {(D.tot < 0).mean():.0%}；一年內最高再漲中位 {p(D.mx.median())}（第 {D.tp.median():.0f} 日）、最高點就在 20 日內 {(D.tp <= 20).mean():.0%}')
    for l, m in (('獲利成長 >20%（含虧轉盈）', D.k.isin((4, 5, 6, 7))), ('成長 0～20%', D.k == 3), ('衰退或虧損', D.k.isin((0, 1, 2, 8)))): q = D[m]; print(f'    {l}：{len(q)} 筆 {len(q) / (D.k >= 0).sum():.0%}｜一年 平均 {p(q.r250.mean())} 中位 {p(q.r250.median())}、贏股池 {p(q.x250.mean())}（{p(q[q.y <= 2014].x250.mean())}／{p(q[q.y > 2014].x250.mean())}）、跌 ≥30% {(q.r250 <= -.3).mean():.0%}、跌回買價下 {(q.tot < 0).mean():.0%}')
if '--names' in sys.argv:
    sid, name = np.asarray(d.sid).astype(str) if hasattr(d, 'sid') else keys, np.asarray(getattr(d, 'name', keys)); q = E[E.x1 & (E.g1 >= .2)].sort_values('g1', ascending=False).drop_duplicates('j').head(12); print(pd.DataFrame(dict(日=[dt[t].date() for t in q.t], 股=[f'{sid[j]} {name[j]}' for j in q.j], 當月=q.g1 * 100, 三月後=q.r63 * 100, 一年後=q.r250 * 100, 最高再漲=q.mx * 100, 獲利成長=q.g * 100, 組=[LB[k] if k >= 0 else '-' for k in q.k])).round(0).to_string(index=False))
