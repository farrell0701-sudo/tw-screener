# M-484：營收時點品質——用 MOPS 月營收彙總表重建「當時看得到的營收」（PIT），量 FinMind 營收的事後修正與 x_dh5 名單的差異。
# 判準見 registry_M.md M-484。原始資料只在私人 repo tw-data；本檔輸出只有比例與檔數，不含營收數字。
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, M120

MOPS = Path(os.environ.get('MOPS_REV') or LAB.parents[1] / 'tw-data' / 'staged' / 'MopsMonthRevenue' / 'mops_revenue.parquet')
P = lambda s: pd.Period(s, 'M')
LASTRB = pd.Timestamp('2024-12-31')
md = lambda df, f='.2%': df.map(lambda x: x if isinstance(x, (str, int, np.integer)) else ('—' if pd.isna(x) else format(x, f))).to_markdown()


def r4_row(W, m):
    """與 M120 R4 同式，只算第 m 月那一列。W：月 × 股票（≤0 已為空值）。"""
    X = W.loc[m - 30:m]; s3 = X.rolling(3, min_periods=3).sum()
    with np.errstate(all='ignore'): return (s3 / s3.shift(1).rolling(24, min_periods=12).max() - 1).loc[m]


def main():
    B = Base(); sim = full.FullSim(engine.load_spec('x_dh5'), B); keys = np.asarray(B.keys).astype(str); d = sim.dates
    # --- FinMind
    v = pd.read_parquet(M120.TWD / 'derived' / 'month_revenue.parquet'); v = v[v.security_key.notna() & v.security_key.ne('')].copy()
    v['m'] = pd.to_datetime(v.period_end).dt.to_period('M'); v['stock_id'] = v.stock_id.astype(str); v['security_key'] = v.security_key.astype(str)
    VF = v.pivot_table(index='m', columns='security_key', values='revenue', aggfunc='last').astype(float)
    VF = VF.reindex(pd.period_range(VF.index.min(), VF.index.max(), freq='M')); VF[VF <= 0] = np.nan
    kmap = v[['stock_id', 'm', 'security_key']]
    # --- MOPS
    o = pd.read_parquet(MOPS); o['m'] = pd.PeriodIndex(o.period, freq='M')
    dup = o[o.duplicated(['m', 'stock_id'], keep=False)]; ndup = dup.groupby(['m', 'stock_id']).ngroups
    ndiff = int((dup.groupby(['m', 'stock_id']).rev.nunique() > 1).sum())
    o = o.sort_values(['m', 'stock_id', 'market']).drop_duplicates(['m', 'stock_id'], keep='last')      # 同月兩市場 → sii
    # 代碼：同股票同月的 key；該月 FinMind 沒有者，若該代碼只對應過一個 key 也採用
    o = o.merge(kmap, on=['stock_id', 'm'], how='left')
    one = kmap.drop_duplicates(['stock_id', 'security_key']).groupby('stock_id').security_key.agg(['first', 'size']); one = one[one['size'] == 1]['first']
    nokey = o.security_key.isna(); o.loc[nokey, 'security_key'] = o.loc[nokey, 'stock_id'].map(one); unm = o.security_key.isna().mean()
    o = o[o.security_key.notna()]
    piv = lambda c: o.pivot_table(index='m', columns='security_key', values=c, aggfunc='last').astype(float).reindex(index=pd.period_range(o.m.min(), o.m.max(), freq='M'), columns=VF.columns) * 1000
    A0, A1, A12 = piv('rev'), piv('rev_prev_month'), piv('rev_last_year')
    pos = lambda X: X.where(X > 0)
    ks = pd.period_range('2005-01', '2024-12', freq='M')
    V0 = pos(A0).reindex(ks); V1 = pos(A1).reindex(ks + 1).set_axis(ks); V12 = pos(A12).reindex(ks + 12).set_axis(ks); F = VF.reindex(ks)

    # --- 修正率
    rel = {n: (X / V0 - 1) for n, X in (('V1', V1), ('V12', V12), ('VF', F))}
    yr = ks.year; rows = []
    for y in sorted(set(yr)):
        r = {'年': str(y)}
        for n, R in rel.items():
            x = R[yr == y].to_numpy(); x = x[np.isfinite(x)]; r[f'{n} 任何差異'] = (np.abs(x) > 1e-9).mean(); r[f'{n} >0.5%'] = (np.abs(x) > .005).mean()
        rows.append(r)
    YT = pd.DataFrame(rows).set_index('年')
    tot = {}
    for lab, mk in (('全部', np.ones(len(ks), bool)), ('排除 2012（口徑改變）', yr != 2012)):
        r = {}
        for n, R in rel.items():
            x = R[mk].to_numpy(); x = x[np.isfinite(x)]; r[f'{n} 任何差異'] = (np.abs(x) > 1e-9).mean(); r[f'{n} >0.5%'] = (np.abs(x) > .005).mean()
        tot[lab] = r
    TT = pd.DataFrame(tot).T
    dirr = {}
    for n, R in rel.items():
        x = R[yr != 2012].to_numpy(); x = x[np.isfinite(x) & (np.abs(x) > 1e-9)]; a = np.abs(x)
        dirr[n] = {'筆數': int(len(x)), '上修比例': (x > 0).mean(), '幅度中位': np.median(a), '幅度 P90': np.quantile(a, .9), '幅度 >10% 占比': (a > .1).mean()}
    DR = pd.DataFrame(dirr).T.astype({'筆數': int})
    # FinMind 存的是哪一版（三版都有、且 V0 與最後版不同者）
    eq = lambda X, Y: (X / Y - 1).abs() < 1e-9
    al = V0.notna() & V1.notna() & V12.notna() & F.notna(); al.loc[yr == 2012] = False
    c1 = al & ~eq(V1, V0); c2 = al & eq(V1, V0) & ~eq(V12, V0)
    who = pd.DataFrame({'一個月內就修正（V1≠V0）': {'筆數': int(c1.values.sum()), 'VF＝V0': eq(F, V0).values[c1.values].mean(), 'VF＝V1': eq(F, V1).values[c1.values].mean(), 'VF＝V12': eq(F, V12).values[c1.values].mean()},
                        '之後才修正（V1＝V0≠V12）': {'筆數': int(c2.values.sum()), 'VF＝V0': eq(F, V0).values[c2.values].mean(), 'VF＝V1': eq(F, V1).values[c2.values].mean(), 'VF＝V12': eq(F, V12).values[c2.values].mean()}}).T.astype({'筆數': int})

    # --- 自我檢查
    x = rel['V1'].to_numpy(); fin = np.isfinite(x); rate1 = (np.abs(x[fin]) > 1e-9).mean(); ny = int((YT['V1 任何差異'] > 0).sum())
    self_ok = rate1 >= .001 and ny >= 15

    # --- PIT 名單
    sim.PF = np.array(sim.PF, np.float64); VFsim = sim.PF; L = VF.copy()                       # L：目前為止印出過的最新值；MOPS 沒有者＝FinMind 補值
    src = pd.DataFrame(0, index=VF.index, columns=VF.columns, dtype=np.int8)      # 1＝MOPS
    ci = pd.Index(VF.columns); col = ci.get_indexer(keys)
    rds = [t for t in sim.rd if d[t] <= LASTRB]; want = {d[t].to_period('M') - 1: t for t in rds}
    ident = True; out = []; lists = {}; late = 0; absent = 0
    for m in pd.period_range('2004-11', '2024-11', freq='M'):
        if m in A0.index:
            for A, k in ((A12, m - 12), (A1, m - 1), (A0, m)):
                a = A.loc[m]; g = a > 0
                if k in L.index: L.loc[k, g[g].index] = a[g]; src.loc[k, g[g].index] = 1
            z = A0.loc[m].notna() & ~(A0.loc[m] > 0); late += int((z & (VF.loc[m] > 0)).sum()); L.loc[m, z[z].index] = np.nan; src.loc[m, z[z].index] = 1
            absent += int((A0.loc[m].isna() & (VF.loc[m] > 0)).sum())
        if m not in want: continue
        t = want[m]; cur = set(sim.lists(t).tolist())
        def lst(r):
            keep = VFsim[t].copy(); rr = np.where(col >= 0, r.to_numpy()[np.maximum(col, 0)], np.nan)
            VFsim[t] = rr; sim._lists.pop(t, None); a = sim.pool(t); b = sim.lists(t); VFsim[t] = keep; sim._lists.pop(t, None); return set(a.tolist()), set(b.tolist())
        pf, lf = lst(r4_row(VF, m)); pp, lp = lst(r4_row(L, m))
        ident &= lf == cur; lists[t] = (lf, lp)
        w = src.loc[m - 26:m].to_numpy()[:, [col[j] for j in (pf | pp) if col[j] >= 0]]
        ov = lambda a, b: len(a & b) / max(len(a), len(b)) if max(len(a), len(b)) else np.nan
        k = m if m in ks else None
        inn = lambda S: (np.abs(rel['VF'].loc[m].to_numpy()[[col[j] for j in S if col[j] >= 0]]) if k is not None and S else np.array([]))
        out.append(dict(t=t, 日期=d[t], VF檔數=len(lf), PIT檔數=len(lp), 重疊=ov(lf, lp), R4前10重疊=ov(pf, pp), 補值=1 - w.mean() if w.size else np.nan, _pool=inn(pf), _list=inn(lf)))
    assert ident, 'VF 版名單與現行名單不一致，停止'
    Z = pd.DataFrame(out); Y = Z.日期.dt.year
    per = {}
    for n, a, b in (('2005–15', 2005, 2015), ('2016–24', 2016, 2024), ('2005–06', 2005, 2006), ('2013–14', 2013, 2014)):
        q = Z[(Y >= a) & (Y <= b)]; per[n] = {'月數': int(q.重疊.notna().sum()), '平均重疊': q.重疊.mean(), '最低': q.重疊.min(), '完全相同月': (q.重疊 == 1).sum() / q.重疊.notna().sum(), 'R4 前 10% 重疊': q.R4前10重疊.mean(), 'VF 平均檔數': f'{q.VF檔數.mean():.1f}', 'PIT 平均檔數': f'{q.PIT檔數.mean():.1f}', 'FinMind 補值': q.補值.mean()}
    PT = pd.DataFrame(per).T
    o1, o2 = PT.loc['2005–15', '平均重疊'], PT.loc['2016–24', '平均重疊']; small = o1 >= .95 and o2 >= .95
    cat = lambda c: np.concatenate(Z[c].tolist())
    rr = {}
    for n, x in (('全體', np.abs(rel['VF'].to_numpy()).ravel()), ('R4 前 10%', cat('_pool')), ('x_dh5 名單', cat('_list'))):
        x = x[np.isfinite(x)]; rr[n] = {'筆數': int(len(x)), '任何差異': (x > 1e-9).mean(), '>0.5%': (x > .005).mean()}
    RR = pd.DataFrame(rr).T.astype({'筆數': int})
    YO = Z.groupby(Y).agg(重疊=('重疊', 'mean'), 最低=('重疊', 'min'), 補值=('補值', 'mean')); YO.index = YO.index.astype(str)
    WS = Z.dropna(subset=['重疊']).nsmallest(5, '重疊')[['日期', 'VF檔數', 'PIT檔數', '重疊']].copy(); WS['日期'] = WS.日期.dt.strftime('%Y-%m-%d'); WS = WS.set_index('日期')

    # --- 觀察：只在一邊的股票，到下次換股的報酬（隔日開盤 → 下次隔日開盤；漲停鎖死剔除）
    rdall = sim.rd; G = {'兩邊都有': [], '只在 FinMind': [], '只在 PIT': []}
    for t, (a, b) in lists.items():
        i = rdall.index(t)
        if i + 1 >= len(rdall): continue
        e, x = t + 1, rdall[i + 1] + 1
        for n, S in (('兩邊都有', a & b), ('只在 FinMind', a - b), ('只在 PIT', b - a)):
            for j in S:
                if not (sim.V[e, j] and sim.OA[e, j] > 0) or sim.LU[e, j]: continue
                px = sim.OA[x, j] if sim.V[x, j] and sim.OA[x, j] > 0 else sim.Cf[x, j]
                G[n].append((d[t].year, px / sim.OA[e, j] - 1))
    gr = {}
    for n, g in G.items():
        y = np.array([k[0] for k in g]); r = np.array([k[1] for k in g]); f = lambda s: r[s].mean() if s.any() else np.nan
        gr[n] = {'筆數': int(len(r)), '平均': r.mean() if len(r) else np.nan, '標準誤': r.std(ddof=1) / len(r) ** .5 if len(r) > 1 else np.nan, '2005–15': f(y <= 2015) if len(r) else np.nan, '2016–24': f(y >= 2016) if len(r) else np.nan}
    GR = pd.DataFrame(gr).T.astype({'筆數': int})

    verdict = '無法判定（MOPS 舊頁自我檢查不過）' if not self_ok else '影響小，結案' if small else '重疊率未達 95%，需登記 L 系列以 PIT 營收重跑'
    S = [f'# M-484：X1 主候選營收時點品質（MOPS 重建當時值 vs FinMind）\n', f'**結論：{verdict}**\n',
         f'- 自我檢查：V1 ≠ V0 {rate1:.2%}（判準 ≥ 0.1%）、出現差異的年度 {ny}／20（判準 ≥ 15）→ {"✓" if self_ok else "✗"}',
         f'- x_dh5 名單平均重疊：2005–15 **{o1:.1%}**、2016–24 **{o2:.1%}**（判準皆 ≥ 95%）→ {"✓" if small else "✗"}',
         f'- VF 版名單與現行名單逐月一致：{"是" if ident else "否"}（{len(Z)} 個換股月）',
         f'- 資料對應：MOPS 對不到主檔代碼 {unm:.2%}；同月兩市場重複 {ndup} 組、數字不同 {ndiff} 組；MOPS 當月為 0 或負而 FinMind 有值 {late} 筆；MOPS 當月頁沒有該股而 FinMind 有值 {absent} 筆（後者用 FinMind 補）',
         '\n## 各段名單重疊', md(PT), '\n## 每年重疊', md(YO), '\n## 重疊最差 5 個月', md(WS),
         '\n## 修正率（相對 V0）', md(TT), '\n## 修正率逐年', md(YT), '\n## 修正方向與幅度（排除 2012）', md(DR),
         '\n## 有修正者，FinMind 存的是哪一版（排除 2012）', md(who), '\n## 當月營收 VF 與 V0 不同的比例：全體 vs 名單內', md(RR),
         '\n## 觀察（不列判準）：到下次換股的報酬', md(GR)]
    return dict(summary='\n'.join(S) + '\n', n_variants=0, headline=f'{verdict}（重疊 {o1:.1%}／{o2:.1%}；V1 修正率 {rate1:.2%}）')


if __name__ == '__main__':
    print(main()['summary'])
