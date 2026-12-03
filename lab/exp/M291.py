# M-291：X 名單內最近 3 次季報的獲利確認因子（探索奇數、確認偶數 2005–15；2016–24 一致性）。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M272 import Ctx, block_p
import M120

LT, RT = -0.15, 0.20
BIN = {'F1 三率三升': 'pick', 'F2 虧轉盈': 'pick', 'F3 毛利率連升': 'pick', 'F4 三率三降': 'drop'}


def quarters():
    fs = []
    for y in range(2002, 2026):
        f = M120.TWD / 'derived' / 'financials' / f'{y}.parquet'
        if not f.exists(): continue
        d = pd.read_parquet(f); d = d[(d.statement == 'income') & d.type.isin(['Revenue', 'GrossProfit', 'OperatingIncome', 'IncomeAfterTaxes', 'NetIncome'])]
        fs.append(d[['security_key', 'period_end', 'type', 'value', 'available_date']])
    d = pd.concat(fs); d = d[d.security_key.notna() & d.security_key.ne('')]
    av = d.groupby(['security_key', 'period_end']).available_date.max()
    W = d.pivot_table(index=['security_key', 'period_end'], columns='type', values='value', aggfunc='last')
    W['avail'] = av; W = W.reset_index()
    ni = W['IncomeAfterTaxes'].fillna(W['NetIncome'])
    rev = W['Revenue'].where(W['Revenue'] > 0)
    W['gm'] = W['GrossProfit'] / rev; W['om'] = W['OperatingIncome'] / rev; W['nm'] = ni / rev; W['ni'] = ni
    W['period_end'] = pd.to_datetime(W.period_end); W['avail'] = pd.to_datetime(W.avail)
    return W[['security_key', 'period_end', 'avail', 'gm', 'om', 'nm', 'ni']].sort_values(['security_key', 'period_end'])


def feats(Q, dt):
    q = Q[Q.avail <= dt].groupby('security_key').tail(3)
    g = q.groupby('security_key'); n = g.size(); keys = n[n == 3].index
    q = q[q.security_key.isin(keys)]
    a = q.groupby('security_key').nth(-1).set_index('security_key'); b = q.groupby('security_key').nth(-2).set_index('security_key'); c = q.groupby('security_key').nth(-3).set_index('security_key')
    cons = ((a.period_end - b.period_end).dt.days.between(80, 100)) & ((b.period_end - c.period_end).dt.days.between(80, 100)) & ((dt - a.period_end).dt.days < 200)
    F = pd.DataFrame(index=a.index)
    up = lambda x: (a[x] > b[x]); dn = lambda x: (a[x] < b[x]); ok3 = a[['gm', 'om', 'nm']].notna().all(1) & b[['gm', 'om', 'nm']].notna().all(1)
    F['F1 三率三升'] = np.where(ok3, (up('gm') & up('om') & up('nm')).astype(float), np.nan)
    F['F4 三率三降'] = np.where(ok3, (dn('gm') & dn('om') & dn('nm')).astype(float), np.nan)
    F['F2 虧轉盈'] = np.where(a.ni.notna() & b.ni.notna(), ((b.ni <= 0) & (a.ni > 0)).astype(float), np.nan)
    F['F3 毛利率連升'] = np.where(a.gm.notna() & b.gm.notna() & c.gm.notna(), ((a.gm > b.gm) & (b.gm > c.gm)).astype(float), np.nan)
    F['F5 營益率季變化'] = a.om - b.om
    F.loc[~cons.reindex(F.index).fillna(False).values] = np.nan
    return F


def main():
    C = Ctx(); S, B = C.S, C.B; d = pd.DatetimeIndex(C.d); keys = np.asarray(B.keys).astype(str)
    Q = quarters(); rows = []
    for k, t in enumerate(C.rd):
        if t + 1 >= S.TEND or k + 1 >= len(C.rd) or C.rd[k + 1] + 1 >= S.TEND or d[t].year > 2024 or d[t].year < 2005: continue
        X = S.cands(t, 20.0); X = X[S.V[t + 1, X] & (S.OA[t + 1, X] > 0)]
        if len(X) == 0: continue
        F = feats(Q, d[t]).reindex(keys[X])
        with np.errstate(all='ignore'): r = C.exit_px(k + 1, X) / S.OA[t + 1, X] - 1
        for i, j in enumerate(X):
            rows.append(dict(t=d[t], j=j, odd=bool(C.odd[j]), r=r[i], wr=S.W[t, j], **F.iloc[i].to_dict()))
    D = pd.DataFrame(rows).dropna(subset=['r']); D['ex'] = D.r - D.groupby('t').r.transform('mean')
    samp = {'探索：奇數 2005–15': (True, 2005, 2015), '確認：偶數 2005–15': (False, 2005, 2015), '一致性：全部 2016–24': (None, 2016, 2024)}
    L = ['# M-291：X 名單內最近 3 次季報的獲利確認因子\n']
    L.append(f"X 名單 {D.t.nunique()} 個月、{len(D):,} 筆。覆蓋率（因子非空）：" + '、'.join(f"{c} {D[c].notna().mean():.0%}" for c in list(BIN) + ['F5 營益率季變化']) + '\n')
    res = {}
    for sn, (odd, y0, y1) in samp.items():
        q = D[(D.t.dt.year >= y0) & (D.t.dt.year <= y1)]
        if odd is not None: q = q[q.odd == odd]
        L.append(f'\n## {sn}（{q.t.nunique()} 個月，{len(q):,} 筆）\n')
        L.append('| 因子 | 型態 | 「是」比例 | 是組 每月超額 | 否組 | 差（是−否） | P | 是組 左尾／右尾 | 否組 左尾／右尾 | 計入月數 |'); L.append('|---|---|---|---|---|---|---|---|---|---|')
        for c, typ in BIN.items():
            z = q.dropna(subset=[c]); g = z.groupby(['t', c]).ex.agg(['mean', 'size']).unstack()
            okm = (g['size'].get(1.0, 0) >= 2) & (g['size'].get(0.0, 0) >= 2)
            g = g[okm.fillna(False)] if isinstance(okm, pd.Series) else g.iloc[0:0]
            if len(g) == 0: L.append(f'| {c} | {typ} | {z[c].mean():.0%} | — | — | — | — | — | — | 0 |'); res[(sn, c)] = None; continue
            dif = (g['mean'][1.0] - g['mean'][0.0]).values; pv = block_p(dif if typ == 'pick' else -dif)
            y1_, y0_ = z[z[c] == 1].r, z[z[c] == 0].r
            res[(sn, c)] = dict(d=dif.mean(), p=pv, lt1=(y1_ < LT).mean(), lt0=(y0_ < LT).mean(), rt1=(y1_ > RT).mean(), rt0=(y0_ > RT).mean())
            L.append(f"| {c} | {'挑選' if typ == 'pick' else '剔除'} | {z[c].mean():.0%} | {g['mean'][1.0].mean():+.2%} | {g['mean'][0.0].mean():+.2%} | {dif.mean()*100:+.2f}pt | {pv:.2f} | {(y1_ < LT).mean():.1%}／{(y1_ > RT).mean():.1%} | {(y0_ < LT).mean():.1%}／{(y0_ > RT).mean():.1%} | {len(g)} |")
        c = 'F5 營益率季變化'; z = q.dropna(subset=[c])
        ic = z.groupby('t').apply(lambda g: g[c].rank().corr(g.ex.rank()) if len(g) >= 8 else np.nan).dropna()
        z = z.copy(); z['g3'] = z.groupby('t')[c].transform(lambda s: pd.qcut(s.rank(method='first'), 3, labels=False) if len(s) >= 6 else np.nan)
        hi, lo = z[z.g3 == 2].r, z[z.g3 == 0].r
        res[(sn, c)] = dict(ic=ic.mean(), t=ic.mean() / ic.std() * np.sqrt(len(ic)), lthi=(hi < LT).mean(), ltlo=(lo < LT).mean())
        L.append(f"\n- F5 營益率季變化：IC {ic.mean():+.3f}（t {ic.mean()/ic.std()*np.sqrt(len(ic)):+.1f}，{len(ic)} 月）；最高三分組左尾／右尾 {(hi < LT).mean():.1%}／{(hi > RT).mean():.1%}，最低組 {(lo < LT).mean():.1%}／{(lo > RT).mean():.1%}；高−低每月超額 {(z[z.g3==2].groupby('t').ex.mean() - z[z.g3==0].groupby('t').ex.mean()).mean()*100:+.2f}pt。")
    # 判定
    E, Cf = '探索：奇數 2005–15', '確認：偶數 2005–15'; nom, conf = [], []
    for c, typ in BIN.items():
        e = res.get((E, c))
        if not e: continue
        ok = (e['d'] >= 0.005 and e['p'] >= 0.8 and e['lt1'] <= e['lt0'] and e['rt1'] >= e['rt0'] - 0.02) if typ == 'pick' else (e['d'] <= -0.005 and e['p'] >= 0.8 and e['lt1'] > e['lt0'])
        if ok:
            nom.append(c); f = res.get((Cf, c))
            if f and ((typ == 'pick' and f['d'] >= 0.0025) or (typ == 'drop' and f['d'] <= -0.0025)) and f['p'] >= 0.7: conf.append(c)
    e = res[(E, 'F5 營益率季變化')]
    if e['ic'] > 0 and e['t'] >= 2 and e['lthi'] <= e['ltlo']:
        nom.append('F5 營益率季變化'); f = res[(Cf, 'F5 營益率季變化')]
        if f['ic'] > 0 and f['t'] >= 1.5: conf.append('F5 營益率季變化')
    L.append(f"\n**判定：探索提名 {'、'.join(nom) if nom else '無'}；確認通過 {'、'.join(conf) if conf else '無'}。**（確認集只對提名者判定；未提名者的偶數代碼數字只供參考，不得據以提名。）\n")
    L.append('\n## 與 R4、W%R50 的關係（全部 2005–24）\n')
    L.append('| 因子 | 「是」組 W%R50 中位數 | 「否」組 |'); L.append('|---|---|---|')
    for c in BIN: L.append(f"| {c} | {D[D[c]==1].wr.median():.1f} | {D[D[c]==0].wr.median():.1f} |")
    head = f"探索提名 {'、'.join(nom) if nom else '無'}；確認通過 {'、'.join(conf) if conf else '無'}"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head)


if __name__ == '__main__':
    print(main()['summary'])
