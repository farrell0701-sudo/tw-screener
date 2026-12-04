# M-417：X 選股內塞貨度 SG＝(應收＋應收票據＋存貨) 年增 − 季營收年增；最高 1/3 vs 其餘。2013 年後。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import M120
from M416 import setup, terciles, xsel
from M403 import nw

TYPES = ['AccountsReceivableNet', 'BillsReceivableNet', 'Inventories']


def sg_table():
    fr = []
    for y in range(2012, 2026):
        x = pd.read_parquet(M120.TWD / 'derived' / 'financials' / f'{y}.parquet', columns=['security_key', 'statement', 'period_end', 'type', 'value', 'available_date'])
        fr.append(x[(x.statement == 'balance') & x.type.isin(TYPES) & x.security_key.notna() & x.security_key.ne('')])
    f = pd.concat(fr); f['period_end'] = pd.to_datetime(f.period_end); f['available_date'] = pd.to_datetime(f.available_date)
    A = f.pivot_table(index=['security_key', 'period_end'], columns='type', values='value', aggfunc='last').reindex(columns=TYPES).fillna(0).sum(axis=1)
    av = f.groupby(['security_key', 'period_end']).available_date.max()
    m = pd.read_parquet(M120.TWD / 'derived' / 'month_revenue.parquet'); m = m[m.security_key.notna() & m.security_key.ne('')]
    m['q'] = pd.to_datetime(m.period_end).dt.to_period('Q')
    Rq = m.groupby(['security_key', 'q']).revenue.agg(['sum', 'count']); Rq = Rq[Rq['count'] == 3]['sum']
    df = pd.DataFrame({'A': A, 'av': av}).reset_index(); df['q'] = df.period_end.dt.to_period('Q')
    df = df.merge(Rq.rename('R').reset_index(), on=['security_key', 'q'], how='left').sort_values(['security_key', 'q'])
    g = df.groupby('security_key')
    df['A4'] = g.A.shift(4); df['R4'] = g.R.shift(4); df['q4'] = g.q.shift(4)
    ok = (df.q4 == df.q - 4) & (df.A4 > 0) & (df.R4 > 0) & (df.R > 0)
    df['SG'] = np.where(ok, (df.A / df.A4 - 1) - (df.R / df.R4 - 1), np.nan)
    return df.dropna(subset=['SG'])[['security_key', 'av', 'SG']]


def main(parity=1, tag='M-417'):
    B, d, fs = setup(); keys = pd.Index(np.asarray(B.keys).astype(str)); T = sg_table().sort_values('av')
    def fac(i):
        t = d[i]; s = T[T.av < t].groupby('security_key').SG.last()          # 期限日當天收盤後才可用 → 取樣日須在其後
        return s.reindex(keys).to_numpy(np.float64)
    D = terciles(B, d, fs, fac, parity, '2013-06-01', '2024-12-31', mode='te')
    dd = (D.hi60 - D.lo60).dropna(); mm, tt = nw(dd)
    hl, ll, hr, lr = D.hiL.mean(), D.loL.mean(), D.hiR.mean(), D.loR.mean()
    ok = mm <= -0.015 and tt <= -2 and hl - ll >= 0.01 and lr - hr <= 0.01
    eras = []
    for nm, a, b in (('2013–18', '2013', '2018'), ('2019–24', '2019', '2024')):
        s = D[(D.t >= a) & (D.t <= b + '-12-31')]; eras.append((nm, *nw((s.hi60 - s.lo60).dropna()), len(s)))
    head = f"{'提名' if ok else '不提名'}：SG 最高 1/3 − 其餘 60 日 {mm:+.2%}（t {tt:.1f}）"
    L = [f'# {tag}：X 選股內塞貨度（{"奇數" if parity else "偶數"}代碼 2013-06～2024-12，{len(D)} 個月；超額＝減同日 U 平均）\n', f'**{head}**\n',
         '| 組 | 平均檔數 | 20 日 | 60 日 | 60 日左尾 | 60 日右尾 |\n|---|---|---|---|---|---|',
         f'| SG 最高 1/3（疑似塞貨） | {D.nhi.mean():.1f} | {D.hi20.mean():+.2%} | {D.hi60.mean():+.2%} | {hl:.1%} | {hr:.1%} |',
         f'| 其餘 2/3 | {D.nlo.mean():.1f} | {D.lo20.mean():+.2%} | {D.lo60.mean():+.2%} | {ll:.1%} | {lr:.1%} |',
         '\n分期（最高 1/3 − 其餘，60 日）：' + '；'.join(f'{n} {m:+.2%}（t {t:.1f}，{k} 月）' for n, m, t, k in eras)]
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
