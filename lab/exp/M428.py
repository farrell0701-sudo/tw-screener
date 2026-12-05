# M-428：X 主候選相對強弱（RS20）與回檔旗標（XDD）能否領先大盤。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M416 import setup

END = pd.Timestamp('2024-11-24')


def main():
    B, d, fs = setup(); T = len(d)
    x = pd.read_pickle(LAB / 'cache' / 'M426' / 'xdh5_full.pkl').reindex(d).fillna(0)
    TR = B.P['index']['TAIEX_TR'].reindex(d).ffill(); ex = (1 + x).cumprod(); xdd = ex / ex.cummax() - 1
    rows = []
    for i in range(280, T - 61, 20):
        if d[i] > END: break
        t = i - 1; rs = (ex.iloc[t] / ex.iloc[t - 20] - 1) - (TR.iloc[t] / TR.iloc[t - 20] - 1)
        seg = TR.iloc[i:i + 61] / TR.iloc[i]
        rows.append(dict(t=d[i], rs=rs, xdd=xdd.iloc[t] <= -0.10, r60=seg.iloc[-1] - 1, hit=seg.min() - 1 <= -0.10))
    D = pd.DataFrame(rows); D['per'] = np.where(D.t.dt.year <= 2015, '探索 2005–15', '確認 2016–2024-11')
    q = D[D.per.str.startswith('探索')].rs.quantile([0.2, 0.4, 0.6, 0.8]).to_numpy(); D['q'] = np.searchsorted(q, D.rs, side='right')
    L = ['# M-428：X 主候選相對強弱能否領先大盤（每 20 個交易日取樣；大盤＝加權報酬指數）\n',
         f'RS20 探索期五分位門檻：{", ".join(f"{v:+.1%}" for v in q)}\n', '## RS20（X 近 20 日 − 大盤近 20 日）\n| 期間 | ' + ' | '.join(f'Q{k + 1}' for k in range(5)) + ' |\n|' + '---|' * 6]
    ok_rs = []
    for per in D.per.unique():
        s = D[D.per == per]; cells = [f'{s[s.q == k].r60.mean():+.1%}／{s[s.q == k].hit.mean():.0%}（{(s.q == k).sum()}）' for k in range(5)]
        L.append(f'| {per}（大盤 60 日報酬／跌 ≥ 10% 比例） | ' + ' | '.join(cells) + ' |')
        lo, hi = s[s.q == 0], s[s.q == 4]; ok_rs.append(lo.hit.mean() >= 1.5 * max(hi.hit.mean(), 1e-9) and lo.r60.mean() < hi.r60.mean())
    L.append(f'\nRS20 領先：{"是" if all(ok_rs) else "否"}')
    L.append('\n## XDD（X 主候選距前高 ≤ −10%）\n| 期間 | 旗標真：大盤 60 日報酬／跌 ≥ 10% 比例（筆） | 旗標假 | 命中／假警報 |\n|---|---|---|---|')
    ok_x = []
    for per in D.per.unique():
        s = D[D.per == per]; a, b = s[s.xdd], s[~s.xdd]
        L.append(f'| {per} | {a.r60.mean():+.1%}／{a.hit.mean():.0%}（{len(a)}） | {b.r60.mean():+.1%}／{b.hit.mean():.0%}（{len(b)}） | {int(a.hit.sum())}／{int((~a.hit).sum())} |')
        ok_x.append(a.hit.mean() >= 1.5 * max(b.hit.mean(), 1e-9))
    L.append(f'\nXDD 領先：{"是" if all(ok_x) else "否"}')
    head = f'RS20 領先：{"是" if all(ok_rs) else "否"}；XDD 領先：{"是" if all(ok_x) else "否"}'
    L.insert(1, f'**{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
