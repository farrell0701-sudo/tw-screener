# M-430：X 主候選資金曲線的布林通道（20 日、±2 SD）上穿／下穿事件與之後表現。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))

HS = [5, 20, 60, 120]


def main():
    x = pd.read_pickle(LAB / 'cache' / 'M426' / 'xdh5_full.pkl').loc['2005-01-01':'2026-11-13'].fillna(0)
    e = (1 + x).cumprod(); ma = e.rolling(20).mean(); sd = e.rolling(20).std(); up, lo = ma + 2 * sd, ma - 2 * sd
    n = len(e); ev = {'上穿上軌': [], '下穿下軌': []}; last = {k: -99 for k in ev}
    for i in range(21, n):
        if e.iloc[i] > up.iloc[i] and e.iloc[i - 1] <= up.iloc[i - 1] and i - last['上穿上軌'] >= 20: ev['上穿上軌'].append(i); last['上穿上軌'] = i
        if e.iloc[i] < lo.iloc[i] and e.iloc[i - 1] >= lo.iloc[i - 1] and i - last['下穿下軌'] >= 20: ev['下穿下軌'].append(i); last['下穿下軌'] = i
    def fwd(i, h): return e.iloc[i + h] / e.iloc[i] - 1 if i + h < n else np.nan
    L = ['# M-430：X 主候選資金曲線的布林通道事件（20 日、±2 標準差；路徑平均資金曲線）\n']
    for per, a, b in (('2005-02～2024-12', '2005-02-01', '2024-12-31'), ('2025-01～2026-11（僅描述）', '2025-01-01', '2026-11-13')):
        idx_all = [i for i in range(21, n) if pd.Timestamp(a) <= e.index[i] <= pd.Timestamp(b)]
        base = {h: np.nanmean([fwd(i, h) for i in idx_all]) for h in HS}
        L.append(f'\n## {per}\n| 事件 | 次數 | ' + ' | '.join(f'{h} 日' for h in HS) + ' | 60 日內最大跌幅（中位數） | 60 日內跌 ≥ 10% 比例 |\n|' + '---|' * (len(HS) + 4))
        L.append('| 全部日子（基準） | ' + f'{len(idx_all)} | ' + ' | '.join(f'{base[h]:+.2%}' for h in HS) + ' | | |')
        for k, v in ev.items():
            vi = [i for i in v if pd.Timestamp(a) <= e.index[i] <= pd.Timestamp(b)]
            if not vi: continue
            dd = [(e.iloc[i:min(i + 61, n)] / e.iloc[i]).min() - 1 for i in vi]
            L.append(f'| {k} | {len(vi)} | ' + ' | '.join(f'{np.nanmean([fwd(i, h) for i in vi]):+.2%}' for h in HS) + f' | {np.median(dd):.1%} | {np.mean(np.array(dd) <= -0.10):.0%} |')
        L.append('\n事件後勝率（20／60 日報酬 > 0）：' + '；'.join(f"{k} {np.mean([fwd(i, 20) > 0 for i in v if pd.Timestamp(a) <= e.index[i] <= pd.Timestamp(b) and np.isfinite(fwd(i, 20))]):.0%}／{np.mean([fwd(i, 60) > 0 for i in v if pd.Timestamp(a) <= e.index[i] <= pd.Timestamp(b) and np.isfinite(fwd(i, 60))]):.0%}" for k, v in ev.items() if any(pd.Timestamp(a) <= e.index[i] <= pd.Timestamp(b) for i in v)))
    return dict(summary='\n'.join(L) + '\n', headline='X 資金曲線布林通道事件', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
