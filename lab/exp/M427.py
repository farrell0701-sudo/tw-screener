# M-427：三策略回檔與市場廣度 B1 的關係（2005～2024-11-24）。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M416 import setup
from M426 import episodes

END = pd.Timestamp('2024-11-24'); Q = [-0.10, 0.02, 0.12, 0.23]


def main():
    B, d, fs = setup(); U = fs.U; T = len(d)
    CA = np.asarray(B.get('CAff'), np.float64); V = np.asarray(B.F['VALID'], bool); C = pd.DataFrame(np.where(V, CA, np.nan)).ffill()
    hi = C.rolling(250, min_periods=200).max().to_numpy(); lo = C.rolling(250, min_periods=200).min().to_numpy(); c = C.to_numpy()
    with np.errstate(all='ignore'):
        B1 = pd.Series(np.nanmean(np.where(U, (c >= 0.95 * hi).astype(float), np.nan), axis=1) - np.nanmean(np.where(U, (c <= 1.05 * lo).astype(float), np.nan), axis=1), index=d)
    z = np.load(LAB / 'results' / 'L163' / 'series.npz', allow_pickle=True)
    L163 = pd.DataFrame(z['values'], index=pd.to_datetime(z['dates'], unit='D'), columns=z['names'])
    S = {'X 主候選': pd.read_pickle(LAB / 'cache' / 'M426' / 'xdh5_full.pkl'), 'X1': L163['X_A'], 'V4.1': L163['V_A'], '加權報酬指數': B.P['index']['TAIEX_TR'].reindex(d).ffill().pct_change()}
    S = {k: v.reindex(d).fillna(0) for k, v in S.items()}
    rows = []
    for i in range(260, T - 61, 20):
        if d[i] > END: break
        q = int(np.searchsorted(Q, B1.iloc[i - 1], side='right'))
        for k, r in S.items():
            e = (1 + r.iloc[i + 1:i + 61]).cumprod(); rows.append(dict(k=k, q=q, r=e.iloc[-1] - 1, dd=min(e.min() - 1, 0)))
    D = pd.DataFrame(rows)
    L = ['# M-427：三策略回檔與市場廣度 B1（2005-02～2024-11-24）\n', '## A 依前一日廣度五分位：未來 60 日報酬／60 日內跌 ≥ 10% 比例\n| 策略 | ' + ' | '.join(['Q1 最低', 'Q2', 'Q3', 'Q4', 'Q5 最高']) + ' | Q1 ÷ Q5 跌幅比例倍數 |\n|' + '---|' * 7]
    for k in S:
        s = D[D.k == k]; cells = []
        for q in range(5):
            z_ = s[s.q == q]; cells.append(f'{z_.r.mean():+.1%}／{(z_.dd <= -0.10).mean():.0%}（{len(z_)}）')
        a, b = (s[s.q == 0].dd <= -0.10).mean(), (s[s.q == 4].dd <= -0.10).mean()
        L.append(f'| {k} | ' + ' | '.join(cells) + f' | {a / b if b > 0 else float("inf"):.1f} |')
    L.append('\n## B 回檔段（≥ 10%，前高在 2024-11-24 前）的廣度\n| 策略 | 前高 | 深度 | 前高前 20 日 B1 | 前高日 B1 | 谷底日 B1 | 前高日 B1 < 前 60 日最高 × 0.5 |\n|---|---|---|---|---|---|---|')
    weak = {}
    for k in ('X 主候選', 'X1', 'V4.1'):
        ep, _ = episodes(S[k].loc['2005-01-01':'2026-11-13']); ws = []
        for s_, t, rcv, m in ep:
            if s_ > END: continue
            i = d.get_loc(s_); w = B1.iloc[i] < 0.5 * B1.iloc[i - 60:i].max(); ws.append(w)
            L.append(f'| {k} | {s_:%Y-%m-%d} | {m:.1%} | {B1.iloc[i - 20]:+.2f} | {B1.iloc[i]:+.2f} | {B1.loc[t] if t <= END else float("nan"):+.2f} | {"是" if w else "否"} |')
        weak[k] = (sum(ws), len(ws))
    L.append('\n前高日廣度已先走弱（< 前 60 日最高的一半）：' + '；'.join(f'{k} {a}／{b}' for k, (a, b) in weak.items()))
    return dict(summary='\n'.join(L) + '\n', headline='三策略回檔與廣度', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
