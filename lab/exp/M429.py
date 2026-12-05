# M-429：V4.1 回檔與窄幅度 NS（加權報酬指數 − U 等權）。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M416 import setup
from M426 import episodes


def main():
    B, d, fs = setup(); U = fs.U
    CA = np.asarray(B.get('CAff'), np.float64); V = np.asarray(B.F['VALID'], bool)
    with np.errstate(all='ignore'): r = CA[1:] / CA[:-1] - 1
    r = np.vstack([np.full((1, CA.shape[1]), np.nan), r]); r[~(V & U)] = np.nan; r[np.abs(r) > 0.5] = np.nan
    EW = pd.Series(np.nanmean(r, axis=1), index=d).fillna(0)
    TRr = B.P['index']['TAIEX_TR'].reindex(d).ffill().pct_change().fillna(0)
    z = np.load(LAB / 'results' / 'L163' / 'series.npz', allow_pickle=True)
    v = pd.Series(z['values'][:, list(z['names']).index('V_A')], index=pd.to_datetime(z['dates'], unit='D')).reindex(d).fillna(0)
    v = v.loc['2005-01-01':'2026-11-13']; ce, ctr = (1 + EW).cumprod(), (1 + TRr).cumprod()
    ep, _ = episodes(v)
    L = ['# M-429：V4.1 回檔與窄幅度 NS（加權報酬指數 − U 等權報酬）\n', '## A 各回檔段（前高 → 谷底）\n| 前高 | 谷底 | V4.1 | 大盤 | U 等權 | NS | NS 在同長度滾動區間的百分位 | 類別 |\n|---|---|---|---|---|---|---|---|']
    up_hits = []
    for s, t, rcv, m in ep:
        i, j = d.get_loc(s), d.get_loc(t); n = j - i
        tr = ctr.iloc[j] / ctr.iloc[i] - 1; ew = ce.iloc[j] / ce.iloc[i] - 1; ns = tr - ew
        roll = (ctr / ctr.shift(n) - 1) - (ce / ce.shift(n) - 1); pct = (roll.dropna() < ns).mean()
        cat = '大盤上漲' if tr > 0 else '大盤下跌'
        if cat == '大盤上漲': up_hits.append(pct >= 0.7)
        L.append(f'| {s:%Y-%m-%d} | {t:%Y-%m-%d} | {m:.1%} | {tr:+.1%} | {ew:+.1%} | {ns:+.1%} | {pct:.0%} | {cat} |')
    L.append('\n## B V4.1 滾動 60 日報酬 與 NS 60 日 的相關（每 20 日取樣）')
    cv = (1 + v).cumprod().reindex(d); cors = []
    for nm, a, b in (('2005–15', '2005-03-01', '2015-12-31'), ('2016–2026-11', '2016-01-01', '2026-11-13')):
        idx = [k for k in range(60, len(d), 20) if pd.Timestamp(a) <= d[k] <= pd.Timestamp(b)]
        x = [cv.iloc[k] / cv.iloc[k - 60] - 1 for k in idx]; y = [(ctr.iloc[k] / ctr.iloc[k - 60] - 1) - (ce.iloc[k] / ce.iloc[k - 60] - 1) for k in idx]
        c = pd.Series(x).corr(pd.Series(y)); cors.append(c); L.append(f'- {nm}：{c:+.2f}（{len(idx)} 筆）')
    ok = len(up_hits) > 0 and np.mean(up_hits) >= 0.75 and all(c < -0.1 for c in cors)
    head = f'推測{"成立" if ok else "不成立"}：大盤上漲類回檔中 NS 偏高（≥ 70 百分位）{sum(up_hits)}／{len(up_hits)}；相關 ' + '、'.join(f'{c:+.2f}' for c in cors)
    L.insert(1, f'**{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
