# M-426：X 主候選、X1、V4.1 的回檔段（≥10%）時期與同期大盤、廣度。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M416 import setup
import engine, full, evalu as E


def episodes(r, th=-0.10):
    e = (1 + r.fillna(0)).cumprod(); peak = e.cummax(); dd = e / peak - 1; out = []; i = 0; n = len(e); idx = e.index
    while i < n:
        if dd.iloc[i] < 0:
            s = i - 1 if i > 0 else 0; j = i
            while j < n and dd.iloc[j] < 0: j += 1
            seg = dd.iloc[i:j]; m = seg.min()
            if m <= th: out.append((idx[s], seg.idxmin(), idx[j] if j < n else None, m))
            i = j
        else: i += 1
    return out, dd


def main():
    B, d, fs = setup(); U = fs.U
    cache = LAB / 'cache' / 'M426' / 'xdh5_full.pkl'
    if cache.exists(): xm = pd.read_pickle(cache)
    else:
        sim = full.FullSim(engine.load_spec('x_dh5'), B); xm = E.path_mean(sim.run(100, seed_base=1000, end='2026-11-13')['paths'])
        cache.parent.mkdir(parents=True, exist_ok=True); xm.to_pickle(cache)
    z = np.load(LAB / 'results' / 'L163' / 'series.npz', allow_pickle=True)
    L163 = pd.DataFrame(z['values'], index=pd.to_datetime(z['dates'], unit='D'), columns=z['names'])
    TR = B.P['index']['TAIEX_TR'].reindex(d).ffill()
    CA = np.asarray(B.get('CAff'), np.float64); V = np.asarray(B.F['VALID'], bool); C = pd.DataFrame(np.where(V, CA, np.nan)).ffill()
    hi = C.rolling(250, min_periods=200).max().to_numpy(); lo = C.rolling(250, min_periods=200).min().to_numpy(); c = C.to_numpy()
    with np.errstate(all='ignore'):
        B1 = pd.Series(np.nanmean(np.where(U, (c >= 0.95 * hi).astype(float), np.nan), axis=1) - np.nanmean(np.where(U, (c <= 1.05 * lo).astype(float), np.nan), axis=1), index=d)
    S = {'X 主候選': xm.loc['2005-01-01':], 'X1': L163['X_A'], 'V4.1': L163['V_A']}
    L = ['# M-426：回檔段（≥ 10%）時期（2005-01～2026-11-13；路徑平均序列，深度偏淺，只看時期）\n']
    under = {}
    for nm, r in S.items():
        r = r.reindex(d).loc['2005-01-01':'2026-11-13']; ep, dd = episodes(r); under[nm] = dd < -0.05
        L.append(f'\n## {nm}（{len(ep)} 段）\n| 前高 | 谷底 | 回復 | 深度 | 前高→谷底（交易日） | 前高→回復（交易日） | 同期大盤（前高→谷底） | 谷底日廣度 |\n|---|---|---|---|---|---|---|---|')
        for s, t, rcv, m in ep:
            n1 = d.get_loc(t) - d.get_loc(s); n2 = (d.get_loc(rcv) - d.get_loc(s)) if rcv is not None else None
            L.append(f'| {s:%Y-%m-%d} | {t:%Y-%m-%d} | {rcv:%Y-%m-%d}' if rcv is not None else f'| {s:%Y-%m-%d} | {t:%Y-%m-%d} | 未回復', )
            L[-1] += f' | {m:.1%} | {n1} | {n2 if n2 is not None else "—"} | {TR.loc[t] / TR.loc[s] - 1:+.1%} | {B1.loc[t]:+.2f} |'
    a = pd.DataFrame(under).dropna()
    L.append('\n## 同時在回檔中（各自距前高 > 5%）的日子比例\n' + '；'.join(f'{x} 與 {y}：{(a[x] & a[y]).mean() / max((a[x] | a[y]).mean(), 1e-9):.0%}' for x, y in (('X 主候選', 'X1'), ('X 主候選', 'V4.1'), ('X1', 'V4.1'))) + '（＝兩者同時回檔天數 ÷ 任一回檔天數）')
    return dict(summary='\n'.join(L) + '\n', headline='回檔時期', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
