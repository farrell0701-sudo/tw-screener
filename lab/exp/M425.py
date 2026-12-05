# M-425：廣度頂背離後轉負（T1／T2）與底背離（D）事件，之後 3／6／9 個月各策略報酬（描述，非盲）。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M416 import setup

HS = [63, 126, 189]; END = pd.Timestamp('2024-11-24')


def main():
    B, d, fs = setup(); U = fs.U; T = len(d)
    CA = np.asarray(B.get('CAff'), np.float64); V = np.asarray(B.F['VALID'], bool)
    C = pd.DataFrame(np.where(V, CA, np.nan)).ffill()
    hi = C.rolling(250, min_periods=200).max().to_numpy(); lo = C.rolling(250, min_periods=200).min().to_numpy(); c = C.to_numpy()
    with np.errstate(all='ignore'):
        nh = np.where(U, (c >= 0.95 * hi).astype(float), np.nan); nl = np.where(U, (c <= 1.05 * lo).astype(float), np.nan)
    B1 = pd.Series(np.nanmean(nh, axis=1) - np.nanmean(nl, axis=1), index=d); Bs = B1.rolling(20).mean()
    P = B.P['index']['TAIEX_P'].reindex(d).ffill(); TR = B.P['index']['TAIEX_TR'].reindex(d).ffill()
    PH = P.rolling(250, min_periods=200).max(); PL60 = P.rolling(60).min()
    xm = pd.read_pickle(LAB / 'cache' / 'M412' / 'xmean.pkl')
    z = np.load(LAB / 'results' / 'L163' / 'series.npz', allow_pickle=True)
    L163 = pd.DataFrame(z['values'], index=pd.to_datetime(z['dates'], unit='D'), columns=z['names'])
    S = {'加權報酬指數': TR.pct_change(), 'X 主候選': xm, '定版合併版': L163['merge_A'], 'V4.1': L163['V_A']}
    S = {k: v.reindex(d) for k, v in S.items()}
    def fwd(i, h, s):
        seg = s.iloc[i + 1:i + 1 + h]
        if seg.isna().mean() > 0.2 or i + h >= T or d[min(i + h, T - 1)] > pd.Timestamp('2026-11-13'): return np.nan
        return (1 + seg.fillna(0)).prod() - 1
    ev = {'T1 廣度轉負': [], 'T2 頂背離後轉負': [], 'D 底背離': []}
    armed = False; lastD = -999
    for i in range(300, T):
        if d[i] > END: break
        if Bs.iloc[i] >= 0.25: armed = True
        if armed and Bs.iloc[i - 1] >= 0 and Bs.iloc[i] < 0 and (Bs.iloc[i - 250:i] >= 0.25).any():
            ev['T1 廣度轉負'].append(i); armed = False
            w = slice(i - 250, i); pw = P.iloc[w]; bw = Bs.iloc[w]; newhi = pw[pw >= PH.iloc[w] * 0.9999]
            if len(newhi):
                k = newhi.index[-1]
                if Bs.loc[k] <= 0.6 * bw.max(): ev['T2 頂背離後轉負'].append(i)
        if P.iloc[i] <= PL60.iloc[i] * 1.03 and i - lastD >= 60:
            w = B1.iloc[i - 40:i + 1].to_numpy(); cnt = 0; below = False
            for v in w:
                if v < -0.10: below = True
                elif v >= -0.05 and below: cnt += 1; below = False
            if cnt >= 2: ev['D 底背離'].append(i); lastD = i
    L = ['# M-425：廣度背離事件後各策略 3／6／9 個月報酬（2005～2024-11-24，非盲描述）\n']
    for nm, idx in ev.items():
        L.append(f'\n## {nm}（{len(idx)} 次）\n| 觸發日 | 當時指數距一年高 | ' + ' | '.join(f'{k} 3／6／9 月' for k in S) + ' | 之後 9 月內指數最大跌幅 | 真／假 |\n|' + '---|' * (len(S) + 4))
        agg = {k: {h: [] for h in HS} for k in S}; hits = []
        for i in idx:
            cells = []
            for k, s in S.items():
                vals = [fwd(i, h, s) for h in HS]
                for h, v in zip(HS, vals): agg[k][h].append(v)
                cells.append('／'.join('—' if not np.isfinite(v) else f'{v:+.0%}' for v in vals))
            seg = TR.iloc[i:min(i + 190, T)]; mdd = (seg / seg.cummax()).min() - 1 if nm != 'D 底背離' else (seg / seg.iloc[0]).min() - 1
            real = (mdd <= -0.15) if nm != 'D 底背離' else (mdd > -0.10)
            hits.append(real)
            L.append(f'| {d[i]:%Y-%m-%d} | {P.iloc[i] / PH.iloc[i] - 1:.0%} | ' + ' | '.join(cells) + f' | {mdd:.0%} | {"真" if real else "假"} |')
        L.append('| **平均** | | ' + ' | '.join('／'.join(f'{np.nanmean(agg[k][h]):+.0%}' if np.isfinite(np.nanmean(agg[k][h]) if len(agg[k][h]) else np.nan) else '—' for h in HS) for k in S) + f' | | 真 {sum(hits)}／{len(hits)} |')
    L.append('\n真訊號定義：頂部類＝之後 9 個月內加權報酬指數自高點回落 ≥ 15%；底部類＝觸發後 9 個月內未再比觸發日跌 ≥ 10%。')
    head = '；'.join(f'{k} {len(v)} 次' for k, v in ev.items())
    L.insert(1, f'**{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
