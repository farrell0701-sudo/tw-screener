# M-405：X 股池分位曲線（R4 20 分位；X 營收池內 W%R50 10 分位）× 1／3／6 月。描述性、非盲。
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full

HS = {'1 月': 20, '3 月': 60, '6 月': 120}
ERAS = [('2005–15', '2005-02-01', '2015-12-31'), ('2016–24', '2016-01-01', '2024-12-31')]


def bins(v, k):
    q = pd.Series(v).rank(pct=True, method='first').to_numpy(); return np.clip(np.ceil(q * k).astype(int) - 1, 0, k - 1)


def shape(c):
    c = np.asarray(c); k = len(c); mid = c[int(k * .3):int(k * .7)].mean(); rho = pd.Series(c).corr(pd.Series(np.arange(k)), method='spearman')
    if c[0] - mid >= .01 and c[-1] - mid >= .01: return 'U 型'
    if c[-1] - c[-2] >= .01 and c[-1] - mid >= .02: return 'J 型曲線'
    return '單調平滑' if rho >= .8 else '平坦／雜亂'


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T = len(d)
    fs = full.FullSim(engine.load_spec('x_dh5'), B); U, OA = fs.U, fs.OA
    CA = np.asarray(B.get('CAff'), np.float64); R4 = np.asarray(B.get('R4M'), np.float64); WR = np.asarray(B.get('WR50'), np.float64)
    RD = [i for i in sorted(fs.rd) if pd.Timestamp('2005-02-01') <= d[i] <= pd.Timestamp('2024-12-31') and i + 121 < T]
    acc = {(c, h, e): [] for c in ('R4', 'WR') for h in HS for e in ('all',) + tuple(x[0] for x in ERAS)}
    for i in RD:
        ent = OA[i + 1]; era = next(n for n, a, b in ERAS if pd.Timestamp(a) <= d[i] <= pd.Timestamp(b))
        for hn, h in HS.items():
            o = OA[i + 1 + h].copy(); bad = ~(o > 0); o[bad] = CA[i + 1 + h][bad]
            with np.errstate(all='ignore'): r = o / ent - 1
            m = U[i] & (ent > 0) & np.isfinite(r) & np.isfinite(R4[i])
            js = np.nonzero(m)[0]; x = r[js] - r[js].mean(); b = bins(R4[i][js], 20)
            row = np.array([x[b == k].mean() for k in range(20)])
            top = b >= 18; jw = top & np.isfinite(WR[i][js]); bw = bins(WR[i][js][jw], 10)
            roww = np.array([x[jw][bw == k].mean() if (bw == k).any() else np.nan for k in range(10)])
            for e in ('all', era): acc[('R4', hn, e)].append(row); acc[('WR', hn, e)].append(roww)
    out = {f'{c}|{h}|{e}': np.nanmean(v, axis=0).tolist() for (c, h, e), v in acc.items()}
    (LAB / 'cache' / 'M405').mkdir(parents=True, exist_ok=True); json.dump(out, open(LAB / 'cache' / 'M405' / 'curves.json', 'w'))
    L = [f'# M-405：X 股池分位曲線（全部代碼，2005-02～2024-12，{len(RD)} 個月；超額＝減同日 U 平均）\n']
    for c, nm, k in (('R4', '曲線一：U 內 R4 20 分位（V1 低～V20 高；V19～V20＝X 營收池）', 20), ('WR', '曲線二：X 營收池內 W%R50 10 分位（D1＝最貼近 50 日高）', 10)):
        L.append(f'## {nm}\n| 期間 | 持有 | ' + ' | '.join(f'{"V" if c == "R4" else "D"}{j + 1}' for j in range(k)) + ' | 形狀 |\n|' + '---|' * (k + 3))
        for e in ('all', '2005–15', '2016–24'):
            for h in HS:
                v = out[f'{c}|{h}|{e}']; vv = v if c == 'R4' else v[::-1]  # 曲線二：形狀以「越貼近高點越右」判斷
                L.append(f'| {"全期" if e == "all" else e} | {h} | ' + ' | '.join(f'{z:+.1%}' for z in v) + f' | {shape(vv)} |')
        L.append('')
    return dict(summary='\n'.join(L), headline='X 股池分位曲線', n_variants=0)
