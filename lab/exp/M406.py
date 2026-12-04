# M-406：X 所有訊號的報酬排序曲線（1／3／6 月），對照 U。描述性、非盲。
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full

HS = {'1 月': 20, '3 月': 60, '6 月': 120}
PCT = [1, 2] + list(range(5, 100, 5)) + [98, 99]


def stats(r):
    r = np.asarray(r); pos = r[r > 0].sum(); neg = r[r < 0].sum(); s = np.sort(r); n = len(s); k = max(n // 10, 1)
    return dict(n=n, mean=r.mean(), med=np.median(r), win=(r > 0).mean(), top10=s[-k:].sum() / r.sum() if r.sum() else np.nan,
                bot10=s[:k].sum() / neg if neg else np.nan)


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T = len(d)
    fs = full.FullSim(engine.load_spec('x_dh5'), B); U, OA = fs.U, fs.OA
    CA = np.asarray(B.get('CAff'), np.float64); R4 = np.asarray(B.get('R4M'), np.float64); WR = np.asarray(B.get('WR50'), np.float64)
    RD = [i for i in sorted(fs.rd) if pd.Timestamp('2005-02-01') <= d[i] <= pd.Timestamp('2024-12-31') and i + 121 < T]
    R = {(g, h, e): [] for g in ('X', 'U') for h in HS for e in ('all', '2005–15', '2016–24')}
    for i in RD:
        ent = OA[i + 1]; era = '2005–15' if d[i].year <= 2015 else '2016–24'
        ur = U[i] & np.isfinite(R4[i]); rp = np.full(R4.shape[1], np.nan); rp[ur] = pd.Series(R4[i][ur]).rank(pct=True).to_numpy()
        xs = (rp > 0.9) & (WR[i] < 20) & U[i]
        for hn, h in HS.items():
            o = OA[i + 1 + h].copy(); bad = ~(o > 0); o[bad] = CA[i + 1 + h][bad]
            with np.errstate(all='ignore'): r = o / ent - 1
            ok = (ent > 0) & np.isfinite(r)
            for e in ('all', era):
                R[('U', hn, e)].append(r[U[i] & ok]); R[('X', hn, e)].append(r[xs & ok])
    R = {k: np.concatenate(v) for k, v in R.items()}
    curves = {f'{g}|{h}': np.percentile(R[(g, h, 'all')], PCT).tolist() for g in ('X', 'U') for h in HS}
    (LAB / 'cache' / 'M406').mkdir(parents=True, exist_ok=True); fine = {f'{g}|{h}': np.percentile(R[(g, h, 'all')], np.linspace(0.5, 99.5, 100)).tolist() for g in ('X', 'U') for h in HS}
    pf = {f'{g}|{h}': float(R[(g, h, 'all')][R[(g, h, 'all')] > 0].sum() / -R[(g, h, 'all')][R[(g, h, 'all')] < 0].sum()) for g in ('X', 'U') for h in HS}
    json.dump(dict(pct=PCT, fine=fine, pf=pf, **curves), open(LAB / 'cache' / 'M406' / 'curves.json', 'w'))
    L = ['# M-406：X 所有訊號的報酬排序曲線（全部代碼 2005-02～2024-12，未扣成本）\n', '## 排序曲線（百分位報酬）\n| 持有 | 組 | ' + ' | '.join(f'P{p}' for p in PCT) + ' |\n|' + '---|' * (len(PCT) + 2)]
    shapes = {}
    for h in HS:
        for g in ('X', 'U'): L.append(f'| {h} | {g} | ' + ' | '.join(f'{v:+.0%}' for v in curves[f"{g}|{h}"]) + ' |')
        dif = np.array(curves[f'X|{h}']) - np.array(curves[f'U|{h}']); P = np.array(PCT)
        mid = dif[(P >= 30) & (P <= 70)].mean(); top = dif[P >= 95].mean(); bot = dif[P <= 5].mean()
        sh = 'U 型' if (top >= 3 * mid and bot <= -3 * abs(mid)) else 'J 型曲線' if top >= 3 * mid else '整體平移'
        shapes[h] = sh
        L.append(f'| {h} | X−U | ' + ' | '.join(f'{v:+.1%}' for v in dif) + f' |\n\n{h}：中段差 {mid:+.1%}、右端差 {top:+.1%}、左端差 {bot:+.1%} → **{sh}**\n')
    L.append('## 統計\n| 期間 | 持有 | 組 | 訊號數 | 平均 | 中位數 | 勝率 | 前 10% 占總報酬 | 後 10% 占總虧損 |\n|---|---|---|---|---|---|---|---|---|')
    for e in ('all', '2005–15', '2016–24'):
        for h in HS:
            for g in ('X', 'U'):
                s = stats(R[(g, h, e)])
                L.append(f'| {"全期" if e == "all" else e} | {h} | {g} | {s["n"]:,} | {s["mean"]:+.1%} | {s["med"]:+.1%} | {s["win"]:.0%} | {s["top10"]:.0%} | {s["bot10"]:.0%} |')
    return dict(summary='\n'.join(L), headline='形狀：' + '、'.join(f'{h} {s}' for h, s in shapes.items()), n_variants=0)
