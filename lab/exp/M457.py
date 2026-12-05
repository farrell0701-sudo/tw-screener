# M-457：價格領先營收——x_dh5 名單的「距高 ≤ 5%」是否在營收公布前形成。判準見 registry_M.md M-457。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full

START, END = pd.Timestamp('2005-02-01'), pd.Timestamp('2024-11-24')
TH = -0.05


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
    V = np.asarray(B.F['VALID'], bool); U = np.asarray(B.get('U'), bool) & V
    DH = np.asarray(B.get('DHC250'), np.float64); WR = np.asarray(B.get('WR50'), np.float64)
    CA = np.asarray(B.F['CA'], np.float64); Cf = np.asarray(B.get('CAff'), np.float64); af = np.where(CA > 0, Cf / CA, np.nan)
    OA = np.asarray(B.get('OA'), np.float64); OA = np.where(V & (OA > 0), OA * af, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy()
    CAv = np.where(V & (Cf > 0), Cf, np.nan); CAf = pd.DataFrame(CAv).ffill().to_numpy()
    odd = (pd.Series(np.asarray(B.sid).astype(str)).str[-1].map(lambda c: int(c) % 2 == 1 if c.isdigit() else False)).to_numpy()
    xs = full.FullSim(engine.load_spec('x_dh5'), B)
    rd = [t for t in xs.rd if START <= d[t] <= END and t + 62 < T]

    def exc(e0, e1, mask):
        r = np.clip(OAf[min(e1, T - 1)] / OA[e0] - 1, -0.5, 0.95); bm = np.nanmean(r[mask & np.isfinite(OA[e0])]); return r - bm

    def runup(e0, j):
        seg = CAf[e0:min(e0 + 60, T), j]; return np.nanmax(seg) / OA[e0, j] - 1 if np.isfinite(OA[e0, j]) else np.nan

    A, Bw, C = [], [], []
    for a in rd:
        mstart = int(d.searchsorted(d[a].to_period('M').start_time)); tm = mstart - 1; tb = tm - 21
        if tb < 0: continue
        pool = set(xs.pool(a).tolist()); xl = xs.lists(a)
        ctrl = np.nonzero(U[a] & (DH[a] >= TH) & (WR[a] < 20))[0]; ctrl = np.array([j for j in ctrl if j not in pool], int)
        for g, S in (('x', xl), ('c', ctrl)):
            for j in S: A.append((d[a], g, odd[j], DH[tm, j] >= TH, DH[tb, j] >= TH))
        # B：tm 已知貼高股，依 a 日揭曉的營收分組
        P = np.nonzero(U[tm] & (DH[tm] >= TH) & (WR[tm] < 20))[0]
        w = exc(tm + 1, a + 1, U[tm]); f20 = exc(a + 1, a + 21, U[a]); f60 = exc(a + 1, a + 61, U[a])
        for j in P: Bw.append((d[a], 'G' if j in pool else 'N', odd[j], w[j], f20[j], f60[j]))
        for j in xl: C.append((d[a], odd[j], DH[tm, j] >= TH, f20[j], f60[j], runup(a + 1, j)))
    A = pd.DataFrame(A, columns=['t', 'g', 'odd', 'pre', 'pre21'])
    Bw = pd.DataFrame(Bw, columns=['t', 'g', 'odd', 'w', 'f20', 'f60']).dropna(subset=['w'])
    C = pd.DataFrame(C, columns=['t', 'odd', 'pre', 'f20', 'f60', 'ru']).dropna(subset=['f60'])
    sets = {'探索：奇數 2005–15': lambda D: D[D.odd & (D.t <= '2015-12-31')],
            '確認：偶數 2005–2024-11': lambda D: D[~D.odd],
            '全部 2016–2024-11': lambda D: D[D.t >= '2016-01-01']}
    L = [f'# M-457：價格領先營收（{START:%Y-%m}～{END:%Y-%m-%d}，{len(rd)} 個換股日）\n']
    # A
    L += ['## A 形成時點：換股日名單中，營收月份最後交易日（tm）已貼高（距 52 週高 ≤ 5%）的比例',
          '| 資料集 | x_dh5 筆數 | x_dh5 公布前已貼高 | 對照組（貼高、營收不突出） | 差 | x_dh5 營收月份開頭已貼高 | 對照組同 |', '|---|---|---|---|---|---|---|']
    okA = {}
    for sn, f in sets.items():
        D = f(A); x = D[D.g == 'x']; c = D[D.g == 'c']; diff = x.pre.mean() - c.pre.mean()
        okA[sn] = (x.pre.mean(), diff)
        L.append(f'| {sn} | {len(x)} | {x.pre.mean():.1%} | {c.pre.mean():.1%} | {diff * 100:+.1f}pt | {x.pre21.mean():.1%} | {c.pre21.mean():.1%} |')
    # B
    L += ['\n## B 公布期反應（tm 收盤已知貼高股，依換股日揭曉的營收分組；tm+1 開盤 → a+1 開盤，相對 U 等權）',
          '| 資料集 | G 筆數 | G 公布期平均 | G 中位數 | N 平均 | N 中位數 | G − N | G 之後 20 日 | N 之後 20 日 | G 之後 60 日 | N 之後 60 日 |', '|---|---|---|---|---|---|---|---|---|---|---|']
    okB = {}
    for sn, f in sets.items():
        D = f(Bw); g = D[D.g == 'G']; n = D[D.g == 'N']; gm = g.w.mean() - n.w.mean()
        okB[sn] = (g.w.mean(), g.w.median(), gm)
        L.append(f'| {sn} | {len(g)} | {g.w.mean():+.2%} | {g.w.median():+.2%} | {n.w.mean():+.2%} | {n.w.median():+.2%} | {gm:+.2%} | '
                 f'{g.f20.mean():+.2%} | {n.f20.mean():+.2%} | {g.f60.mean():+.2%} | {n.f60.mean():+.2%} |')
    # C
    L += ['\n## C 後續表現（只報告）：x_dh5 名單，a+1 開盤起，相對 U 等權',
          '| 資料集 | 組 | 筆數 | 20 日 | 60 日 | 60 日中位數 | 60 日最大漲幅（中位數） | 左尾 ≤ −20% | 右尾 ≥ +30% |', '|---|---|---|---|---|---|---|---|---|']
    for sn, f in sets.items():
        D = f(C)
        for lab, s in (('公布前已貼高', D[D.pre]), ('公布期才貼高', D[~D.pre])):
            L.append(f'| {sn} | {lab} | {len(s)} | {s.f20.mean():+.2%} | {s.f60.mean():+.2%} | {s.f60.median():+.2%} | {s.ru.median():+.1%} | '
                     f'{(s.f60 <= -0.2).mean():.1%} | {(s.f60 >= 0.3).mean():.1%} |')
    k = list(sets)[:2]
    many = all(okA[s][0] >= 0.5 for s in k); lead = all(okA[s][1] >= 0.10 for s in k)
    worth = all(okB[s][0] >= 0.02 and okB[s][1] >= 0.01 and okB[s][2] >= 0.015 for s in k)
    L += ['\n## 判定（探索與確認皆需成立）',
          f'- 多數公布前形成：{"成立" if many else "不成立"}',
          f'- 價格領先營收（營收股特有，差 ≥ +10pt）：{"成立" if lead else "不成立 → 持續性即可解釋"}',
          f'- 公布日進場值得研究：{"成立" if worth else "不成立 → 本小方向結案"}']
    head = f'多數公布前形成 {"✓" if many else "✗"}；營收特有 {"✓" if lead else "✗"}；公布日進場值得研究 {"✓" if worth else "✗"}'
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
