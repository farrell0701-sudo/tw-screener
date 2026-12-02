# M-273：進場之後超額能持續多久——X 選入、預備名單、T_ld 進池，1～12 個月（描述性；奇數代碼 2005–2024）。
# 執行：python lab/core/run.py M-273
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import M272
from M272 import HS

HD = (21, 63, 126, 252)


def main():
    C = M272.Ctx(); S, d = C.S, C.d
    L = ['# M-273：進場之後超額能持續多久（奇數代碼 2005–2024；超額＝個股 − 同日 U 全體等權；窗口超過 2024-12-31 不計）\n']
    J = {}

    def report(nm, Z, cols, labels):
        Z = Z.copy(); Z['yr'] = Z.t.dt.year
        L.append(f'## {nm}\n')
        L.append('| 期間 | 筆數 | 平均超額 | 中位數 | 超額 > 0 比例 | 逐年平均 > 0 的年份 | S2 多頭進場 | S2 空頭進場 |'); L.append('|---|---|---|---|---|---|---|---|')
        for c, lb in zip(cols, labels):
            g = Z.dropna(subset=[c]); yr = g.groupby('yr')[c].mean()
            L.append(f'| {lb} | {len(g):,} | {g[c].mean() * 100:+.2f}pt | {g[c].median() * 100:+.2f}pt | {(g[c] > 0).mean():.0%} | {(yr > 0).sum()}／{len(yr)} | '
                     f'{g[~g.bear][c].mean() * 100:+.2f}pt | {g[g.bear][c].mean() * 100:+.2f}pt |')
        g1 = Z[cols[0]].mean(); g6 = Z[cols[2]].mean(); yr6 = Z.dropna(subset=[cols[2]]).groupby('yr')[cols[2]].mean()
        ok = g6 >= 2 * g1 and (yr6 > 0).mean() >= 0.6
        j = '長期超額持續' if ok else '超額集中在短期'
        L.append(f'\n- 判讀：1 期 {g1 * 100:+.2f}pt、6 個月 {g6 * 100:+.2f}pt、6 個月逐年 > 0 {(yr6 > 0).mean():.0%} → **{j}**\n')
        return j

    Z, _ = M272.collect(C, C.odd, 2005, 2024)
    labs = [f'{h} 個月' for h in HS]; cols = [f'e{h}' for h in HS]
    J['X'] = report('一、X 選入（換股日候選，t+1 開盤買）', Z[Z.g == 'X'], cols, labs)
    J['prep'] = report('二、預備名單（M-272 定義）', Z[Z.g == 'prep'], cols, labs)
    # T_ld 進池
    odd = C.odd; pool, U = C.pool, C.U; Cf = S.Cf; s2 = C.s2
    t0 = d.searchsorted(pd.Timestamp('2005-01-01')); rows = []
    with np.errstate(all='ignore'):
        for e in range(t0, S.TEND - 1):
            j = np.nonzero(pool[e] & ~pool[e - 1] & odd & (Cf[e] > 0))[0]
            if len(j) == 0: continue
            u = np.nonzero(U[e] & (Cf[e] > 0))[0]; ex = {}
            for h in HD:
                if e + h >= S.TEND: ex[h] = np.full(len(j), np.nan); continue
                b = np.nanmean(Cf[e + h, u] / Cf[e, u] - 1); ex[h] = Cf[e + h, j] / Cf[e, j] - 1 - b
            for n_ in range(len(j)):
                rows.append(dict(t=d[e], bear=bool(s2[e - 1]), **{f'h{h}': ex[h][n_] for h in HD}))
    T = pd.DataFrame(rows)
    J['tld'] = report('三、T_ld 進池（進池日收盤買）', T, [f'h{h}' for h in HD], [f'{h} 個交易日' for h in HD])
    head = f"X {J['X']}；預備名單 {J['prep']}；T_ld 進池 {J['tld']}"
    L.insert(1, f'**結論：{head}**\n')
    L.append('註：長期窗口每月或每日重疊，筆數遠多於獨立樣本；逐年比例較能反映穩定性。')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
