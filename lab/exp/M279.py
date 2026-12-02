# M-279：X 候選「週線壓力下整理」vs「已突破」，分趨勢股（T_ld 池）／非趨勢股（訊號分析；探索集奇數、確認集偶數；2005–2015）。
# 執行：python lab/core/run.py M-279
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import M272
from M277 import agg
from M276 import block_p


def features(C, Z, W, wc):
    d, B = C.d, C.B; CA = np.asarray(B.F['CA'], np.float64); rows = []
    with np.errstate(all='ignore'):
        for t_date, g in Z.groupby('t'):
            t = d.get_loc(t_date); j = g.j.to_numpy(); kw = wc[t] - 1
            R = np.nanmax(W['HA'][max(0, kw - 103):kw - 7, j], 0)
            h8 = np.nanmax(W['HA'][kw - 7:kw + 1, j], 0); l8 = np.nanmin(W['LA'][kw - 7:kw + 1, j], 0); c = CA[t, j]
            broke = (h8 >= R) | (c >= R); rng8 = h8 / l8 - 1
            grp = np.where(broke, 'A', np.where((c >= 0.85 * R) & (rng8 <= 0.25), 'B', 'C'))
            grp = np.where(np.isfinite(R), grp, 'N')
            rows.append(pd.DataFrame(dict(grp=grp, D=c / R - 1, rng8=rng8, trend=C.pool[t, j]), index=g.index))
    return Z.join(pd.concat(rows))


def main():
    C = M272.Ctx(); W, wc = agg(C.B, 'W')
    L = ['# M-279：X 候選「週線壓力下整理（B）」vs「已突破（A）」，分趨勢股／非趨勢股（2005–2015）\n']
    L.append('A＝最近 8 週高點或收盤 ≥ 前方阻力 R（前 104～9 週最高週高點）；B＝未突破、收盤 ≥ 0.85R、最近 8 週振幅 ≤ 25%；C＝其他。超額＝相對 U 等權。趨勢股＝T_ld 池（U 內前 10%）。\n')
    res = {}

    def analyze(Z, name, judge):
        L.append(f'## {name}\n')
        L.append(f'- X 持股月 {len(Z):,} 筆；A {int((Z.grp == "A").sum())}、B {int((Z.grp == "B").sum())}、C {int((Z.grp == "C").sum())}、無資料 {int((Z.grp == "N").sum())}；趨勢股占 {Z.trend.mean():.0%}\n')
        L.append('| 組 | 筆數 | 1 個月超額平均 | 中位數 | 強勢比例 | 左尾（≤ −15%） | 右尾（≥ +20%） | 3 個月超額 | 6 個月超額 |'); L.append('|---|---|---|---|---|---|---|---|---|')
        for tn, tm in (('趨勢股', True), ('非趨勢股', False)):
            for gname in ('A', 'B', 'C'):
                g = Z[(Z.trend == tm) & (Z.grp == gname)]
                if len(g) == 0: continue
                L.append(f'| {tn}｜{gname} | {len(g)} | {g.e1.mean() * 100:+.2f}pt | {g.e1.median() * 100:+.2f}pt | {(g.e1 > 0).mean():.0%} | {(g.r1 <= -0.15).mean():.1%} | {(g.r1 >= 0.20).mean():.1%} | '
                         f'{g.e3.mean() * 100:+.2f}pt | {g.e6.mean() * 100:+.2f}pt |')
        out = {}
        L.append('')
        for tn, tm in (('趨勢股', True), ('非趨勢股', False)):
            Y = Z[Z.trend == tm]; a, b = Y[Y.grp == 'A'], Y[Y.grp == 'B']
            if len(a) < 100 or len(b) < 100:
                L.append(f'- {tn}：A {len(a)}、B {len(b)} 筆，未達各 100 筆，不判讀'); out[tn] = None; continue
            dif = b.e1.mean() - a.e1.mean(); fav, unf, lab = (b, a, 'B 壓力下整理 較好（H1）') if dif >= 0 else (a, b, 'A 已突破 較好（H2）')
            ser = Y[Y.grp.isin(['A', 'B'])].groupby('t').apply(lambda g: (g[g.grp == 'B'].e1.mean() - g[g.grp == 'A'].e1.mean()) if ((g.grp == 'A').any() and (g.grp == 'B').any()) else np.nan).dropna()
            ser = ser if dif >= 0 else -ser
            p = block_p(ser.values) if len(ser) > 24 else np.nan
            lt1, lt0 = (fav.r1 <= -0.15).mean(), (unf.r1 <= -0.15).mean(); d3 = fav.e3.mean() - unf.e3.mean()
            ok = abs(dif) >= 0.02 and p >= 0.8 and lt1 <= lt0 and d3 > 0
            out[tn] = dict(dir=('H1' if dif >= 0 else 'H2'), dif=abs(dif), ok=ok)
            L.append(f'- {tn}：{lab}，1 個月差 {abs(dif) * 100:+.2f}pt、月序列 P {p:.2f}（{len(ser)} 個月）、左尾 有利 {lt1:.1%}／不利 {lt0:.1%}、3 個月差 {d3 * 100:+.2f}pt'
                     + (f' → {"✓ 提名" if ok else "未提名"}' if judge else ''))
        q = Z[Z.grp != 'N'].copy(); q['Dq'] = pd.qcut(q.D, 5, labels=False, duplicates='drop')
        L.append('\n連續指標 D＝收盤 ÷ R − 1 五分位（1＝離阻力最遠下方 … 5＝突破最多）的 1 個月超額平均：\n')
        L.append('| 組 | ' + ' | '.join(f'D{i + 1}' for i in range(5)) + ' |'); L.append('|' + '---|' * 6)
        for tn, tm in (('趨勢股', True), ('非趨勢股', False)):
            g = q[q.trend == tm].groupby('Dq').e1.mean()
            L.append(f'| {tn} | ' + ' | '.join(f'{g.get(i, np.nan) * 100:+.2f}pt' for i in range(5)) + ' |')
        L.append('| D 區間 | ' + ' | '.join(f'{q[q.Dq == i].D.min():+.0%}～{q[q.Dq == i].D.max():+.0%}' for i in range(5)) + ' |')
        return out

    Zo, _ = M272.collect(C, C.odd, 2005, 2015); Zo = features(C, Zo[Zo.g == 'X'].dropna(subset=['e1']).copy(), W, wc)
    ex = analyze(Zo, '探索集（奇數代碼，2005–2015）', True)
    nom = {k: v for k, v in ex.items() if v and v['ok']}
    head = []
    if nom:
        Ze, _ = M272.collect(C, ~C.odd, 2005, 2015); Ze = features(C, Ze[Ze.g == 'X'].dropna(subset=['e1']).copy(), W, wc)
        L.append(''); analyze(Ze, '確認集（偶數代碼，2005–2015）', False)
        for tn, v in nom.items():
            Y = Ze[Ze.trend == (tn == '趨勢股')]; a, b = Y[Y.grp == 'A'], Y[Y.grp == 'B']
            fav, unf = (b, a) if v['dir'] == 'H1' else (a, b)
            dd = fav.e1.mean() - unf.e1.mean(); lt1, lt0 = (fav.r1 <= -0.15).mean(), (unf.r1 <= -0.15).mean()
            ok = dd >= 0.01 and lt1 <= lt0 + 0.01
            L.append(f'- 確認 {tn} {v["dir"]}：差 {dd * 100:+.2f}pt、左尾 {lt1:.1%}／{lt0:.1%}（A {len(a)}、B {len(b)} 筆）→ **{"確認集通過" if ok else "確認集失敗（結案）"}**')
            head.append(f'{tn} {v["dir"]} {"確認通過" if ok else "確認失敗"}')
    else:
        head.append('探索集未提名（結案）')
    L.insert(1, '**結論：' + '；'.join(head) + '**\n')
    return dict(summary='\n'.join(L) + '\n', headline='；'.join(head), series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
