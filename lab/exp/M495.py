# M-495：X1 改良版容量重估。判準見 registry_M.md M-495。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))


def main():
    from M494 import setup, score, weak
    import io, contextlib
    d, B, X, dt, SUR, wb = setup()
    with contextlib.redirect_stdout(io.StringIO()): AT, AM = np.asarray(wb.f('atrp', n=20).a), np.asarray(wb.f('amt', n=20).a)
    rows = []; pv = {0: {}, 1: {}}
    for t in [t for t in X.rd if pd.Timestamp('2005-01-01') <= dt[t] <= pd.Timestamp('2024-12-31')]:
        c = X.lists(t); a, b = score(X, dt, SUR, t, c); c1 = c[~weak(a, b)]; n = len(c1); k = np.minimum(1, .025 / np.clip(np.nan_to_num(AT[t, c1], nan=.03), .008, None))
        for v, (j, w) in enumerate(((c, np.full(len(c), 1 / max(len(c), 10))), (c1, np.minimum(k / k.sum() * min(1, n / 10), .125) if n else np.zeros(0)))):
            cur = dict(zip(j.tolist(), w))
            for q in set(cur) | set(pv[v]): rows.append((dt[t].year, v, cur.get(q, 0), abs(cur.get(q, 0) - pv[v].get(q, 0)), AM[t, q], AT[t, q]))
            pv[v] = cur
    D = pd.DataFrame(rows, columns=['y', 'v', 'w', 'dw', 'amt', 'atr']); NM = ('現行', '改良版'); out = ['# M-495：X1 改良版容量重估（目標金額 ÷ 20 日均成交金額）\n', '']; R = {}
    for s, m in (('2005–24', D.y > 0), ('2016–20', D.y.between(2016, 2020)), ('2021–24', D.y >= 2021)):
        out += [f'\n## {s}', '| 帳戶 | ' + ' | '.join(f'{n} 中位／95%／99%／最大' for n in NM) + ' | 99% 倍數 | 換股金額 99% 現行／改良 |', '|---|---|---|---|---|']
        for cap, nm in ((3e5, '30 萬'), (1e6, '100 萬'), (3e6, '300 萬'), (1e7, '1,000 萬')):
            f = []; g = []
            for v in (0, 1): q = D[m & (D.v == v) & (D.w > 0) & (D.amt > 0)]; z = q.w * cap / q.amt * 100; f.append([z.median(), *np.percentile(z, [95, 99]), z.max()]); q = D[m & (D.v == v) & (D.dw > 0) & (D.amt > 0)]; g.append(np.percentile(q.dw * cap / q.amt * 100, 99))
            R[s, nm] = f; out.append(f'| {nm} | ' + ' | '.join('／'.join(f'{x:.1f}%' for x in y) for y in f) + f' | {f[1][2] / f[0][2]:.2f} | {g[0]:.1f}%／{g[1]:.1f}% |')
    a, b = R['2021–24', '300 萬'][0][2], R['2021–24', '300 萬'][1][2]; c1, c2 = b <= 10, b / a <= 1.5; ck = lambda z: '✓' if z else '✗'; cap = 3e6 * 10 / b / 1e4
    q0, q1 = (D[(D.v == v) & (D.w > 0) & (D.y >= 2021)] for v in (0, 1)); top = [np.average((q.amt < 2e7), weights=q.w) for q in (q0, q1)]
    out[1] = f'**{"容量可接受" if c1 and c2 else "未全過"}**：2021–24、300 萬 第 99 百分位 現行 {a:.1f}% → 改良 {b:.1f}%（≤10% {ck(c1)}）；{b / a:.2f} 倍（≤1.5 {ck(c2)}）。第 99 百分位剛好 10% 的帳戶約 {cap:,.0f} 萬（現行約 {3e6 * 10 / a / 1e4:,.0f} 萬）。\n\n資金放在日均成交 < 2,000 萬股票的比例（2021–24）：現行 {top[0]:.0%}、改良 {top[1]:.0%}'
    return dict(summary='\n'.join(out) + '\n', n_variants=0, headline=f'{"可接受" if c1 and c2 else "未全過"}：300 萬 99% 現行 {a:.1f}% → 改良 {b:.1f}%；上限約 {cap:,.0f} 萬')


if __name__ == '__main__': print(main()['summary'])
