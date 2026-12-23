# O-132 附圖資料（奇數）：營收池 離 52 週高 × ATR% 二維格，固定切點。沿用 rev_pool_quintile.py。
from pathlib import Path
import json
f_ = Path(__file__).resolve().parent / 'rev_pool_quintile.py'; s_ = f_.read_text(encoding='utf-8'); exec(s_[:s_.index("A = D.groupby('G')")].replace('__file__', repr(str(f_))))
D['dh'] = -D['距 52 週高'] * 100; D['at'] = D['波動 ATR%'] * 100; D['e'] = D.r - D.groupby('t').r.transform('mean')
XB, YB = [-.01, 2, 5, 10, 20, 30, 100], [0, 1.5, 2.5, 3.5, 4.5, 100]; D = D.dropna(subset=['dh', 'at']); D['xi'] = pd.cut(D.dh, XB, labels=False); D['yi'] = pd.cut(D['at'], YB, labels=False)
ys = D.yr.to_numpy() - 2005; W = np.array([np.bincount(np.random.default_rng(i).integers(0, 20, 20), minlength=20) for i in range(2000)]); o = {}
for nm, k in (('all', np.ones(len(D), bool)), ('a', D.ex.to_numpy()), ('b', ~D.ex.to_numpy())):
    o[nm] = []
    for y in range(5):
        row = []
        for x in range(6):
            m = k & (D.xi == x).to_numpy() & (D.yi == y).to_numpy(); g = D[m]
            if len(g) < 30: row.append([len(g)]); continue
            s, c = np.bincount(ys[m], g.e, 20), np.bincount(ys[m], minlength=20); z = W @ s / np.maximum(W @ c, 1); row.append([len(g), round(g.r.mean() * 100, 1), round(g.e.mean() * 100, 1), round((g.r <= -.2).mean() * 100, 1), round((g.r >= .3).mean() * 100, 1), round(np.percentile(z, 2.5) * 100, 1), round(np.percentile(z, 97.5) * 100, 1), g.t.nunique()])
        o[nm].append(row)
print(len(D), D.t.nunique(), '全池', round(D.r.mean() * 100, 2), round((D.r <= -.2).mean() * 100, 1), round((D.r >= .3).mean() * 100, 1)); print(json.dumps(o, default=lambda v: round(float(v), 1), separators=(",", ":")))
for nm in o:
    print(nm)
    for q, l in ((0, '筆數'), (1, '淨'), (2, '超額'), (3, '左尾'), (4, '右尾')): print(l); [print('  ', [c[q] if len(c) > q else None for c in r]) for r in o[nm]]
