# M-486 補充檢查（結果後做，屬觀察）：X1 月報酬減「大盤」與減「股池等權」，歷史 vs 近期。
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import M486
M486.main(); M = M486.main.frame; rng = np.random.default_rng(11); H = M.index < M486.REC
M['減大盤'] = M.X1 - M.大盤; M['減股池'] = M.X1 - M.股池等權; M['大盤減股池'] = M.大盤 - M.股池等權
out = []
for n, k in (('全部月', M.z.notna()), ('上漲月 ≥ +3%', M.大盤月報酬 >= .03), ('下跌月 ≤ −3%', M.大盤月報酬 <= -.03)):
    for c in ('z', '減大盤', '減股池', '大盤減股池'):
        a, b = M[k & H][c].dropna(), M[k & ~H][c].dropna(); s = np.array([rng.choice(a.to_numpy(), len(b), replace=False).mean() for _ in range(10000)])
        f = (lambda x: f'{x:+.2f}') if c == 'z' else (lambda x: f'{x * 100:+.2f}%')
        out.append((n, c, len(a), len(b), f(a.mean()), f(b.mean()), f'{(s <= b.mean()).mean():.1%}'))
print(pd.DataFrame(out, columns=['月份', '項目', '歷史月數', '近期月數', '歷史平均', '近期平均', '近期百分位']).to_string(index=False))
