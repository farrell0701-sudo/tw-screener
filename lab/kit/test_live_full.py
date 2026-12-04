# 驗收：live 的 FullBook（無隨機略過、起始日不錯開）逐日重播＝full.FullSim.path(skip=0, offset=False)，並與研究程式 L171.XFix 同設定比對。
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
K = Path(__file__).resolve().parent; LAB = K.parent
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, L171, L165
t = time.time(); B = Base(); ok = True
for name in ('x', 'x_dh5'):
    S = engine.load_spec(name); sim = full.FullSim(S, B)
    ref, _ = sim.path(0, skip=0.0, offset=False)
    bk = full.FullBook(sim, S['start']); bk.run_to(B.T - 1); got = pd.Series(bk.equity)
    d = float((got - ref.reindex(got.index)).abs().max()); ok &= d < 1e-12
    print(f'{name}：逐日重播 {len(got)} 日、{len(bk.A.log)} 筆成交；與回測日報酬最大差 {d:.2e}')
# 研究程式對照（X、skip 0、到 2024-12-31、滑價 0.15%）
S = engine.load_spec('x'); S = dict(S, costs=dict(S['costs'], slip=0.0015), execution='E1'); sim = full.FullSim(S, B)
L171.SKIP = 0.0; L171.SLIP = 0.0015; ref = L171.XFix(B)
a = sim.path(0, end='2024-12-31', skip=0.0)[0]; b = ref.path(0, ('all', 10, 1.0), 'E1', 1000)[0]
d = float((a - b).abs().max()); ok &= d < 1e-12; print(f'研究程式 L171.XFix（不略過）對照：最大差 {d:.2e}')
print(f"驗收：{'通過' if ok else '未通過'}（{time.time() - t:.0f} 秒）"); sys.exit(0 if ok else 1)
