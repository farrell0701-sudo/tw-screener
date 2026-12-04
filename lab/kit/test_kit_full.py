# 驗收：monthly_full（lab/kit/full.py）逐筆等於研究程式 L171.XFix（X 原版）與 L184.XD（X ∩ 距高 ≤ 5%），E1、滑價 0.15%、到 2024-12-31。
# 另驗：保留集設定（滑價 0.30%、2025-01-02 起空手）等於 L-182 的做法。用法：python lab/kit/test_kit_full.py [路徑數，預設 5]
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
K = Path(__file__).resolve().parent; LAB = K.parent
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import L165
L165.END = pd.Timestamp('2026-11-13')            # 讓研究程式的換股日涵蓋保留集
import engine, full, L171
from L184 import XD
NP_ = int(sys.argv[1]) if len(sys.argv) > 1 else 5
t0 = time.time(); B = Base(); ok = True
for name, mode in (('x', None), ('x_dh5', ('add', 0.05))):
    S = engine.load_spec(name); S = dict(S, costs=dict(S['costs'], slip=0.0015), execution='E1')
    sim = full.FullSim(S, B); ref = XD(B); ref.mode_ = mode
    TE = ref.TEND; ref.TEND = int(B.dates.searchsorted(pd.Timestamp('2024-12-31'), side='right'))
    L171.SLIP = 0.0015
    d = max(float((sim.path(p, 1000, end='2024-12-31')[0] - ref.path(p, ('all', 10, 1.0), 'E1', 1000)[0]).abs().max()) for p in range(NP_))
    print(f'{name}：樣本內前 {NP_} 條路徑日報酬最大差 {d:.2e}'); ok &= d < 1e-12
    # 保留集設定
    S2 = dict(engine.load_spec(name), execution='E1'); sim2 = full.FullSim(S2, B); L171.SLIP = 0.003
    ref.t0 = int(B.dates.searchsorted(pd.Timestamp('2025-01-02'))); ref.TEND = TE
    d2 = max(float((sim2.path(p, 1000, start='2025-01-02', end='2026-11-13')[0] - ref.path(p, ('all', 10, 1.0), 'E1', 1000)[0]).abs().max()) for p in range(NP_))
    print(f'{name}：保留集設定前 {NP_} 條路徑日報酬最大差 {d2:.2e}'); ok &= d2 < 1e-12
    L171.SLIP = 0.0015
print(f"驗收：{'通過' if ok else '未通過'}（{time.time() - t0:.0f} 秒）"); sys.exit(0 if ok else 1)
