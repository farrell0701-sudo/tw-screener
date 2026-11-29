# 第三階段驗收（L-113 補充，2026-11-29 15:50）：選股條件寫在設定檔 signals.rules。
#   1. x1.json、v41.json（完整預設規則）強制由設定重建訊號 → 與 lab/core/sim.py 逐筆相同（100 路徑）。
#   2. L-113 B 的五個規則變體（修正模式）：設定檔版 vs signals.build＋sim 同開關，各 20 路徑逐筆相同。
#      只比差異，不計算、不報告任何變體績效（L-113 補充盲度要求）。
#   3. 設定檔寫了不存在的開關 → 報錯。
# 用法：python lab/kit/test_kit_rules.py
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import Base, LAB
import engine, rank
sys.path.insert(0, str(LAB / 'core'))
import sim, signals

ok = True
def chk(name, cond, msg):
    global ok; ok &= bool(cond); print(f"{'通過' if cond else '**不通過**'}：{name}｜{msg}", flush=True)


def compare(kit, ctx, kind, npath):
    f = sim.runX if kind == 'X' else sim.runV; bad = []; ntr = 0; dmax = 0.0
    for i in range(npath):
        r, tr, _ = f(ctx, off=i % 20, seed=1000 + i); ntr += len(tr)
        if [tuple(x) for x in kit['trades'][i]] != [tuple(x) for x in tr]: bad.append(i)
        kp = kit['paths'][i]; dmax = max(dmax, float((kp - r.reindex(kp.index)).abs().max()) if len(kp) == len(r) else np.inf)
    return bad, ntr, dmax


t0 = time.time(); B = Base()
SX, SV = engine.load_spec('x1'), engine.load_spec('v41')
for S in (SX, SV):
    full = {**signals.RULES, **S['signals']['rules']}
    chk(f"0. {S['name']} 的 rules 等於定版預設", full == signals.RULES, f"{len(S['signals']['rules'])} 個開關寫在設定檔")

# ---- 1. 強制由設定重建
kx = rank.RankSim(SX, B, force_signals=True).run(100); kv = rank.RankSim(SV, B, force_signals=True).run(100)
ctx = sim.make_ctx('fix', P=B.P, F=B.F, sig='fix')
for nm, kit, k in (('X1', kx, 'X'), ('V4.1', kv, 'V')):
    bad, ntr, d = compare(kit, ctx, k, 100)
    chk(f'1. {nm} 由設定重建訊號', not bad and d == 0, f'100 路徑、{ntr} 筆、最大差 {d:.1e}' + (f'；不同路徑 {bad[:5]}' if bad else ''))
del ctx
print(f'   （{time.time() - t0:.0f} 秒）', flush=True)

# ---- 2. 規則開關路徑（五個變體，修正模式，20 路徑；不看績效）
VAR = {'NONE': dict(x_hot=False, x_steep=False), 'HOT': dict(x_steep=False), 'SLOPE': dict(x_hot=False),
       'NODEEP': dict(v_deep=False), 'NOIND': dict(v_ind=False)}
for nm, sw in VAR.items():
    signals.build(f'kit3_{nm}', mode='fix', P=B.P, F=B.F, **sw); c = sim.make_ctx('fix', P=B.P, F=B.F, sig=f'kit3_{nm}')
    for S, k in ((SX, 'X'), (SV, 'V')):
        S2 = dict(S, signals=dict(S['signals'], rules={**S['signals']['rules'], **sw}))
        bad, ntr, d = compare(rank.RankSim(S2, B).run(20), c, k, 20)
        chk(f"2. {nm}（{'X1' if k == 'X' else 'V4.1'}）", not bad and d == 0, f'20 路徑、{ntr} 筆、最大差 {d:.1e}' + (f'；不同路徑 {bad[:5]}' if bad else ''))
    del c

# ---- 3. 不存在的開關要報錯
try:
    rank.RankSim(dict(SX, signals=dict(SX['signals'], rules={'x_hott': False})), B); err = False
except ValueError as e: err = '不認得' in str(e)
chk('3. 錯字開關報錯', err, 'x_hott')

print(f'總耗時 {time.time() - t0:.0f} 秒')
print('驗收：' + ('通過（選股條件已由設定檔控制，與原程式逐筆一致）' if ok else '未通過'))
sys.exit(0 if ok else 1)
