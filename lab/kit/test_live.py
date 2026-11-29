# 執行程式驗收：live.Book 逐日重播（無隨機略過、起始日不錯開）必須等於 engine.Sim.path(0)（skip_prob=0）。
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import Base
import engine, live
t = time.time(); B = Base()
S = engine.load_spec('slow_info'); S['portfolio'] = dict(S['portfolio'], skip_prob=0.0)
sim = engine.Sim(S, B); ref, _ = sim.path(0)
bk = live.Book(sim, S['start']); bk.run_to(B.T - 2)
got = pd.Series(bk.equity); a = ref.reindex(got.index)
d = (got - a).abs().max(); ok = bool(d < 1e-12)
print(f'逐日重播 {len(got)} 日、{len(bk.log)} 筆成交；與引擎日報酬最大差 {d:.2e}（{time.time() - t:.0f} 秒）')
mon = [x for x in (live.monitor_row(sim, rp, r) for rp, r in zip(sim.rdays[:-1], sim.rdays[1:])) if x]
M = pd.DataFrame(mon); M['年'] = pd.to_datetime(M['期末']).dt.year
print(f"選股監控（歷史，{len(M)} 期）：名單組 − 對照組 每期平均 {M['差距'].mean():+.2%}、中位 {M['差距'].median():+.2%}、為正比例 {(M['差距'] > 0).mean():.0%}")
for (lo, hi) in ((2010, 2015), (2016, 2020), (2021, 2026)):
    x = M[(M['年'] >= lo) & (M['年'] <= hi)]
    print(f"  {lo}–{hi}：每期平均 {x['差距'].mean():+.2%}，為正 {(x['差距'] > 0).mean():.0%}；只用營收 {(x['只用營收'] - x['對照組']).mean():+.2%}，只用散戶 {(x['只用散戶減少'] - x['對照組']).mean():+.2%}")
g = M['差距'].to_numpy(); rng = np.random.default_rng(0)
six = np.array([g[rng.integers(0, len(g), 6)].sum() for _ in range(20000)])
print(f'參考：隨機抽 6 期的累計差距 ≤ 0 的機率約 {(six <= 0).mean():.0%}（選股有效時，6 個月仍可能看起來無效）')
print('驗收：' + ('通過' if ok else '未通過')); sys.exit(0 if ok else 1)
