# 第一階段驗收：新引擎 + slow_info.json 必須逐筆重現 L-158 N10（原程式經 M254.series 取得）。
# 用法：python lab/kit/test_kit.py
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import Base, LAB
import engine
sys.path.insert(0, str(LAB / 'exp'))

t = time.time(); B = Base()
S = engine.load_spec('slow_info'); S['exit'] = dict(S['exit'], maxhold_rule='legacy'); sim = engine.Sim(S, B); new = sim.run()
S1 = dict(S, gate=dict(S['gate'], bear_scale=1.0)); new1 = engine.Sim(S1, B).run()
print(f'新引擎完成 {time.time() - t:.0f} 秒')
import M254
old = M254.series()
ok = True
for nm, a in (('N10 主 A（縮至 20%）', new['mean']), ('N10 不縮（m1.0）', new1['mean'])):
    b = old[nm].reindex(a.index); d = (a - b).abs().max()
    print(f'{nm}：100 路徑平均日報酬最大差 {d:.2e}，交易筆數 新 {len(new["trades"]) if nm.startswith("N10 主") else len(new1["trades"])}')
    ok &= bool(d < 1e-12)
st = engine.report(sim, new)
print('主 A 路徑中位數（年化／回撤／Calmar／相對 TR）：' + '；'.join('{} {:+.1%}／{:.1%}／{:.2f}／{:+.1%}'.format(k, *v) for k, v in st.items()))
print('驗收：' + ('通過（與 L-158 逐筆一致）' if ok else '未通過'))
fx = engine.Sim(engine.load_spec('slow_info'), B); fo = fx.run(); sf = engine.report(fx, fo)
print('修正第 120 日停牌錯誤後（目前預設）：' + '；'.join('{} {:+.1%}／{:.1%}／{:.2f}／{:+.1%}'.format(k, *v) for k, v in sf.items()))
sys.exit(0 if ok else 1)
