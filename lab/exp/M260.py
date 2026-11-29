# M-260：100 路徑中位數的種子雜訊（定版合併版，v1.1.1，修正模式，下市 A）。描述性，不計 L 試驗。
# 執行：PYTHONPATH=lab/tools/pqshim python lab/core/run.py M-260
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'kit')); sys.path.insert(0, str(LAB / 'core'))
from data import Base
import engine, rank, evalu as E

SEEDS = (1000, 2000, 3000, 4000, 5000); NP = 100; SEG = ('2005–15', '2016–20', '2021–26')


def main():
    B = Base(); mx = engine.make_sim('small_combo', B); segs = {k: E.SEGS[k] for k in SEG}
    rows = {}; single = {}
    for sb in SEEDS:
        o = mx.run(NP, seed_base=sb)
        rows[sb] = {('合併', s): v for s, v in E.seg_table(o['paths'], segs)['Calmar'].items()}
        for nm, part in (('X1', 0), ('V4.1', 1)):
            rows[sb] |= {(nm, s): v for s, v in E.seg_table(o['parts'][part]['paths'], segs)['Calmar'].items()}
        if sb == 1000:   # 單一路徑 Calmar 分布（參考）
            for s, (a, b) in segs.items():
                c = [E.met(p.loc[a:b])['Calmar'] for p in o['paths']]; single[s] = np.percentile(c, [25, 50, 75])
    df = pd.DataFrame(rows).T; df.columns = pd.MultiIndex.from_tuples(df.columns)
    L = ['# M-260 種子雜訊（路徑中位數 Calmar）\n', '| 種子起點 | ' + ' | '.join(f'{a} {s}' for a, s in df.columns) + ' |', '|' + '---|' * (len(df.columns) + 1)]
    for sb, r in df.iterrows(): L.append(f'| {sb} | ' + ' | '.join(f'{v:.2f}' for v in r) + ' |')
    sd = df.std(ddof=1); rg = df.max() - df.min()
    L.append('| 標準差 | ' + ' | '.join(f'{v:.3f}' for v in sd) + ' |'); L.append('| 全距 | ' + ' | '.join(f'{v:.2f}' for v in rg) + ' |')
    m = max(sd['合併']); r_ = max(rg['合併']); trig = m > 0.05 or r_ > 0.15
    prop = round(2 * m / 0.05) * 0.05
    L.append(f"\n**判準（合併版任一段 SD > 0.05 或全距 > 0.15）**：最大 SD {m:.3f}、最大全距 {r_:.2f} → "
             + (f'建議把最小有意義差距改為 ±{prop:.2f}，並改用多組種子評估（由使用者決定）' if trig else '維持 ±0.10'))
    L.append('\n單一路徑 Calmar（種子 1000，合併版）四分位：' + '；'.join(f'{s} {q[0]:.2f}／{q[1]:.2f}／{q[2]:.2f}' for s, q in single.items()))
    sdm = {s: float(sd[('合併', s)]) for s in SEG} | {f'V4.1 {s}': float(sd[('V4.1', s)]) for s in SEG}
    (LAB / 'cache' / 'M260_sd.json').write_text(__import__('json').dumps(sdm, ensure_ascii=False))
    return dict(summary='\n'.join(L), headline=f"最大 SD {m:.3f}、全距 {r_:.2f} → " + (f'建議 ±{prop:.2f}' if trig else '維持 ±0.10'), n_variants=0)
