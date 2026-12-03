# L-178：X 同產業權重上限 40%（多出留現金）。1 個變體。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
from L177 import XVar, run, compare, episodes_years
from L165 import END
from collections import Counter


def main():
    B = Base(); S = XVar(B); d = pd.DatetimeIndex(B.dates); trp = pd.Series(B.get('TAIEX_TR_RET'), index=d).loc[:END]
    XP = run(S, ('all', 10, 1.0)); S.log = []
    V = {'產業上限 40%': run(S, ('all', 10, 1.0, 'ind40'))}; lg = pd.DataFrame(S.log)
    L = ['# L-178：X 同產業權重上限 40%（3 組種子 × 100 路徑中位數；到 2024-12-31）\n']
    tl, J, T = compare(V, XP, trp); L += tl
    j = J['產業上限 40%']; res_ = '通過（待保留集驗收與獨立複核）' if j['ok'] else '不通過'
    cnt = Counter(x for l in lg.inds for x in l)
    yrs = lg.assign(y=d[lg.t].year).groupby('y')['bind'].mean()
    L.append(f"\n- 觸發：換股次數中 {lg.bind.mean():.1%} 有產業被縮減；觸發時平均縮掉 {lg.loc[lg.bind,'cut'].mean():.1%} 權重；目標曝險平均 {lg.exp.mean():.0%}。")
    L.append('- 最常被限制的產業（次數，含 300 路徑）：' + '、'.join(f'{k} {v}' for k, v in cnt.most_common(6)))
    L.append('- 各年觸發比例：' + '、'.join(f'{y} {v:.0%}' for y, v in yrs.items() if v > 0))
    el, _ = episodes_years(V, XP); L += el
    t = T['產業上限 40%']; tx = T['X 原版（N=10）']
    head = f"{res_}（Calmar {t.loc['2005–15','Calmar']:.2f}／{t.loc['2016–20','Calmar']:.2f}／{t.loc['2021–24','Calmar']:.2f} vs X {tx.loc['2005–15','Calmar']:.2f}／{tx.loc['2016–20','Calmar']:.2f}／{tx.loc['2021–24','Calmar']:.2f}，P {j['p']:.2f}；觸發 {lg.bind.mean():.0%}）"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=1)


if __name__ == '__main__':
    print(main()['summary'])
