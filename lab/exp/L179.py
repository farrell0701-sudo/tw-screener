# L-179：X ∩ T_ld 池、超過 10 檔取 T_ld 分數前 10、每檔 10%。1 個變體；參考 L-170 上限 14%。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import evalu as E
from L177 import XVar, run, compare, episodes_years
from L165 import END, seg


def main():
    B = Base(); S = XVar(B); d = pd.DatetimeIndex(B.dates); trp = pd.Series(B.get('TAIEX_TR_RET'), index=d).loc[:END]
    XP = run(S, ('all', 10, 1.0)); S.log = []
    V = {'趨勢股前 10 檔': run(S, ('pool', 10, 1.0, 'top10'))}; lg = pd.DataFrame(S.log)
    R170 = run(S, ('pool', 7, 1.0))
    L = ['# L-179：X 只做趨勢股（∩ T_ld 池）、最多 10 檔（3 組種子 × 100 路徑中位數；到 2024-12-31）\n']
    tl, J, T = compare(V, XP, trp); L += tl
    j = J['趨勢股前 10 檔']; res_ = '通過（待保留集驗收與獨立複核）' if j['ok'] else '不通過'
    t7 = seg(R170, trp)
    L.append(f"\n- 參考 L-170 上限 14%（E1）：Calmar {t7.loc['2005–15','Calmar']:.2f}／{t7.loc['2016–20','Calmar']:.2f}／{t7.loc['2021–24','Calmar']:.2f}。")
    L.append(f"- 名單（略過後）平均 {lg.n.mean():.1f} 檔；超過 10 檔而取前 10 的換股比例 {lg.bind.mean():.1%}；目標曝險平均 {lg.exp.mean():.0%}；0 檔月份比例 {(lg.n == 0).mean() if 'n' in lg else float('nan'):.1%}。")
    yrs = lg.assign(y=d[lg.t].year).groupby('y').agg(n=('n', 'mean'), exp=('exp', 'mean'))
    L.append('- 各年平均檔數／曝險：' + '、'.join(f'{y} {r.n:.1f}／{r.exp:.0%}' for y, r in yrs.iterrows()))
    el, _ = episodes_years(V, XP); L += el
    t = T['趨勢股前 10 檔']; tx = T['X 原版（N=10）']
    head = f"{res_}（Calmar {t.loc['2005–15','Calmar']:.2f}／{t.loc['2016–20','Calmar']:.2f}／{t.loc['2021–24','Calmar']:.2f} vs X {tx.loc['2005–15','Calmar']:.2f}／{tx.loc['2016–20','Calmar']:.2f}／{tx.loc['2021–24','Calmar']:.2f}，P {j['p']:.2f}）"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=1)


if __name__ == '__main__':
    print(main()['summary'])
