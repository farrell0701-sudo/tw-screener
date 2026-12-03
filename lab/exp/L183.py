# L-183：X 加入 IAKF 急跌出場（m=0 主、m=0.5）。曝險近似套在 X 原版 E1 日報酬上。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
from L177 import XVar, run, compare, episodes_years
from L165 import END

C_OUT, C_IN = 0.00535, 0.00235


def overlay(r, off, m):
    x = r.values; n = len(x); out = np.zeros(n); e = np.ones(n); state = 1.0; pend = {}; ev = 0
    for i in range(n):
        c = 0.0
        if i in pend:
            new = pend.pop(i)
            if new != state: c = (C_OUT if new < state else C_IN) * abs(state - new)
            state = new
        e[i] = state; out[i] = state * x[i] - c
        if pend: continue
        if state == 1.0 and off[i]: pend[i + 2] = m; ev += 1
        elif state < 1.0 and not off[i]: pend[i + 2] = 1.0
    return pd.Series(out, index=r.index), e, ev


def main():
    B = Base(); S = XVar(B); d = pd.DatetimeIndex(B.dates); trp = pd.Series(B.get('TAIEX_TR_RET'), index=d).loc[:END]
    XP = run(S, ('all', 10, 1.0)); idx = XP[0].index
    off = pd.Series(np.asarray(B.get('IAKF_OFF'), bool), index=d).reindex(idx).fillna(False).values
    V = {}; ST = {}; yrs = len(idx) / 252
    for m, nm in ((0.0, 'IAKF 全出清（主）'), (0.5, 'IAKF 減半')):
        res = [overlay(p, off, m) for p in XP]; V[nm] = [a for a, _, _ in res]
        ST[nm] = dict(ev=np.mean([c for _, _, c in res]) / yrs, exp=np.mean([e.mean() for _, e, _ in res]))
    L = ['# L-183：X 加入 IAKF 急跌出場（3 組種子 × 100 路徑中位數；到 2024-12-31）\n']
    tl, J, T = compare(V, XP, trp); L += tl
    L.append(f"\n- IAKF 關閉日占 {off.mean():.1%}；觸發（減碼）次數每年 {ST['IAKF 全出清（主）']['ev']:.2f}；平均曝險 全出清 {ST['IAKF 全出清（主）']['exp']:.0%}、減半 {ST['IAKF 減半']['exp']:.0%}。")
    el, _ = episodes_years(V, XP); L += el
    j = J['IAKF 全出清（主）']; t = T['IAKF 全出清（主）']; tx = T['X 原版（N=10）']
    head = f"{'通過（列入 L-182 候選）' if j['ok'] else '不通過'}（主版本 Calmar {t.loc['2005–15','Calmar']:.2f}／{t.loc['2016–20','Calmar']:.2f}／{t.loc['2021–24','Calmar']:.2f} vs X {tx.loc['2005–15','Calmar']:.2f}／{tx.loc['2016–20','Calmar']:.2f}／{tx.loc['2021–24','Calmar']:.2f}，P {j['p']:.2f}；減半 {T['IAKF 減半'].loc['2016–20','Calmar']:.2f}／{T['IAKF 減半'].loc['2021–24','Calmar']:.2f}）"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=2)


if __name__ == '__main__':
    print(main()['summary'])
