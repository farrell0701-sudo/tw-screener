# L-181：聯合版組合層消融（R∩W∩D、R∩D、U∩W∩D vs X）。3 個變體；只描述。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import M264
from L177 import XVar, compare, episodes_years
from L165 import SEEDS, NP, END
from M290 import d250, tophalf


class XAbl(XVar):
    mode_ = 'X'
    def __init__(self, B):
        super().__init__(B); self.CAv = np.where(np.asarray(B.F['VALID'], bool), np.asarray(B.F['CA'], float), np.nan)
        self.Ua = np.asarray(M264.sig_arrays(B)[1], bool); self._c = {}
    def cands(self, t, ver):
        if ver != 20.0 or self.mode_ == 'X': return super().cands(t, ver)
        key = (self.mode_, t)
        if key not in self._c:
            w = self.W[t]; R = super().cands(t, 'P0')
            if self.mode_ == 'J': base = R[np.isfinite(w[R]) & (w[R] < 20)]
            elif self.mode_ == 'RD': base = R
            else: U = np.nonzero(self.Ua[t])[0]; base = U[np.isfinite(w[U]) & (w[U] < 20)]
            self._c[key] = np.sort(tophalf(base, d250(self.CAv, t, base))) if t >= 250 else np.zeros(0, int)
        return self._c[key]


def main():
    B = Base(); S = XAbl(B); d = pd.DatetimeIndex(B.dates); trp = pd.Series(B.get('TAIEX_TR_RET'), index=d).loc[:END]
    runm = lambda m: (setattr(S, 'mode_', m), S.log.clear(), [S.path(p, ('all', 10, 1.0), 'E1', sb)[0] for sb in SEEDS for p in range(NP)])[2]
    XP = runm('X'); lx = pd.DataFrame(S.log)
    V = {}; ST = {'X：R∩W': lx}
    for m, nm in (('J', '聯合 R∩W∩D'), ('RD', '拿掉 W：R∩D'), ('UWD', '拿掉 R：U∩W∩D')):
        V[nm] = runm(m); ST[nm] = pd.DataFrame(S.log)
    L = ['# L-181：聯合版組合層消融（3 組種子 × 100 路徑中位數；到 2024-12-31；資料已看過，只描述）\n']
    tl, J, T = compare(V, XP, trp); L += tl
    L.append('\n## 平均檔數與目標曝險\n'); L.append('| 版本 | 名單檔數（略過後） | 目標曝險 |'); L.append('|---|---|---|')
    for k, s in ST.items(): L.append(f'| {k} | {s.n.mean():.1f} | {s.exp.mean():.0%} |')
    el, _ = episodes_years(V, XP); L += el
    t = T['聯合 R∩W∩D']; tx = T['X 原版（N=10）']
    head = f"聯合 Calmar {t.loc['2005–15','Calmar']:.2f}／{t.loc['2016–20','Calmar']:.2f}／{t.loc['2021–24','Calmar']:.2f}（P {J['聯合 R∩W∩D']['p']:.2f}，記錄判準{'過' if J['聯合 R∩W∩D']['ok'] else '不過'}）；拿掉 W {T['拿掉 W：R∩D'].loc['2016–20','Calmar']:.2f}／{T['拿掉 W：R∩D'].loc['2021–24','Calmar']:.2f}；拿掉 R {T['拿掉 R：U∩W∩D'].loc['2016–20','Calmar']:.2f}／{T['拿掉 R：U∩W∩D'].loc['2021–24','Calmar']:.2f}；X {tx.loc['2005–15','Calmar']:.2f}／{tx.loc['2016–20','Calmar']:.2f}／{tx.loc['2021–24','Calmar']:.2f}"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=3)


if __name__ == '__main__':
    print(main()['summary'])
