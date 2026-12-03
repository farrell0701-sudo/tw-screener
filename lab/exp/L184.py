# L-184：距 250 日高絕對門檻（取代／疊加 W%R50）的擇時效果。6 個變體；樣本內描述。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
from L177 import XVar, compare, episodes_years
from L165 import SEEDS, NP, END
from M290 import d250


class XD(XVar):
    mode_ = None
    def __init__(self, B):
        super().__init__(B); self.CAv = np.where(np.asarray(B.F['VALID'], bool), np.asarray(B.F['CA'], float), np.nan); self._c = {}
    def cands(self, t, ver):
        if ver != 20.0 or self.mode_ is None: return super().cands(t, ver)
        key = (self.mode_, t)
        if key not in self._c:
            fam, k = self.mode_; R = super().cands(t, 'P0')
            if t < 250 or len(R) == 0: self._c[key] = np.zeros(0, int)
            else:
                dd = d250(self.CAv, t, R); keep = np.isfinite(dd) & (dd >= -k)
                if fam == 'add': w = self.W[t, R]; keep &= np.isfinite(w) & (w < 20)
                self._c[key] = R[keep]
        return self._c[key]


def main():
    B = Base(); S = XD(B); d = pd.DatetimeIndex(B.dates); trp = pd.Series(B.get('TAIEX_TR_RET'), index=d).loc[:END]
    below = np.r_[False, np.asarray(B.get('BELOW200'), bool)[:-1]]
    def runm(m):
        S.mode_ = m; S.log = []
        P = [S.path(p, ('all', 10, 1.0), 'E1', sb)[0] for sb in SEEDS for p in range(NP)]
        return P, pd.DataFrame(S.log)
    XP, lx = runm(None); V = {}; ST = {'X：R∩W': lx}
    for fam, lab in (('rep', '取代'), ('add', '疊加')):
        for k in (0.05, 0.10, 0.15):
            nm = f'{lab} 距高 ≤ {k:.0%}'; V[nm], ST[nm] = runm((fam, k))
    L = ['# L-184：距 52 週高點絕對門檻 vs W%R50 的擇時（3 組種子 × 100 路徑中位數；到 2024-12-31；樣本內描述）\n']
    tl, J, T = compare(V, XP, trp); L += tl
    def fam_ok(lab): return all(J[f'{lab} 距高 ≤ {k:.0%}']['ok'] for k in (0.05, 0.10, 0.15))
    L.append(f"\n記錄用判定：取代族 {'三個都過' if fam_ok('取代') else '未全過'}；疊加族 {'三個都過' if fam_ok('疊加') else '未全過'}（即使通過也只列保留集觀察；L-182 的 5% 取代版維持不變）。\n")
    L.append('\n## 擇時診斷：換股日目標曝險\n')
    L.append('| 版本 | 平均檔數 | 平均曝險 | 大盤在 200 日線上 | 大盤在 200 日線下 | 0 檔月份 | 2008 | 2009 | 2020 | 2022 |'); L.append('|---|---|---|---|---|---|---|---|---|---|')
    for k, s in ST.items():
        s = s.copy(); s['b'] = below[s.t]; s['y'] = d[s.t].year; ye = s.groupby('y').exp.mean()
        L.append(f"| {k} | {s.n.mean():.1f} | {s.exp.mean():.0%} | {s[~s.b].exp.mean():.0%} | {s[s.b].exp.mean():.0%} | {(s.n == 0).mean():.0%} | " + ' | '.join(f'{ye.get(y, np.nan):.0%}' for y in (2008, 2009, 2020, 2022)) + ' |')
    L.append('\n註：曝險＝換股日目標權重合計（隨機略過 20% 後），300 條路徑合計平均。')
    el, _ = episodes_years(V, XP); L += el
    head = '；'.join(f"{nm} {T[nm].loc['2005–15','Calmar']:.2f}／{T[nm].loc['2016–20','Calmar']:.2f}／{T[nm].loc['2021–24','Calmar']:.2f}" for nm in V) + f"；X {T['X 原版（N=10）'].loc['2005–15','Calmar']:.2f}／{T['X 原版（N=10）'].loc['2016–20','Calmar']:.2f}／{T['X 原版（N=10）'].loc['2021–24','Calmar']:.2f}"
    L.insert(1, f'**結論（Calmar 2005–15／2016–20／2021–24）：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=6)


if __name__ == '__main__':
    print(main()['summary'])
