# L-182：X 線保留集驗收（2025-01-02～2026-11-13，只跑一次）。每邊滑價 0.30%（X 線）；期初空手。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import L165
HEND = pd.Timestamp('2026-11-13'); HST = pd.Timestamp('2025-01-02')
L165.END = HEND                                            # 延伸模擬終點到保留集末日（只在本程式）
from data import Base
import evalu as E, engine, rank
import L171
from L171 import XFix
from L177 import XVar
from L184 import XD
from M290 import d250, tophalf
import M291
from M272 import block_p

SEEDS, NP = L165.SEEDS, L165.NP


class XH(XD):
    """mode_：None＝X；('add',k)／('rep',k)；('J',)＝聯合；('F4',)＝剔除三率三降。"""
    Q = None
    def cands(self, t, ver):
        m = self.mode_
        if ver != 20.0 or m is None or m[0] in ('add', 'rep'): return super().cands(t, ver)
        key = (m, t)
        if key not in self._c:
            base = XFix.cands(self, t, 20.0)
            if m[0] == 'J':
                self._c[key] = np.sort(tophalf(base, d250(self.CAv, t, base))) if len(base) else base
            elif m[0] == 'F4':
                F = M291.feats(self.Q, self.dates[t]).reindex(np.asarray(self.keys_)[base])
                self._c[key] = base[~(F['F4 三率三降'].values == 1.0)]
        return self._c[key]


def met(r):
    r = r.loc[HST:HEND]; a = E.met(r); return a[0], a[1], a[2]


def main():
    B = Base(); S = XH(B); S.keys_ = np.asarray(B.keys).astype(str); XH.Q = M291.quarters()
    d = pd.DatetimeIndex(B.dates); i0 = int(d.searchsorted(HST)); S.t0 = i0
    assert S.dates[S.TEND - 1] <= HEND and S.dates[S.TEND - 1] >= pd.Timestamp('2026-11-01'), 'TEND 未延伸到保留集'
    trp = pd.Series(B.get('TAIEX_TR_RET'), index=d).fillna(0)
    tr = met(trp)
    L171.SLIP = 0.003
    VERS = {'X 原版（主判定）': (None, ('all', 10, 1.0)), '主候選：X ∩ 距高 ≤ 5%': (('add', 0.05), ('all', 10, 1.0)),
            '衛星：X ∩ 距高 ≤ 10%': (('add', 0.10), ('all', 10, 1.0)), '候選：距高 ≤ 5% 取代 W%R50': (('rep', 0.05), ('all', 10, 1.0)),
            '候選：聯合版（X ∩ 距高前半）': (('J',), ('all', 10, 1.0)), '觀察：L-179 趨勢股前 10': (None, ('pool', 10, 1.0, 'top10')),
            '觀察：N=12': (None, ('all', 12, 1.0)), '觀察：L-169 趨勢股 2 倍': (None, ('all', 10, 2.0)), '觀察：L-170 上限 14%': (None, ('pool', 7, 1.0)),
            '觀察：X 剔除三率三降': (('F4',), ('all', 10, 1.0))}
    P = {}; ST = {}
    for nm, (mode, sv) in VERS.items():
        S.mode_ = mode; S.log = []
        P[nm] = [S.path(p, sv, 'E1', sb)[0].loc[:HEND] for sb in SEEDS for p in range(NP)]
        ST[nm] = pd.DataFrame(S.log)
    L171.SLIP = 0.0015
    # V4.1、X1、定版（kit，滑價依原設定 0.15%）
    rv = rank.RankSim(engine.load_spec('v41'), B); mix = rank.MixSim(engine.load_spec('small_combo'), B)
    for s in [rv] + list(mix.subs): s.s0 = int(s.dates.searchsorted(HST)) if hasattr(s, 'dates') else i0
    VP, BM = [], []
    for sb in SEEDS:
        VP += [x.loc[:HEND] for x in rv.run(NP, seed_base=sb)['paths']]; BM += [x.loc[:HEND] for x in mix.run(NP, seed_base=sb)['paths']]
    P['組合：X 60%＋V4.1 40%'] = [rank.mix_series([a, b], [0.6, 0.4]) for a, b in zip(P['X 原版（主判定）'], VP)]
    P['對照：定版（X1 60%＋V4.1 40%）'] = BM; P['對照：V4.1 單獨'] = VP
    L = ['# L-182：X 線保留集驗收（2025-01-02～2026-11-13；3 組種子 × 100 路徑中位數；X 線每邊滑價 0.30%，定版／V4.1 依原設定 0.15%）\n']
    L.append('| 版本 | 年化 | 最大回撤 | Calmar | 相對加權報酬指數 | 三組種子 Calmar | 平均檔數／曝險 |'); L.append('|---|---|---|---|---|---|---|')
    M = {}
    for nm, ps in P.items():
        A = np.array([met(x) for x in ps]); med = np.nanmedian(A, 0); M[nm] = med
        sd = '／'.join(f'{np.nanmedian(A[k*NP:(k+1)*NP, 2]):.2f}' for k in range(len(SEEDS)))
        st = ST.get(nm); se = f'{st.n.mean():.1f}／{st.exp.mean():.0%}' if st is not None and len(st) else '—'
        L.append(f'| {nm} | {med[0]:+.1%} | {med[1]:.1%} | {med[2]:.2f} | {(med[0]-tr[0])*100:+.1f}pt | {sd} | {se} |')
    L.append(f'| 加權報酬指數 | {tr[0]:+.1%} | {tr[1]:.1%} | {tr[2]:.2f} | — | — | — |')
    def judge(nm): m = M[nm]; return m[0] > tr[0] and m[2] >= 0.8 and m[1] >= -0.35
    jx = judge('X 原版（主判定）'); jc = judge('主候選：X ∩ 距高 ≤ 5%')
    L.append(f"\n**主判定（X 原版）：{'通過' if jx else '不通過'}**（年化 > 報酬指數：{'是' if M['X 原版（主判定）'][0] > tr[0] else '否'}；Calmar ≥ 0.8：{'是' if M['X 原版（主判定）'][2] >= 0.8 else '否'}；回撤不深於 −35%：{'是' if M['X 原版（主判定）'][1] >= -0.35 else '否'}）")
    L.append(f"**主候選（X ∩ 距高 ≤ 5%）：{'通過' if jc else '不通過'}**；相對 X 的 Calmar 差 {M['主候選：X ∩ 距高 ≤ 5%'][2]-M['X 原版（主判定）'][2]:+.2f}、回撤差 {(M['主候選：X ∩ 距高 ≤ 5%'][1]-M['X 原版（主判定）'][1])*100:+.1f}pt。\n")
    # 月報酬
    mm = lambda ps: E.path_mean(ps).loc[HST:HEND].groupby(lambda x: x.to_period('M')).apply(lambda s: (1 + s).prod() - 1)
    keys = ['X 原版（主判定）', '主候選：X ∩ 距高 ≤ 5%', '衛星：X ∩ 距高 ≤ 10%', '觀察：L-179 趨勢股前 10', '對照：定版（X1 60%＋V4.1 40%）']
    Y = pd.DataFrame({k: mm(P[k]) for k in keys}); Y['加權報酬指數'] = trp.loc[HST:HEND].groupby(lambda x: x.to_period('M')).apply(lambda s: (1 + s).prod() - 1)
    L.append('\n## 月報酬（路徑平均）\n'); L.append('| 月 | ' + ' | '.join(Y.columns) + ' |'); L.append('|' + '---|' * (len(Y.columns) + 1))
    for ix, r in Y.iterrows(): L.append(f'| {ix} | ' + ' | '.join(f'{x:+.1%}' for x in r) + ' |')
    # 虧轉盈（X 名單內，描述）
    rows = []
    for k_, t in enumerate(S.rd):
        if d[t] < HST or k_ + 1 >= len(S.rd) or S.rd[k_ + 1] + 1 >= S.TEND: continue
        X = XFix.cands(S, t, 20.0); X = X[S.V[t + 1, X] & (S.OA[t + 1, X] > 0)]
        if len(X) == 0: continue
        F = M291.feats(XH.Q, d[t]).reindex(S.keys_[X]); i1 = S.rd[k_ + 1] + 1
        px = np.where(S.V[i1, X] & (S.OA[i1, X] > 0), S.OA[i1, X], S.Cf[i1 - 1, X])
        with np.errstate(all='ignore'): r = px / S.OA[t + 1, X] - 1
        for i in range(len(X)): rows.append(dict(t=d[t], r=r[i], f2=F['F2 虧轉盈'].iloc[i], f4=F['F4 三率三降'].iloc[i]))
    Dd = pd.DataFrame(rows).dropna(subset=['r']); Dd['ex'] = Dd.r - Dd.groupby('t').r.transform('mean')
    for c, lab in (('f2', '虧轉盈'), ('f4', '三率三降')):
        z = Dd.dropna(subset=[c]); L.append(f"- X 名單內「{lab}」：是組 {int((z[c]==1).sum())} 筆、平均月超額 {z[z[c]==1].ex.mean():+.2%}；否組 {z[z[c]==0].ex.mean():+.2%}（2016–24 樣本內：虧轉盈 +1.47pt、三率三降 −1.27pt）。")
    head = f"X 原版{'通過' if jx else '不通過'}（年化 {M['X 原版（主判定）'][0]:+.1%}／回撤 {M['X 原版（主判定）'][1]:.1%}／Calmar {M['X 原版（主判定）'][2]:.2f}；報酬指數 {tr[0]:+.1%}／{tr[1]:.1%}）；主候選距高 5% {'通過' if jc else '不通過'}（Calmar {M['主候選：X ∩ 距高 ≤ 5%'][2]:.2f}）"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=1)


if __name__ == '__main__':
    print(main()['summary'])
