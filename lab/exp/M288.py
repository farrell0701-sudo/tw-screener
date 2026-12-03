# M-288：X 延後到 15 日、20 日買進（固定名單 vs 重新篩選）vs 現行 D0。訊號分析（探索奇數、確認偶數代碼 2005–15；2016–24 一致性）。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import M272
from M272 import Ctx, block_p

COST = 0.0077; LT, RT = -0.15, 0.20
VERS = ['D0', 'D15', 'D20', 'D15R', 'D20R']


def main():
    C = Ctx(); S, d, B = C.S, pd.DatetimeIndex(C.d), C.B
    LUL = np.asarray(B.P['LUL'], bool) if 'LUL' in B.P else np.zeros((len(d), B.N), bool)
    rows = []; srows = []
    for k, t in enumerate(C.rd):
        if t + 1 >= S.TEND or k + 1 >= len(C.rd) or C.rd[k + 1] + 1 >= S.TEND: continue
        X = S.cands(t, 20.0)
        if len(X) == 0: continue
        i1 = C.rd[k + 1] + 1; mo = d[t].month
        ent = {'D0': t + 1}
        for day, nm in ((15, 'D15'), (20, 'D20')):
            cand = [i for i in range(t + 1, i1) if d[i].month == mo and d[i].day >= day]
            ent[nm] = cand[0] if cand else None
        ent['D15R'], ent['D20R'] = ent['D15'], ent['D20']
        px1 = C.exit_px(k + 1, X)
        for v in VERS:
            e = ent[v]
            if e is None: continue
            L_ = X
            if v.endswith('R'):
                w = S.W[e - 1, X]; L_ = X[np.isfinite(w) & (w < 20)]
            n = len(L_); wgt = 1 / max(n, 10)
            for odd in (True, False):
                m = C.odd[L_] == odd; Lm = L_[m]; nm_ = m.sum()
                if nm_ == 0: rows.append(dict(t=d[t], v=v, odd=odd, r=0.0)); continue
                ok = S.V[e, Lm] & (S.OA[e, Lm] > 0) & ~LUL[e, Lm]
                p1 = px1[np.searchsorted(X, Lm)] if False else C.exit_px(k + 1, Lm)
                with np.errstate(all='ignore'): r = np.where(ok, p1 / S.OA[e, Lm] - 1 - COST, 0.0)
                r = np.nan_to_num(r)
                # 半樣本權重：每檔 1/max(n_half,10)
                rows.append(dict(t=d[t], v=v, odd=odd, r=float(r.sum() / max(nm_, 10))))
                for j, rr, o in zip(Lm, r, ok):
                    if o: srows.append(dict(t=d[t], v=v, odd=odd, j=j, r=rr))
        # 延後避開／錯過：D0 名單從 D0 到 D15、D20
        ok0 = S.V[t + 1, X] & (S.OA[t + 1, X] > 0)
        with np.errstate(all='ignore'):
            full = px1 / S.OA[t + 1, X] - 1
            for nm in ('D15', 'D20'):
                e = ent[nm]
                if e is None: continue
                pe = np.where(S.V[e, X] & (S.OA[e, X] > 0), S.OA[e, X], S.Cf[e - 1, X])
                pre = pe / S.OA[t + 1, X] - 1; w = S.W[e - 1, X]; keep = np.isfinite(w) & (w < 20)
                for j, a, b, kp, o in zip(X, pre, full, keep, ok0):
                    if o and np.isfinite(a) and np.isfinite(b): srows.append(dict(t=d[t], v='pre' + nm, odd=C.odd[j], j=j, r=b, pre=a, keep=kp))
    R = pd.DataFrame(rows); SR = pd.DataFrame(srows)
    samp = {'探索：奇數 2005–15': (True, 2005, 2015), '確認：偶數 2005–15': (False, 2005, 2015), '一致性：全部 2016–24': (None, 2016, 2024)}
    L = ['# M-288：X 延後買進（15 日、20 日；固定名單 vs 重新篩選）\n']
    J = {}
    for sn, (odd, y0, y1) in samp.items():
        q = R[(R.t.dt.year >= y0) & (R.t.dt.year <= y1)]
        if odd is not None: q = q[q.odd == odd]
        P = q.groupby(['t', 'v'])['r'].sum().unstack()      # 全部代碼時奇偶兩半相加（近似整體組合）
        sq = SR[(SR.t.dt.year >= y0) & (SR.t.dt.year <= y1) & SR.v.isin(VERS)]
        if odd is not None: sq = sq[sq.odd == odd]
        L.append(f'\n## {sn}（{len(P)} 個月）\n')
        L.append('| 版本 | 每月組合報酬平均 | 差 vs D0 | P(差>0) | 個股平均 | 個股中位數 | 左尾率 <−15% | 右尾率 >+20% | 每月平均檔數 |'); L.append('|---|---|---|---|---|---|---|---|---|')
        for v in VERS:
            if v not in P: continue
            dv = (P[v] - P['D0']).dropna(); pv = block_p(dv.values) if v != 'D0' else np.nan
            s = sq[sq.v == v]['r']; nmon = sq[sq.v == v].groupby('t').size().mean()
            J[(sn, v)] = (dv.mean(), pv)
            L.append(f"| {v} | {P[v].mean():+.2%} | {'' if v == 'D0' else f'{dv.mean()*100:+.2f}pt'} | {'' if v == 'D0' else f'{pv:.2f}'} | {s.mean():+.2%} | {s.median():+.2%} | {(s < LT).mean():.1%} | {(s > RT).mean():.1%} | {nmon:.1f} |")
    nom = [v for v in VERS[1:] if J[('探索：奇數 2005–15', v)][0] >= 0.005 and J[('探索：奇數 2005–15', v)][1] >= 0.8]
    conf = [v for v in nom if J[('確認：偶數 2005–15', v)][0] >= 0.0025 and J[('確認：偶數 2005–15', v)][1] >= 0.7]
    L.append(f"\n**判定：探索提名 {', '.join(nom) if nom else '無'}；確認通過 {', '.join(conf) if conf else '無'}。**\n")
    L.append('\n## 延後避開了多少、錯過了多少（D0 名單，全部代碼 2005–2024；整月報酬＝D0 進、下次換股出，不含成本）\n')
    L.append('| 延後到 | 整月結果 | 檔數 | 整月中位數 | D0→延後日 中位數 | 延後日→月底 中位數 | 延後日仍符合 W%R<20 的比例 |'); L.append('|---|---|---|---|---|---|---|')
    for nm in ('D15', 'D20'):
        s = SR[SR.v == 'pre' + nm].copy()
        for lab, m in (('賺錢（> 0）', s.r > 0), ('虧損（≤ 0）', s.r <= 0), ('大虧（< −15%）', s.r < LT), ('大賺（> +20%）', s.r > RT)):
            z = s[m]; post = (1 + z.r) / (1 + z.pre) - 1
            L.append(f"| {nm} | {lab} | {len(z)} | {z.r.median():+.1%} | {z.pre.median():+.1%} | {post.median():+.1%} | {z.keep.astype(bool).mean():.0%} |")
        z = s[s.r <= 0]; share = (z.pre.clip(upper=0) / z.r.where(z.r < 0)).clip(0, 2)
        L.append(f"\n- {nm}：虧損股的損失在 {nm[1:]} 日前已發生的比例中位數 {share.median():.0%}；重新篩選被剔除者整月中位數 {s[~s.keep.astype(bool)].r.median():+.1%}、保留者 {s[s.keep.astype(bool)].r.median():+.1%}。\n")
    head = f"探索提名 {', '.join(nom) if nom else '無'}；確認通過 {', '.join(conf) if conf else '無'}"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head)


if __name__ == '__main__':
    print(main()['summary'])
