# M-290：聯合版（R∩W∩D）訊號層消融。描述性。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M272 import Ctx

LT, RT = -0.15, 0.20


def d250(CA, t, idx):
    W = CA[t - 249:t + 1, idx]
    with np.errstate(all='ignore'): return W[-1] / np.nanmax(W, 0) - 1


def tophalf(idx, v):
    m = np.isfinite(v); idx, v = idx[m], v[m]
    if len(idx) == 0: return idx
    return idx[v >= np.median(v)]


def topk(idx, v, k):
    m = np.isfinite(v); idx, v = idx[m], v[m]
    return idx[np.argsort(-v)[:k]]


def main():
    C = Ctx(); S, B = C.S, C.B; d = pd.DatetimeIndex(C.d)
    CA = np.where(np.asarray(B.F['CA'], bool) if False else np.asarray(B.F['VALID'], bool), np.asarray(B.F['CA'], float), np.nan)
    rows = []
    for k, t in enumerate(C.rd):
        if t < 260 or t + 1 >= S.TEND or k + 1 >= len(C.rd) or C.rd[k + 1] + 1 >= S.TEND or d[t].year > 2024: continue
        ok = S.V[t + 1] & (S.OA[t + 1] > 0)
        U = np.nonzero(np.asarray(C.U[t], bool) & ok)[0]
        R = S.cands(t, 'P0'); R = R[ok[R]]
        if len(R) < 20: continue
        w = S.W[t]; wsel = lambda idx: idx[np.isfinite(w[idx]) & (w[idx] < 20)]
        D = lambda idx: tophalf(idx, d250(CA, t, idx))
        RW = wsel(R); UW = wsel(U); J = D(RW); kk = len(J)
        sets = {'聯合 R∩W∩D': J, 'X：R∩W（拿掉 D）': RW, 'R∩D（拿掉 W）': D(R), 'U∩W∩D（拿掉 R）': D(UW),
                'R（只留營收）': R, 'U∩W（只留 W）': UW, 'U∩D（只留 D）': D(U), 'U 全部': U,
                '同檔數：R 內 D 前 k（拿掉 W）': topk(R, d250(CA, t, R), kk), '同檔數：U∩W 內 D 前 k（拿掉 R）': topk(UW, d250(CA, t, UW), kk),
                '同檔數：U 內 D 前 k（只留 D）': topk(U, d250(CA, t, U), kk)}
        p1 = {}
        for nm, idx in sets.items():
            if len(idx) == 0: rows.append(dict(t=d[t], v=nm, r=np.nan, n=0)); continue
            px = C.exit_px(k + 1, idx)
            with np.errstate(all='ignore'): r = px / S.OA[t + 1, idx] - 1
            r = r[np.isfinite(r)]
            rows.append(dict(t=d[t], v=nm, r=r.mean(), med=np.median(r), lt=(r < LT).mean(), rt=(r > RT).mean(), n=len(idx), rs=r))
    Dd = pd.DataFrame(rows); Dd['per'] = np.where(Dd.t.dt.year <= 2015, '2005–15', '2016–24')
    L = ['# M-290：聯合版（營收 R × W%R50 < 20 W × 距 250 日高前半 D）訊號層消融（2005–2024，不含成本）\n']
    order = list(dict.fromkeys(Dd.v))
    for per in ('2005–15', '2016–24'):
        q = Dd[Dd.per == per]
        L.append(f'\n## {per}（{q.t.nunique()} 個月）\n')
        L.append('| 版本 | 每月平均 | 差 vs 聯合 | 個股中位數 | 左尾率 | 右尾率 | 平均檔數 | 0 檔月份 |'); L.append('|---|---|---|---|---|---|---|---|')
        jm = q[q.v == '聯合 R∩W∩D'].set_index('t').r
        for v in order:
            z = q[q.v == v]; rs = np.concatenate([x for x in z.rs if isinstance(x, np.ndarray)]) if z.rs.notna().any() else np.array([])
            m = z.set_index('t').r; dif = (m.fillna(0) - jm.fillna(0)).mean()
            L.append(f"| {v} | {m.fillna(0).mean():+.2%} | {'' if v.startswith('聯合') else f'{dif*100:+.2f}pt'} | {np.median(rs):+.2%} | {(rs < LT).mean():.1%} | {(rs > RT).mean():.1%} | {z.n.mean():.1f} | {(z.n == 0).mean():.0%} |")
    L.append('\n註：0 檔月份的報酬記為 0（持現金）。「差 vs 聯合」＝該版本每月平均 − 聯合版。\n')
    # 邊際貢獻
    L.append('\n## 各成分的邊際貢獻（聯合 − 拿掉該成分；每月 pt）\n')
    L.append('| 成分 | 規則版 2005–15 | 2016–24 | 同檔數版 2005–15 | 2016–24 |'); L.append('|---|---|---|---|---|')
    def mm(v, per): return Dd[(Dd.per == per) & (Dd.v == v)].set_index('t').r.fillna(0)
    for comp, a, b in (('D 距 250 日高', 'X：R∩W（拿掉 D）', None), ('W W%R50 < 20', 'R∩D（拿掉 W）', '同檔數：R 內 D 前 k（拿掉 W）'), ('R 營收', 'U∩W∩D（拿掉 R）', '同檔數：U∩W 內 D 前 k（拿掉 R）')):
        c = [f"{(mm('聯合 R∩W∩D', per) - mm(a, per)).mean()*100:+.2f}" for per in ('2005–15', '2016–24')]
        c += [f"{(mm('聯合 R∩W∩D', per) - mm(b, per)).mean()*100:+.2f}" if b else '—' for per in ('2005–15', '2016–24')]
        L.append(f'| {comp} | ' + ' | '.join(c) + ' |')
    head = '見表'
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head)


if __name__ == '__main__':
    print(main()['summary'])
