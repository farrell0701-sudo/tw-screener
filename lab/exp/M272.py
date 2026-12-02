# M-272：X 預備名單——提早一個月買「R1 單月年增前 10% ∩ T_ld 前 30%」的非 X 股票（確認集：偶數代碼 2005–2015）。
# 執行：python lab/core/run.py M-272
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import L165, M264, M120

HS = (1, 3, 6, 12); LT, RT, STOP = -0.15, 0.20, -0.15


class Ctx:
    def __init__(self):
        B = Base(); S = L165.P1c(B); self.B, self.S, self.d = B, S, B.dates
        self.Tr, self.U, self.pool = M264.sig_arrays(B)
        R1 = M120.rev_factors()['R1 單月年增']; R1.columns = R1.columns.astype(str); self.R1 = R1
        self.odd = np.array([str(k)[-1].isdigit() and int(str(k)[-1]) % 2 == 1 for k in B.keys])
        self.s2 = np.asarray(B.get('BEAR_BULLLINE'), bool)
        self.rd = list(S.rd)

    def pct(self, x, t):
        m = self.U[t] & np.isfinite(x); out = np.full(self.B.N, np.nan)
        out[m] = pd.Series(x[m]).rank(pct=True).to_numpy(); return out

    def prep(self, t):
        S = self.S; mo = self.d[t].to_period('M') - 1
        r1 = self.R1.loc[mo].reindex(self.B.keys).to_numpy(np.float64) if mo in self.R1.index else np.full(self.B.N, np.nan)
        p1 = self.pct(r1, t); pt = self.pct(self.Tr[t].astype(np.float64), t)
        inx = np.zeros(self.B.N, bool); inx[S.cands(t, 20.0)] = True
        return np.nonzero(self.U[t] & ~inx & (np.nan_to_num(p1) >= 0.90) & (np.nan_to_num(pt) >= 0.70))[0]

    def exit_px(self, k_exit, j):
        """第 k_exit 個換股日 +1 開盤賣；超過 TEND 回傳 None。"""
        S = self.S
        if k_exit >= len(self.rd): return None
        i1 = self.rd[k_exit] + 1
        if i1 >= S.TEND: return None
        ok = S.V[i1, j] & (S.OA[i1, j] > 0)
        return np.where(ok, S.OA[i1, j], S.Cf[i1 - 1, j])

    def fwd(self, k, j, h):
        S = self.S; t = self.rd[k]; i0 = t + 1; p0 = S.OA[i0, j]; p1 = self.exit_px(k + h, j)
        if p1 is None: return None
        with np.errstate(all='ignore'): return p1 / p0 - 1

    def stop1(self, k, j):
        S = self.S; t = self.rd[k]; i0 = t + 1; i1 = self.rd[k + 1] + 1; p0 = S.OA[i0, j]; out = []
        for jj, pp in zip(j, p0):
            px = S.Cf[i0:i1, jj] / pp - 1; hit = np.nonzero(px <= STOP)[0]
            p1 = self.exit_px(k + 1, np.array([jj]))[0]
            if len(hit) and i0 + hit[0] + 1 < i1:
                kk = i0 + hit[0] + 1; p1 = S.OA[kk, jj] if (S.V[kk, jj] and S.OA[kk, jj] > 0) else S.Cf[kk, jj]
            out.append(p1 / pp - 1)
        return np.array(out)


def block_p(x, nb=2000, blk=12, seed=272):
    x = np.asarray(x); n = len(x); rng = np.random.default_rng(seed); k = int(np.ceil(n / blk)); out = []
    for _ in range(nb):
        st = rng.integers(0, n - blk + 1, k); idx = np.concatenate([np.arange(s, s + blk) for s in st])[:n]; out.append(x[idx].mean())
    return float((np.array(out) > 0).mean())


def collect(C, codes_mask, y0, y1):
    S, d = C.S, C.d; rows = []; ub = []
    for k, t in enumerate(C.rd):
        if not (y0 <= d[t].year <= y1) or t + 1 >= S.TEND or k + 1 >= len(C.rd) or C.rd[k + 1] + 1 >= S.TEND: continue
        u = np.nonzero(C.U[t] & codes_mask & S.V[t + 1] & (S.OA[t + 1] > 0))[0]
        P = C.prep(t); P = P[codes_mask[P] & S.V[t + 1, P] & (S.OA[t + 1, P] > 0)]
        X = S.cands(t, 20.0); X = X[codes_mask[X] & S.V[t + 1, X] & (S.OA[t + 1, X] > 0)]
        nx = np.zeros(C.B.N, bool); nx[S.cands(C.rd[k + 1], 20.0)] = True
        inx = np.zeros(C.B.N, bool); inx[S.cands(t, 20.0)] = True
        bench = {h: C.fwd(k, u, h) for h in HS}
        bm = {h: (np.nanmean(v) if v is not None else np.nan) for h, v in bench.items()}
        ub.append(dict(t=d[t], ult=float(np.mean(bench[1] <= LT)), base_nx=float(nx[u][~inx[u]].mean()), **{f'b{h}': bm[h] for h in HS}))
        for nm, idx in (('prep', P), ('X', X)):
            if len(idx) == 0: continue
            r = {h: C.fwd(k, idx, h) for h in HS}
            rs = C.stop1(k, idx)
            for n_, j in enumerate(idx):
                rows.append(dict(t=d[t], g=nm, j=j, bear=bool(C.s2[t - 1]), nx=bool(nx[j]), rs=rs[n_] - bm[1],
                                 r1=r[1][n_], **{f'e{h}': (r[h][n_] - bm[h]) if r[h] is not None else np.nan for h in HS}))
    return pd.DataFrame(rows), pd.DataFrame(ub).set_index('t')


def main():
    C = Ctx(); L = ['# M-272：X 預備名單（R1 單月年增前 10% ∩ T_ld 前 30%，不在 X）\n']
    L.append('t+1 開盤買；1 個月＝下一換股日 +1 開盤賣；3／6／12 個月＝買進持有。超額＝個股 − 同日 U 全體等權。\n')
    res = None
    for nm, mask in (('確認集（偶數代碼，2005–2015）', ~C.odd), ('參考：奇數代碼 2005–2015（M-271 已看過）', C.odd)):
        Z, UB = collect(C, mask, 2005, 2015); P = Z[Z.g == 'prep']; X = Z[Z.g == 'X']
        me = P.groupby('t').e1.mean(); pP = block_p(me.values)
        lt = (P.r1 <= LT).mean(); ult = UB.ult.mean(); rt = (P.r1 >= RT).mean()
        nxr = P.nx.mean(); base = UB.base_nx.mean()
        L.append(f'## {nm}\n')
        L.append(f'- 預備名單 {len(P):,} 筆、{P.t.nunique()} 個月（每月中位數 {P.groupby("t").size().median():.0f} 檔）；同期 X 候選 {len(X):,} 筆')
        L.append('\n| 指標 | 預備名單 | X 候選（對照） |'); L.append('|---|---|---|')
        L.append(f'| (1) 1 個月平均超額 | {P.e1.mean() * 100:+.2f}pt（月序列 P＞0＝{pP:.2f}） | {X.e1.mean() * 100:+.2f}pt |')
        L.append(f'| 1 個月超額中位數 | {P.e1.median() * 100:+.2f}pt | {X.e1.median() * 100:+.2f}pt |')
        L.append(f'| (2) 左尾率（≤ {LT:.0%}）／U 左尾率 | {lt:.1%}／{ult:.1%}（差 {(lt - ult) * 100:+.1f}pt） | {(X.r1 <= LT).mean():.1%} |')
        L.append(f'| 右尾率（≥ +{RT:.0%}） | {rt:.1%} | {(X.r1 >= RT).mean():.1%} |')
        L.append(f'| (3) 含停損平均超額 | {P.rs.mean() * 100:+.2f}pt | {X.rs.mean() * 100:+.2f}pt |')
        L.append(f'| (4) 下個月進入 X 比例 | {nxr:.1%}（基準 {base:.1%}，{nxr / base:.1f} 倍） | |')
        for h in HS[1:]:
            L.append(f'| {h} 個月平均超額（買進持有） | {P[f"e{h}"].mean() * 100:+.2f}pt | {X[f"e{h}"].mean() * 100:+.2f}pt |')
        for st, g in (('S2 多頭換股月', P[~P.bear]), ('S2 空頭換股月', P[P.bear])):
            L.append(f'| {st}：1 個月平均超額 | {g.e1.mean() * 100:+.2f}pt（{len(g)} 筆） | {X[X.bear == (st.endswith("空頭換股月"))].e1.mean() * 100:+.2f}pt |')
        L.append(f'\n- 預備名單中下個月真的進入 X 者的 1 個月超額 {P[P.nx].e1.mean() * 100:+.2f}pt；沒進入者 {P[~P.nx].e1.mean() * 100:+.2f}pt')
        if res is None:
            ok = [P.e1.mean() >= 0.01 and pP >= 0.8, lt - ult <= 0.01, P.rs.mean() >= 0.005, nxr >= 3 * base]
            res = '確認集通過' if all(ok) else '確認集失敗（結案）'
            L.append('- 通過條件 (1) ≥ +1pt 且 P ≥ 0.8／(2) ≤ +1pt／(3) ≥ +0.5pt／(4) ≥ 3 倍：' + '／'.join('✓' if x else '✗' for x in ok) + f' → **{res}**\n')
    L.insert(1, f'**結論：{res}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=res, series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
