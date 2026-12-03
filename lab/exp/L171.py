# L-171：X 線模擬接上漲跌停鎖死、開盤可疑處理（E1 重試／E2 留現金），並補必報檢查 B（引擎修正；不計 DSR）。
# 執行：python lab/core/run.py L-171
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import evalu as E
import L165, M264
from L165 import SEEDS, NP, END, SKIP, FEE, TAX, SLIP, SEGS, seg

STRATS = {'X（L-165）': ('all', 10, 1.0), 'L-169 趨勢股 2 倍': ('all', 10, 2.0), 'L-170 X∩池 上限 14%': ('pool', 7, 1.0)}


class XFix(L165.P1c):
    def __init__(self, B):
        super().__init__(B); _, _, self.pool = M264.sig_arrays(B)
        self.CA = np.asarray(B.F['CA'], np.float64); self.LU = np.asarray(B.P['LUL'], bool); self.LD = np.asarray(B.P['LDL'], bool); self.OS = np.asarray(B.P['OSUS'], bool)
        dd = pd.to_datetime(B.P['meta']['delist_date'], errors='coerce').to_numpy()
        self.REL = np.array([int(self.dates.searchsorted(x)) if not pd.isna(x) else 10 ** 9 for x in dd])

    def weights(self, t, c, sv):
        mode, m, k = sv
        n = len(c)
        if n == 0: return np.zeros(0)
        if k != 1.0:
            kk = np.where(self.pool[t, c], k, 1.0); return np.minimum(n / max(n, m) * kk / kk.sum(), 0.10)
        return np.full(n, 1.0 / max(n, m))

    def path(self, p, sv, em, seed_base, delist=('A', 0.0)):
        mode = sv[0]
        rng = np.random.default_rng(seed_base + p); s0 = self.t0 + p % 20; T = self.TEND
        RD = set(self.rd); N = self.N; OA, Cf, V, LV, CA = self.OA, self.Cf, self.V, self.LASTV, self.CA
        LU, LD, OS = self.LU, self.LD, self.OS
        sh = np.zeros(N); cash = 1.0; eqp = 1.0; ret = np.zeros(T)
        psell = {}; pbuy = {}; frozen = {}
        st = dict(buy=0, b_blk=0, b_lu=0, b_os=0, b_fill_late=0, b_delay=0, b_never=0, sell=0, s_blk=0, s_delay=0, bfrz=0)
        bsince = {}; ssince = {}

        def buyable(i, j): return V[i, j] and OA[i, j] > 0 and not LU[i, j] and not OS[i, j]
        def sellable(i, j): return V[i, j] and not LD[i, j] and (OA[i, j] > 0 or OS[i, j])
        def sellpx(i, j): return (CA[i, j] if (OS[i, j] or not OA[i, j] > 0) else OA[i, j]) * (1 - SLIP)

        for i in range(s0, T):
            # 下市
            held = sh > 0
            dl = held & (i > LV)
            if dl.any():
                for j in np.nonzero(dl)[0]:
                    if delist[0] == 'B' and LD[LV[j], j]:
                        frozen[j] = (sh[j] * Cf[LV[j], j] * (1 - delist[1]), self.REL[j]); st['bfrz'] += 1
                    else:
                        cash += sh[j] * Cf[LV[j], j] * (1 - SLIP) * (1 - FEE - TAX)
                    sh[j] = 0; psell.pop(j, None); pbuy.pop(j, None)
            for j in [j for j, (v, r) in frozen.items() if i >= r]:
                cash += frozen.pop(j)[0] * (1 - FEE - TAX)
            t = i - 1
            if t in RD and t >= s0 - 1:
                for j in pbuy: st['b_never'] += 1
                psell.clear(); pbuy.clear(); bsince.clear(); ssince.clear()
                c = self.cands(t, 20.0)
                if mode == 'pool': c = c[self.pool[t, c]]
                c = c[rng.random(len(c)) >= SKIP]
                w = self.weights(t, c, sv)
                held = sh > 0
                pxv = np.where(V[i] & (OA[i] > 0), OA[i], Cf[t])
                eq = cash + float((sh[held] * pxv[held]).sum()) + sum(v for v, _ in frozen.values())
                tgtv = np.zeros(N); tgtv[c] = w * eq
                if em == 'E0':
                    tradable = V[i] & (OA[i] > 0); px = pxv
                    tgt = np.nan_to_num(tgtv / np.where(px > 0, px, np.nan))
                    tgt[c[~tradable[c]]] = 0.0
                    keep = held & ~tradable; tgt[keep] = sh[keep]
                    d = tgt - sh
                    sell = (d < 0) & tradable
                    cash += float((-d[sell] * OA[i, sell]).sum()) * (1 - SLIP) * (1 - FEE - TAX); sh[sell] = tgt[sell]
                    buy = (d > 0) & tradable
                    if buy.any():
                        cost = d[buy] * OA[i, buy] * (1 + SLIP) / (1 - FEE); tot = float(cost.sum())
                        sc = min(1.0, cash / tot) if tot > 0 else 0.0
                        sh[buy] += d[buy] * sc; cash -= tot * sc
                else:
                    curv = sh * pxv
                    # 賣（含減碼）
                    for j in np.nonzero(held & (curv > tgtv + 1e-12))[0]:
                        q = sh[j] - (tgtv[j] / pxv[j] if pxv[j] > 0 else 0.0); q = min(q, sh[j])
                        st['sell'] += 1
                        if sellable(i, j):
                            cash += q * sellpx(i, j) * (1 - FEE - TAX); sh[j] -= q
                        else:
                            psell[j] = q; ssince[j] = i; st['s_blk'] += 1
                    # 買（含加碼）
                    for j in np.nonzero(tgtv > curv + 1e-12)[0]:
                        amt = tgtv[j] - curv[j]; st['buy'] += 1
                        if buyable(i, j):
                            cost = amt * (1 + SLIP) / (1 - FEE); a = min(amt, cash * (1 - FEE) / (1 + SLIP)) if cost > cash else amt
                            if a > 0: sh[j] += a / OA[i, j]; cash -= a * (1 + SLIP) / (1 - FEE)
                        else:
                            st['b_blk'] += 1; st['b_lu'] += int(LU[i, j]); st['b_os'] += int(OS[i, j] and not LU[i, j])
                            if em == 'E1': pbuy[j] = amt; bsince[j] = i
            else:
                for j in list(psell):
                    if sellable(i, j):
                        q = min(psell.pop(j), sh[j]); cash += q * sellpx(i, j) * (1 - FEE - TAX); sh[j] -= q
                        st['s_delay'] += i - ssince.pop(j)
                for j in list(pbuy):
                    if buyable(i, j):
                        amt = pbuy.pop(j); a = min(amt, cash * (1 - FEE) / (1 + SLIP))
                        if a > 0: sh[j] += a / OA[i, j]; cash -= a * (1 + SLIP) / (1 - FEE)
                        st['b_fill_late'] += 1; st['b_delay'] += i - bsince.pop(j)
            held = sh > 0
            eq = cash + float((sh[held] * Cf[i, held]).sum()) + sum(v for v, _ in frozen.values())
            ret[i] = eq / eqp - 1; eqp = eq
        return pd.Series(ret[self.t0:T], index=self.dates[self.t0:T]), st


def main():
    B = Base(); S = XFix(B); trp = pd.Series(B.get('TAIEX_TR_RET'), index=B.dates).loc[:END]
    run = lambda sv, em, dl=('A', 0.0): [S.path(p, sv, em, sb, dl) for sb in SEEDS for p in range(NP)]
    R = {}
    for sn, sv in STRATS.items():
        for em in ('E0', 'E1', 'E2'): R[(sn, em)] = run(sv, em)
    # 基準重現檢查：E0 X 與 L-165 原程式
    orig = [L165.P1c.path(S, p, 20.0, sb) for sb in SEEDS[:1] for p in range(5)]
    chk = max(float((a[0] - b[0]).abs().max()) for a, b in zip(orig, R[('X（L-165）', 'E0')][:5]))
    T = {k: seg([r for r, _ in v], trp) for k, v in R.items()}
    L = ['# L-171：X 線模擬接上漲跌停鎖死與開盤可疑（3 組種子 × 100 路徑中位數；到 2024-12-31）\n']
    L.append(f'- 基準重現：E0 與 L-165 原程式前 5 條路徑日報酬最大差 {chk:.1e}（應為 0）\n')
    L.append('| 策略 | 版本 | ' + ' | '.join(SEGS) + ' |'); L.append('|' + '---|' * (len(SEGS) + 2))
    for (sn, em), t in T.items():
        L.append(f'| {sn} | {em} | ' + ' | '.join(f"{t.loc[s,'年化']:+.1%}／{t.loc[s,'回撤']:.1%}／{t.loc[s,'Calmar']:.2f}" for s in SEGS) + ' |')
    L.append('\n格式：年化／最大回撤／Calmar。E0＝原模擬；E1＝修正、買不到則每日重試（主）；E2＝修正、買不到留現金。\n')
    L.append('## E1 − E0（Calmar）\n'); L.append('| 策略 | ' + ' | '.join(SEGS) + ' | 需重看（任一段差 > 0.1） |'); L.append('|' + '---|' * (len(SEGS) + 2))
    flag = False
    for sn in STRATS:
        dc = {s: T[(sn, 'E1')].loc[s, 'Calmar'] - T[(sn, 'E0')].loc[s, 'Calmar'] for s in SEGS}; f_ = any(abs(v) > 0.1 for v in dc.values()); flag |= f_
        L.append(f'| {sn} | ' + ' | '.join(f'{dc[s]:+.2f}' for s in SEGS) + f" | {'是' if f_ else '否'} |")
    # 交易統計（E1）
    L.append('\n## 交易統計（E1，300 路徑合計）\n')
    L.append('| 策略 | 換股買單 | 首日被擋 | 其中漲停鎖死 | 其中開盤可疑 | 重試成交 | 平均延後（交易日） | 到下次換股都沒買到 | 賣單 | 被擋（跌停鎖死等） | 平均延後 |'); L.append('|' + '---|' * 11)
    for sn in STRATS:
        s = pd.DataFrame([x for _, x in R[(sn, 'E1')]]).sum()
        L.append(f"| {sn} | {s.buy:,.0f} | {s.b_blk / s.buy:.2%} | {s.b_lu / s.buy:.2%} | {s.b_os / s.buy:.2%} | {s.b_fill_late:,.0f} | {s.b_delay / max(s.b_fill_late, 1):.1f} | {s.b_never / s.buy:.2%} | {s.sell:,.0f} | {s.s_blk / max(s.sell, 1):.2%} | {s.s_delay / max(s.s_blk, 1):.1f} |")
    # 以 E1 重判 L-169、L-170
    base = T[('X（L-165）', 'E1')]; bmp = E.path_mean([r for r, _ in R[('X（L-165）', 'E1')]])
    L.append('\n## 以 E1 下的 X 為基準，重判兩個保留集觀察項（判準同 L-169／L-170）\n')
    L.append('| 策略 | ΔCalmar 2005–15 | 2016–20 | 2021–24 | P（2016–24） | Δ回撤 2005–15 | 判定 |'); L.append('|---|---|---|---|---|---|---|')
    for sn in list(STRATS)[1:]:
        t = T[(sn, 'E1')]; dc = {s: t.loc[s, 'Calmar'] - base.loc[s, 'Calmar'] for s in SEGS}
        pv = E.boot_p(E.path_mean([r for r, _ in R[(sn, 'E1')]]), bmp, lo='2016-01-01', hi='2024-12-31'); ddd = t.loc['2005–15', '回撤'] - base.loc['2005–15', '回撤']
        ok = dc['2016–20'] >= 0.15 and dc['2021–24'] >= 0.15 and pv >= 0.8 and ddd >= -0.05
        L.append(f"| {sn} | {dc['2005–15']:+.2f} | {dc['2016–20']:+.2f} | {dc['2021–24']:+.2f} | {pv:.2f} | {ddd * 100:+.1f}pt | {'通過' if ok else '不通過'} |")
    # 必報檢查 B
    L.append('\n## 必報檢查 B（X，E1）\n'); L.append('| 版本 | ' + ' | '.join(SEGS) + ' | 凍結部位（300 路徑合計） | 與 A 差 > 0.1 |'); L.append('|' + '---|' * (len(SEGS) + 3))
    L.append('| A | ' + ' | '.join(f"{T[('X（L-165）', 'E1')].loc[s,'Calmar']:.2f}" for s in SEGS) + ' | — | |')
    bflag = False
    for disc in (0.0, 0.5, 1.0):
        rb = run(STRATS['X（L-165）'], 'E1', ('B', disc)); tb = seg([r for r, _ in rb], trp); nf = sum(x['bfrz'] for _, x in rb)
        dif = max(abs(tb.loc[s, 'Calmar'] - T[('X（L-165）', 'E1')].loc[s, 'Calmar']) for s in SEGS); bflag |= dif > 0.1
        L.append(f'| B 折扣 {disc:.0%} | ' + ' | '.join(f"{tb.loc[s,'Calmar']:.2f}" for s in SEGS) + f' | {nf} | {"是" if dif > 0.1 else "否"} |')
    xs = T[('X（L-165）', 'E1')]
    S3 = ('2005–15', '2016–20', '2021–24'); x0 = T[('X（L-165）', 'E0')]
    head = ('X E1 Calmar ' + '／'.join(f"{xs.loc[s, 'Calmar']:.2f}" for s in S3) + '（E0 ' + '／'.join(f"{x0.loc[s, 'Calmar']:.2f}" for s in S3) + '）；'
            + ('結論需重看' if flag else '各段差 ≤ 0.1') + '；檢查 B ' + ('需回報' if bflag else '各段差 ≤ 0.1'))
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={'X E1': bmp}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
