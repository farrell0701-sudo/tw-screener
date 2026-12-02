# M-266：2018、2022 兩段 L-165 比 T_ld 池多跌的來源（描述性；到 2024-12-31）。
# 執行：python lab/core/run.py M-266
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import L165, M263, M264
from L165 import END

FOCUS = ('2018-06', '2021-12')


def beta_at(R, trr, i, win=120, nmin=60):
    """第 i 日收盤前 win 日（含 i）個股日報酬對指數的 beta；R：T×N 日報酬（無效＝nan）。"""
    w = R[i - win + 1:i + 1]; m = trr[i - win + 1:i + 1]; ok = np.isfinite(w)
    mm = np.where(ok, m[:, None], np.nan); n = ok.sum(0)
    with np.errstate(all='ignore'):
        cov = np.nansum((w - np.nanmean(w, 0)) * (mm - np.nanmean(mm, 0)), 0) / np.maximum(n - 1, 1)
        var = np.nanvar(mm, 0, ddof=1)
        return np.where(n >= nmin, cov / var, np.nan)


def daily_returns(B):
    CA = np.asarray(B.F['CA'], np.float64); V = np.asarray(B.F['VALID'], bool)
    with np.errstate(all='ignore'):
        R = np.full(CA.shape, np.nan); R[1:] = CA[1:] / CA[:-1] - 1
    R[1:][~(V[1:] & V[:-1])] = np.nan
    return np.clip(R, -0.5, 0.5)


def cohorts(S):
    """M-263 固定名單：[(換股日 t, 持股陣列 c, 持有起 i0, 持有迄 i1)]。"""
    TEND = S.TEND; rd = [t for t in S.rd if t + 1 < TEND]; out = []
    for k, t in enumerate(rd):
        c = S.cands(t, 20.0); i0 = t + 1; i1 = rd[k + 1] + 1 if k + 1 < len(rd) else TEND - 1
        c = c[S.V[i0, c] & (S.OA[i0, c] > 0)]; out.append((t, c, i0, i1))
    return out


def main():
    B = Base(); S = L165.P1c(B); d = B.dates
    Tr, U, pool = M264.sig_arrays(B)
    R = daily_returns(B); trr = np.nan_to_num(np.asarray(B.get('TAIEX_TR_RET'), np.float64))
    ind = B.P['meta']['industry'].fillna('?').to_numpy(); codes, ii = np.unique(ind, return_inverse=True); K = len(codes)
    CO = cohorts(S)
    # 每日 L-165 持股（以持有期間 (i0, i1] 的收盤報酬計）
    T = len(d); hold = [None] * T; old_of = {}
    for (t, c, i0, i1) in CO:
        for i in range(i0 + 1, i1 + 1):
            if i < T: hold[i] = (c, t, i0)
    l165 = M263.load_l165(); D = l165.loc[:END].index
    s1 = pd.Series(np.asarray(B.get('BELOW200'), bool), index=d).loc[D]
    E = M263.episodes(l165.loc[:END])
    for e in E:
        e['a'], e['b'] = d.get_loc(e['peak']), d.get_loc(e['trough']); e['k'] = f"{e['peak']:%Y-%m}"
        bf = s1.loc[e['peak']:e['trough']].mean(); e['typ'] = '空頭型' if bf >= 0.5 else ('多頭中回檔' if bf < 0.2 else '混合')
    L = ['# M-266：2018、2022 兩段 L-165 比 T_ld 池多跌的來源（2005–2024）\n']
    L.append('L-165＝M-263 固定名單（每檔 1／max(n,10)、其餘現金、收盤日報酬、不含成本）；T_ld 池＝前一日成員日等權。產業為現行分類（觀察）。拆解為逐日相加（算術），與實際複利差距略有出入。\n')
    J = {}
    for e in E:
        if e['k'] not in FOCUS: continue
        a, b = e['a'], e['b']
        acc = dict(cash=0.0, alloc=0.0, sel=0.0, Lr=[], Tr=[], inT=0.0, outT=0.0, old=0.0, new=0.0, fsum=0.0, nd=0)
        betaL, betaT = [], []
        for i in range(a + 1, b + 1):
            h = hold[i]; mT = pool[i - 1] & np.isfinite(R[i]); rT = np.nanmean(R[i, mT]) if mT.any() else 0.0
            if h is None or len(h[0]) == 0:
                Lr = 0.0; f = 0.0; acc['cash'] += -rT; acc['Lr'].append(0.0); acc['Tr'].append(rT); acc['nd'] += 1; continue
            c, t, i0 = h; r = np.nan_to_num(R[i, c]); n = len(c); f = n / max(n, 10); wL = np.full(n, 1 / n)
            Linv = float(r.mean()); Lr = f * Linv
            # 產業
            gi = ii[c]; wLi = np.bincount(gi, weights=wL, minlength=K); rLi = np.bincount(gi, weights=r, minlength=K) / np.maximum(np.bincount(gi, minlength=K), 1)
            jT = np.nonzero(mT)[0]; gT = ii[jT]; cT = np.bincount(gT, minlength=K)
            wTi = cT / cT.sum(); rTi = np.where(cT > 0, np.bincount(gT, weights=R[i, jT], minlength=K) / np.maximum(cT, 1), rT)
            acc['alloc'] += f * float(((wLi - wTi) * (rTi - rT)).sum()); acc['sel'] += f * float((wLi * (rLi - rTi)).sum())
            acc['cash'] += (f - 1) * rT
            inT = pool[i - 1, c]; acc['inT'] += float((r * inT).sum() / max(n, 10)); acc['outT'] += float((r * ~inT).sum() / max(n, 10))
            if i0 <= a: acc['old'] += Lr
            else: acc['new'] += Lr
            acc['fsum'] += f; acc['nd'] += 1; acc['Lr'].append(Lr); acc['Tr'].append(rT)
            if i == a + 1 or i == i0 + 1:
                bt = beta_at(R, trr, i - 1); betaL.append(np.nanmean(bt[c])); betaT.append(np.nanmean(bt[pool[i - 1]]))
        cL = np.prod(1 + np.array(acc['Lr'])) - 1; cT_ = np.prod(1 + np.array(acc['Tr'])) - 1
        gap = sum(acc['Lr']) - sum(acc['Tr']); parts = {'現金': acc['cash'], '產業配置': acc['alloc'], '個股選擇': acc['sel']}
        top = max(parts, key=lambda k: abs(parts[k])); main_ = top if abs(parts[top]) >= 0.5 * abs(gap) and np.sign(parts[top]) == np.sign(gap) else '多重來源'
        J[e['k']] = main_
        L.append(f"## {e['k']} 段（{e['peak']:%Y-%m-%d} → {e['trough']:%Y-%m-%d}，{b - a} 個交易日，{e['typ']}）\n")
        L.append(f"- 固定名單 L-165 {cL:+.1%}（路徑平均 {e['depth']:+.1%}）；T_ld 池 {cT_:+.1%}；平均投入比例 {acc['fsum'] / acc['nd']:.0%}")
        L.append(f'- 逐日相加差距 {gap:+.1%} ＝ 現金 {acc["cash"]:+.1%} ＋ 產業配置 {acc["alloc"]:+.1%} ＋ 個股選擇 {acc["sel"]:+.1%}（相加 {acc["cash"] + acc["alloc"] + acc["sel"]:+.1%}）→ 主因 **{main_}**')
        L.append(f'- L-165 報酬來源：持股同時在 T_ld 池 {acc["inT"]:+.1%}、不在池 {acc["outT"]:+.1%}；前高前持有的舊名單 {acc["old"]:+.1%}、段中新名單 {acc["new"]:+.1%}（逐日相加）')
        L.append(f'- 平均 120 日 beta（每次換股時）：L-165 {np.nanmean(betaL):.2f}、T_ld 池 {np.nanmean(betaT):.2f}')
        # 產業權重與報酬（整段）
        wl = np.zeros(K); wt = np.zeros(K); nd = 0
        for i in range(a + 1, b + 1):
            h = hold[i]
            if h is None or len(h[0]) == 0: continue
            c = h[0]; wl += np.bincount(ii[c], minlength=K) / max(len(c), 10)
            jT = np.nonzero(pool[i - 1])[0]; wt += np.bincount(ii[jT], minlength=K) / max(len(jT), 1); nd += 1
        wl /= max(nd, 1); wt /= max(nd, 1)
        # 產業段內報酬（池內等權逐日複利）
        L.append('\n| 產業 | L-165 平均權重 | T_ld 池平均權重 | 差 |'); L.append('|---|---|---|---|')
        for k_ in np.argsort(-np.abs(wl - wt))[:8]:
            L.append(f'| {codes[k_]} | {wl[k_]:.0%} | {wt[k_]:.0%} | {wl[k_] - wt[k_]:+.0%} |')
        # 跌最多的持股
        rows = []
        for (t, c, i0, i1) in CO:
            lo, hi = max(i0, a), min(i1, b)
            if hi - lo < 3: continue
            Cf = S.Cf
            for j in c:
                if Cf[lo, j] > 0: rows.append((B.keys[j], ind[j], d[t], Cf[hi, j] / Cf[lo, j] - 1, (hi - lo), 1 / max(len(c), 10), i0 <= a, pool[lo, j]))
        X = pd.DataFrame(rows, columns=['code', 'ind', 't', 'ret', 'days', 'w', 'old', 'inT']); X['contrib'] = X.ret * X.w
        L.append(f'\n- 持股筆數 {len(X)}；下跌占比 {(X.ret < 0).mean():.0%}；舊名單筆數 {int(X.old.sum())}（平均 {X[X.old].ret.mean():+.1%}）、新名單 {int((~X.old).sum())}（平均 {X[~X.old].ret.mean():+.1%}）')
        L.append('\n貢獻最負的 10 筆（報酬 × 權重）：\n')
        L.append('| 代碼 | 產業 | 換股日 | 重疊期報酬 | 天數 | 貢獻 | 舊名單 | 在 T_ld 池 |'); L.append('|---|---|---|---|---|---|---|---|')
        for _, r in X.sort_values('contrib').head(10).iterrows():
            L.append(f'| {r.code} | {r.ind} | {r.t:%Y-%m-%d} | {r.ret:+.1%} | {r.days} | {r.contrib:+.2%} | {"是" if r.old else "否"} | {"是" if r.inT else "否"} |')
        L.append('')

    # 營收與貼高（前高日成員固定）
    L.append('## 營收創高 vs 貼高：前高日成員固定、等權、前高 → 谷底\n')
    L.append('| 段 | 類型 | T_ld 池內：R 成員 | 非 R | 差 | R 內：貼高（W%R<20） | 非貼高 | 差 | 檔數（R∩池／池；貼高／R） |'); L.append('|---|---|---|---|---|---|---|---|---|')
    rdi = np.array(S.rd)
    D1, D2 = {}, {}
    Cf = S.Cf
    for e in E:
        if e['typ'] != '空頭型' and e['k'] not in FOCUS: continue
        a, b = e['a'], e['b']; t = rdi[rdi <= a].max(); Rm = np.zeros(B.N, bool); Rm[S.R[t]] = True
        ok = Cf[a] > 0; ret = np.where(ok, Cf[b] / np.where(ok, Cf[a], 1) - 1, np.nan)
        P_ = pool[a] & ok; wr = S.W[a]
        m1, m0 = np.nanmean(ret[P_ & Rm]), np.nanmean(ret[P_ & ~Rm])
        hiw = Rm & ok & U[a] & (wr < 20); low = Rm & ok & U[a] & (wr >= 20)
        h1, h0 = np.nanmean(ret[hiw]), np.nanmean(ret[low])
        D1[e['k']] = m1 - m0; D2[e['k']] = h1 - h0
        L.append(f"| {e['k']} | {e['typ']} | {m1:+.1%} | {m0:+.1%} | {m1 - m0:+.1%} | {h1:+.1%} | {h0:+.1%} | {h1 - h0:+.1%} | {int((P_ & Rm).sum())}／{int(P_.sum())}；{int(hiw.sum())}／{int((Rm & ok & U[a]).sum())} |")
    bear = [e['k'] for e in E if e['typ'] == '空頭型']
    def jud(Dx):
        foc = all(np.isfinite(Dx[k]) and Dx[k] <= -0.05 for k in FOCUS)
        share = np.mean([Dx[k] < 0 for k in bear if np.isfinite(Dx[k])])
        return foc and share >= 0.7, share
    j1, s1_ = jud(D1); j2, s2_ = jud(D2)
    J['rev'] = '成立' if j1 else '不成立'; J['high'] = '成立' if j2 else '不成立'
    L.append(f'\n- 營收創高股空頭特別易跌：兩段差 {D1[FOCUS[0]]:+.1%}、{D1[FOCUS[1]]:+.1%}；空頭型負差比例 {s1_:.0%} → **{J["rev"]}**')
    L.append(f'- 貼高股空頭特別易跌：兩段差 {D2[FOCUS[0]]:+.1%}、{D2[FOCUS[1]]:+.1%}；空頭型負差比例 {s2_:.0%} → **{J["high"]}**')
    head = f"主因 2018：{J['2018-06']}、2022：{J['2021-12']}；營收創高易跌 {J['rev']}；貼高易跌 {J['high']}"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
