# M-489：T_ld 池、營收池的報酬與近高占比，四個序列的聯合規律。判準見 registry_M.md M-489。
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import M487
f = M487.pp; NB = 4000


def main():
    M487.main(); X, F, PO = M487.main.ctx, M487.main.full, M487.main.pools; d, idx, ex, Cf, mi = X['d'], X['idx'], X['ex'], X['Cf'], X['mi']; D = d[idx]; n = len(idx); per = {'2005–15': ex, '2016–24': ~ex}
    N = {'T': 'T_ld 池', 'R': '營收池'}; S, L, low, hi, dl, past, fut, wk = ({} for _ in range(8))
    ov = np.array([(PO[N['T']][t] & PO[N['R']][t]).sum() / max(min(PO[N['T']][t].sum(), PO[N['R']][t].sum()), 1) for t in idx])
    for k, p in N.items():
        c, z = F[p]['cnt'], F[p]['sz']; s = np.where(z >= 10, c / np.maximum(z, 1), 0.0); l = pd.Series(s).rolling(250, min_periods=200).rank(pct=True).to_numpy(); S[k], L[k] = s, l
        low[k] = (l[idx] <= .2) | (s[idx] <= np.quantile(s[idx][ex], .2)); hi[k] = (l[idx] >= .8) & ~low[k]; dl[k] = s[idx] - s[idx - 10]; fut[k] = F[p]['TG']['整體股池']
        M = PO[p]; bh = lambda a, b: np.nanmean(Cf[b, M[a]] / Cf[a, M[a]] - 1) if M[a].any() else 0.0         # a 日成員買進持有到 b
        past[k] = np.array([bh(t - 20, t) for t in idx]); W = np.arange(idx[0], idx[-1] + 1, 5); wk['r' + k] = np.array([bh(a, b) for a, b in zip(W[:-1], W[1:])]); wk['S' + k] = np.diff(s[W])
    mk = F[N['T']]['TG']['大盤']; both = (fut['T'] + fut['R']) / 2; TG = {'T_ld 池': fut['T'], '營收池': fut['R'], '大盤': mk}; rng = np.random.default_rng(9); nb = int(np.ceil(n / 60)); BI = [((rng.integers(0, n - 60, nb)[:, None] + np.arange(60)).ravel()[:n]) for _ in range(NB)]
    def dm(y): y = y.copy(); [y.__setitem__(v, y[v] - np.nanmean(y[v])) for v in per.values()]; return y
    seg = lambda k: 0 if not k.any() else 1 + int((np.diff(np.nonzero(k)[0]) > 20).sum())
    def cell(k, y, m):
        a = [np.nanmean(y[k & v]) if (k & v).sum() >= 60 else np.nan for v in per.values()]
        if not np.isfinite(a).all(): return a, (np.nan, np.nan), False
        z = [np.nanmean(y[i][k[i]]) for i in BI if k[i].any()]; q = 2.5 / m; c = np.nanpercentile(z, [q, 100 - q]); return a, c, a[0] * a[1] > 0 and min(map(abs, a)) >= .01 and c[0] * c[1] > 0
    out = ['# M-489：T_ld 池＋營收池，四個序列一起看\n', '@@', f'- 成員重疊（占較小的池）：2005–15 {ov[ex].mean():.0%}、2016–24 {ov[~ex].mean():.0%}；兩池狀態相同（都低／都中／都高）的日子 {np.mean((low["T"] & low["R"]) | (hi["T"] & hi["R"]) | (~low["T"] & ~hi["T"] & ~low["R"] & ~hi["R"])):.0%}']
    # A
    nm = {'ST': 'T_ld 近高占比變化', 'SR': '營收近高占比變化', 'rT': 'T_ld 池報酬', 'rR': '營收池報酬'}; we = np.asarray(d[W[:-1]] < M487.SPLIT); K = list(nm); r_ = lambda a, b, m: np.corrcoef(a[m], b[m])[0, 1]
    out += ['\n## A. 同一週的相關\n', pd.DataFrame([[f'{r_(wk[a], wk[b], we):.2f}／{r_(wk[a], wk[b], ~we):.2f}' for b in K] for a in K], [nm[k] for k in K], [nm[k] for k in K]).to_markdown()]
    rows, okA = [], []
    for a, b in itertools.product(K, K):
        for g in range(1, 5):
            x, y, m = wk[a][:-g], wk[b][g:], we[:-g]; r = np.corrcoef(x, y)[0, 1]; z = r * np.sqrt(len(x)); p = (r_(x, y, m), r_(x, y, ~m)); ok = abs(r) >= .10 and abs(z) >= 3.4 and p[0] * p[1] > 0; rows.append({'先': nm[a], '後': nm[b], '領先週數': g, '全期': r, 'z': z, '2005–15': p[0], '2016–24': p[1], '通過': '✓' if ok else ''}); okA += [rows[-1]] if ok else []
    A = pd.DataFrame(rows); A['k'] = A.全期.abs(); out += ['\n**領先關係最強的 10 個（共 64 個）**\n', A.nlargest(10, 'k').drop(columns='k').to_markdown(index=False, floatfmt='+.2f')]
    # B
    st = lambda k: np.where(low[k], 0, np.where(hi[k], 2, 1)); sT, sR = st('T'), st('R'); w = '低中高'; B, okB = [], []; Y = {k: dm(v) for k, v in TG.items()}
    for i, j in itertools.product(range(3), range(3)):
        k = (sT == i) & (sR == j); row = {'T_ld／營收': f'{w[i]}／{w[j]}', '天數': f'{(k & ex).sum()}／{(k & ~ex).sum()}', '段數': seg(k)}
        for t, y in Y.items(): a, c, ok = cell(k, y, 27); row[t] = f'{f(a[0])}／{f(a[1])}' + (' ✓' if ok else ''); okB += [f'{w[i]}／{w[j]} {t}'] if ok else []
        B.append(row)
    out += ['\n## B. 兩池水準九格：之後 20 日，減同期平均（點，2005–15／2016–24）\n', pd.DataFrame(B).to_markdown(index=False)]
    # C
    G = L['T'][idx] - L['R'][idx]; e = np.nanquantile(G[ex], [.2, .4, .6, .8]); q = np.searchsorted(e, G); C, okC = [], []
    for t, y in {'T_ld 池 − 營收池': fut['T'] - fut['R'], '兩池平均': both, '大盤': mk}.items():
        a = [np.nanmean(y[(q == 4) & v]) - np.nanmean(y[(q == 0) & v]) for v in per.values()]; z = [np.nanmean(y[i][q[i] == 4]) - np.nanmean(y[i][q[i] == 0]) for i in BI]; c = np.nanpercentile(z, [.85, 99.15]); ok = a[0] * a[1] > 0 and min(map(abs, a)) >= .01 and c[0] * c[1] > 0; okC += [t] if ok else []
        C.append({'目標': t} | {f'Q{i + 1}': '／'.join(f(np.nanmean(y[(q == i) & v])) for v in per.values()) for i in range(5)} | {'Q5−Q1': f'{f(a[0])}／{f(a[1])}', '區間': f'{f(c[0])}～{f(c[1])}', '通過': '✓' if ok else '✗'})
    out += ['\n## C. 分歧：T_ld 近高排名 − 營收近高排名（Q1＝營收較熱，Q5＝T_ld 較熱）\n', pd.DataFrame(C).to_markdown(index=False)]
    # D
    E, okD = [], []; y = dm(both); ar = lambda b: '↑' if b else '↓'
    for a, b, c_, e_ in itertools.product((1, 0), repeat=4):
        k = ((dl['T'] > 0) == a) & ((dl['R'] > 0) == b) & ((past['T'] > 0) == c_) & ((past['R'] > 0) == e_); v, c, ok = cell(k, y, 16); okD += [f'{ar(a)}{ar(b)}{ar(c_)}{ar(e_)}'] if ok else []
        E.append({'T_ld 近高': ar(a), '營收近高': ar(b), 'T_ld 報酬': ar(c_), '營收報酬': ar(e_), '天數': f'{(k & ex).sum()}／{(k & ~ex).sum()}', '段數': seg(k), '之後 20 日兩池': f'{f(v[0])}／{f(v[1])}', '區間': f'{f(c[0])}～{f(c[1])}', '通過': '✓' if ok else ''})
    out += ['\n## D. 四個方向組合：之後 20 日兩池平均，減同期平均\n', pd.DataFrame(E).to_markdown(index=False)]
    g = lambda x: '、'.join(x) if x else '無'
    out[1] = f'**通過：A 領先 {len(okA)} 個｜B 水準 {g(okB)}｜C 分歧 {g(okC)}｜D 方向 {g(okD)}**\n' + (('\n' + '\n'.join(f"- {o['先']} → {g_}週後 {o['後']}：r {o['全期']:+.2f}（{o['2005–15']:+.2f}／{o['2016–24']:+.2f}）" for o in okA for g_ in [o['領先週數']]) + '\n') if okA else '')
    main.S = dict(D=D, ex=ex, BI=BI, low=low, hi=hi, dl=dl, past=past, fut=fut, mk=mk, both=both, q=q, wk=wk, we=we)
    return dict(summary='\n'.join(out) + '\n', n_variants=0, headline=f'領先 {len(okA)}／64；九格 {len(okB)}／27；分歧 {len(okC)}／3；方向 {len(okD)}／16')


if __name__ == '__main__':
    print(main()['summary'])
