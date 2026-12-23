# L-309B：X1 改良版（L-309 主版本，鎖定）2025-01-02～2026-11-13 一致性檢查，只跑一次。判準見 registry_L.md L-309B。
import sys, types, io, contextlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import L309
from L309 import Sim, Acc, engine, setup, score, weak

H0, H1, G0 = '2025-01-02', '2026-11-13', '2026-06-01'; SEEDS = (1000, 2000, 3000); NP = 100
VAR = {'現行': None, '改良': (.5, .025), '只剔弱': (.5, 1e9), '只波動': (-1., .025)}; SIM = {}


def one(a):
    v, sb, p = a; s = SIM['s']; s.par, s.rule, s.MINN = None, VAR[v], 10
    i0 = int(s.dates.searchsorted(pd.Timestamp(H0))); T = int(s.dates.searchsorted(pd.Timestamp(H1), side='right')); s0 = i0 + p % 20
    A = Acc(s, 1.0, s.SKIP, np.random.default_rng(sb + p)); r = np.zeros(T); q = []
    for i in range(s0, T):
        r[i] = A.step(i, s0)
        if i - 1 in s.RD and A.target: w = A.target[2]; q.append((len(w), w.sum(), w.max() if len(w) else 0))
    return r[i0:T], np.mean(q, 0)


def met(r):
    n = np.concatenate([[1], np.cumprod(1 + r)]); d = (n / np.maximum.accumulate(n) - 1).min(); a = n[-1] ** (252 / len(r)) - 1; return a, d, a / -d, r.mean() / r.std() * 252 ** .5


def main():
    d, B, X0, dt, SUR, wb = setup(); s = Sim(engine.load_spec('x_dh5'), B); s.dt, s.SUR, s.LC = dt, SUR, {}; s.parity = np.asarray(d.parity)
    with contextlib.redirect_stdout(io.StringIO()): s.ATR, AM = np.asarray(wb.f('atrp', n=20).a), np.asarray(wb.f('amt', n=20).a)
    SIM['s'] = s; TE = int(dt.searchsorted(pd.Timestamp(H1), side='right'))   # 之後的資料一律不讀
    assert np.allclose(X0.path(3, 1000, start=H0, end=H1)[0].to_numpy(), one(('現行', 1000, 3))[0]), '現行版與原引擎不同'
    J = [(v, sb, p) for v in VAR for sb in SEEDS for p in range(NP)]
    sys.modules.setdefault(__name__, types.ModuleType(__name__)).one = one
    with Pool(2) as po: R = dict(zip(J, po.imap(one, J, chunksize=10)))
    i0 = int(dt.searchsorted(pd.Timestamp(H0))); ds = dt[i0:TE]; per = ds.to_period('M'); up = per.unique(); tr = np.asarray(B.get('TAIEX_TR_RET'))[i0:i0 + len(ds)]
    PP = lambda v, sbs=SEEDS: np.array([R[v, sb, p][0] for sb in sbs for p in range(NP)]); med = lambda P: np.median([met(r) for r in P], 0); mon = lambda P: np.array([[np.prod(1 + r[per == m]) - 1 for m in up] for r in np.atleast_2d(P)])
    M = {v: med(PP(v)) for v in VAR}; MO = {v: mon(PP(v)) for v in VAR}; w2 = {v: np.median(np.sort(MO[v], 1)[:, :2].mean(1)) for v in VAR}; dC = M['改良'][2] - M['現行'][2]; ok = dC > -.05; T_ = met(tr)
    out = [f'# L-309B：X1 改良版 2025-01-02～2026-11-13 一致性檢查（只看一次）\n\n**{"沒有警訊，維持候選（不算證據）" if ok else "警訊 → 擱置"}**：ΔCalmar {dC:+.2f}（界線 −0.05）\n', '## 全部代碼（300 路徑中位）', '| 版本 | 年化 | 最大回撤 | Calmar | 夏普 | 最差 2 個月平均 | 檔數／曝險／最大單檔 | Calmar 三組種子 |', '|' + '---|' * 8]
    for v in VAR: q = np.mean([R[v, sb, p][1] for sb in SEEDS for p in range(NP)], 0); out.append(f'| {v} | {M[v][0]:+.1%} | {M[v][1]:.1%} | {M[v][2]:.2f} | {M[v][3]:.2f} | {w2[v]:.1%} | {q[0]:.1f}／{q[1]:.0%}／{q[2]:.1%} | ' + '／'.join(f'{med(PP(v, (sb,)))[2]:.2f}' for sb in SEEDS) + ' |')
    out.append(f'| 報酬指數 | {T_[0]:+.1%} | {T_[1]:.1%} | {T_[2]:.2f} | {T_[3]:.2f} | {np.sort(mon(tr)[0])[:2].mean():.1%} | – | – |\n\n對照 L-182（E1 引擎）現行版 Calmar 1.94：本次 {M["現行"][2]:.2f}')
    A = {v: MO[v].mean(0) for v in VAR}; best = np.argsort(A['現行'])[-2:]; keep = ~np.isin(per, up[best]); f = np.log1p(A['改良']) - np.log1p(A['現行']); rng = np.random.default_rng(0); n = len(f); bs = [np.mean(np.concatenate([f[np.arange(k, k + 3) % n] for k in rng.integers(0, n, n // 3 + 1)])[:n]) for _ in range(5000)]
    k2 = {v: med(PP(v)[:, keep]) for v in VAR}; out += ['\n## 拆解（不影響判定）', f'- 每月差（改良 − 現行，對數）平均 {f.mean():+.2%}（3 個月區塊抽樣 95% {np.percentile(bs, 2.5):+.2%}～{np.percentile(bs, 97.5):+.2%}；>0 的機率 {np.mean(np.array(bs) > 0):.2f}）；勝 {int((f > 0).sum())}／{n} 個月', f'- 去掉現行版最好 2 個月（{"、".join(map(str, up[best]))}）：' + '；'.join(f'{v} {k2[v][0]:+.1%}／{k2[v][1]:.1%}／{k2[v][2]:.2f}' for v in VAR)]
    g = np.asarray(ds >= pd.Timestamp(G0)); out.append(f'- {G0}～{H1}（累計報酬／期內最大回撤，路徑中位）：' + '；'.join('{} {:+.1%}／{:.1%}'.format(v, np.median(np.prod(1 + PP(v)[:, g], 1) - 1), np.median([met(r)[1] for r in PP(v)[:, g]])) for v in VAR) + f'；報酬指數 {np.prod(1 + tr[g]) - 1:+.1%}／{met(tr[g])[1]:.1%}')
    O = np.asarray(d.O); rd = [t for t in X0.rd if pd.Timestamp(H0) <= dt[t] <= pd.Timestamp(H1)]; Z = []; CP = {0: [], 1: []}
    for t, u in zip(rd, rd[1:] + [None]):
        c = X0.lists(t); wk = weak(*score(X0, dt, SUR, t, c)); at = s.ATR[t, c]; c1 = c[~wk]; s.rule = VAR['改良']; w1 = s.wt(t, c1)
        CP[0] += list(1 / max(len(c), 10) * 3e6 / AM[t, c]); CP[1] += list(w1 * 3e6 / AM[t, c1])
        if u is None or u + 1 >= TE: continue
        x = O[t + 1, c]; r = np.where(np.isfinite(O[u + 1, c]), O[u + 1, c], X0.Cf[u, c]) / x - 1; z = np.isfinite(r); hi = at > np.nanmedian(at); m_ = lambda k: r[k & z].mean() if (k & z).any() else np.nan
        Z.append(dict(換股日=str(dt[t].date()), 檔數=len(c), 剔除=int(wk.sum()), 名單ATR=np.nanmedian(at), 剔除者=m_(wk), 保留者=m_(~wk), 高波動半=m_(hi), 低波動半=m_(~hi)))
    Z = pd.DataFrame(Z); e, h = (Z.保留者 - Z.剔除者).dropna(), (Z.高波動半 - Z.低波動半).dropna(); se = lambda x: x.std(ddof=1) / len(x) ** .5
    out += [f'- 保留者 − 剔除者（到下次換股、開盤對開盤，各期平均）{e.mean():+.2%}（標準誤 {se(e):.2%}；{int((e > 0).sum())}／{len(e)} 期為正）', f'- 名單內高波動一半 − 低波動一半 {h.mean():+.2%}（標準誤 {se(h):.2%}；{int((h > 0).sum())}／{len(h)} 期為正）；名單 ATR 中位平均 {Z.名單ATR.mean():.2%}', f'- 容量（300 萬、目標金額 ÷ 20 日均額 第 99 百分位）：現行 {np.nanpercentile(CP[0], 99):.1%}、改良 {np.nanpercentile(CP[1], 99):.1%}']
    out += ['\n## 逐月 %（路徑平均）', pd.DataFrame({**{v: A[v] * 100 for v in VAR}, '改良−現行': (A['改良'] - A['現行']) * 100, '報酬指數': mon(tr)[0] * 100}, index=up.astype(str)).round(1).to_markdown(), '\n## 各期名單（到下次換股，%）', Z.assign(**{k: (Z[k] * 100).round(1) for k in ('名單ATR', '剔除者', '保留者', '高波動半', '低波動半')}).to_markdown(index=False)]
    return dict(summary='\n'.join(out) + '\n', n_variants=2, headline=f'{"沒有警訊、維持候選" if ok else "警訊、擱置"}：ΔCalmar {dC:+.2f}（{M["現行"][2]:.2f}→{M["改良"][2]:.2f}）')


if __name__ == '__main__': print(main()['summary'])
