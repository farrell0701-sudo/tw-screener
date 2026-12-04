# M-403：T_ld 中段層的背離因子調查（奇數代碼 2010-02～2015-12）。描述性。
import sys
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
import M120, M127

H = 60; LO, HI = pd.Timestamp('2010-02-01'), pd.Timestamp('2015-12-31')


def nw(x, lag=3):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x); m = x.mean(); e = x - m; s = (e @ e) / n
    for L in range(1, lag + 1): s += 2 * (1 - L / (lag + 1)) * (e[L:] @ e[:-L]) / n
    return m, m / np.sqrt(s / n) if s > 0 else np.nan


def rsi(C, n=14):
    d = np.diff(C, axis=0, prepend=np.nan); up = np.where(d > 0, d, 0.0); dn = np.where(d < 0, -d, 0.0)
    au = pd.DataFrame(up).ewm(alpha=1 / n, adjust=False).mean().to_numpy(); ad = pd.DataFrame(dn).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    with np.errstate(all='ignore'): return 100 - 100 / (1 + au / ad)


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T = len(d); keys = np.asarray(B.keys).astype(str); sid = np.asarray(B.sid).astype(str)
    odd = np.array([s[-1].isdigit() and int(s[-1]) % 2 == 1 for s in sid])
    fs = full.FullSim(engine.load_spec('x_dh5'), B); U, OA = fs.U, fs.OA
    CA = np.asarray(B.get('CAff'), np.float64); TLD = np.asarray(B.get('TLD'), np.float64); ATR = np.asarray(B.get('ATR'), np.float64)
    AMT = np.nan_to_num(np.asarray(B.P['AMT'], np.float64))
    R = rsi(CA); dR = R - np.vstack([np.full((20, R.shape[1]), np.nan), R[:-20]])
    sg = np.sign(np.diff(CA, axis=0, prepend=np.nan)); obv = np.nancumsum(np.nan_to_num(sg) * AMT, axis=0)
    with np.errstate(all='ignore'):
        a20 = pd.DataFrame(AMT).rolling(20).sum().to_numpy()
        OBVD = (obv - np.vstack([np.full((20, obv.shape[1]), np.nan), obv[:-20]])) / a20 - (CA - np.vstack([np.full((20, CA.shape[1]), np.nan), CA[:-20]])) / (20 * ATR)
    E4 = __import__('M130').ext_factors(d)['E4 穩定成長']; E4.columns = E4.columns.astype(str)
    TD = M127.tdcc_factors(d); B3 = TD['B3 400 張以上 1 月變化']; B4 = TD['B4 散戶 1 月變化']
    for X in (B3, B4): X.columns = X.columns.astype(str)
    sidcols = pd.Series(np.arange(len(sid))).groupby(sid).apply(list).to_dict()
    def monthly_row(W, p, by_sid=False):
        out = np.full(len(keys), np.nan)
        if p not in W.index: return out
        r = W.loc[p]
        if by_sid:
            for s, v in r.dropna().items():
                for j in sidcols.get(s, []): out[j] = v
        else:
            ix = pd.Index(r.index).get_indexer(keys); ok = ix >= 0; out[ok] = r.to_numpy()[ix[ok]]
        return out
    RD = [i for i in sorted(fs.rd) if LO <= d[i] <= HI and i + H + 1 < T]
    names = ['E4 營收穩定成長', 'B3 400 張大戶增加', '−B4 散戶減少', 'RSI14', 'ΔRSI20', 'OBVD']
    recs = []
    for i in RD:
        p = d[i].to_period('M') - 1
        F = {names[0]: monthly_row(E4, p), names[1]: monthly_row(B3, p, True), names[2]: -monthly_row(B4, p, True),
             names[3]: R[i], names[4]: dR[i], names[5]: OBVD[i]}
        ent = OA[i + 1]; ex = OA[i + 1 + H].copy(); ex[~(ex > 0)] = CA[i + 1 + H][~(ex > 0)]
        with np.errstate(all='ignore'): fr = np.where(ent > 0, ex / ent - 1, np.nan)
        tl = TLD[i]; uu = U[i] & np.isfinite(tl); pct = pd.Series(tl[uu]).rank(pct=True).to_numpy(); tp = np.full(len(keys), np.nan); tp[np.nonzero(uu)[0]] = pct
        for layer, m in (('mid', uu & odd & (tp >= 0.3) & (tp <= 0.7) & np.isfinite(fr)), ('all', uu & odd & np.isfinite(fr))):
            js = np.nonzero(m)[0]
            if len(js) < 30: continue
            x = fr[js] - fr[js].mean(); p10, p90 = np.percentile(fr[js], [10, 90])
            recs.append(dict(i=i, layer=layer, js=js, x=x, lo=fr[js] < p10, hi=fr[js] > p90, F={k: v[js] for k, v in F.items()}, tl=tl[js]))
    L = ['# M-403：T_ld 中段層的背離因子調查（奇數代碼 2010-02～2015-12）\n', f'取樣 {len(RD)} 個月；60 日超額＝個股 − 同日同層平均。\n',
         '## 單因子\n| 因子 | 中段層 IC60 | 前−後 1/5（t） | 前 1/5 左尾 | 前 1/5 右尾 | 全 U 層 IC60 | 判定 |', '|' + '---|' * 7]
    keep = {}
    for nm in names:
        out = {}
        for layer in ('mid', 'all'):
            ics, spr, lt, rt = [], [], [], []
            for r in (x for x in recs if x['layer'] == layer):
                f = r['F'][nm]; ok = np.isfinite(f)
                if ok.sum() < 25: continue
                ics.append(pd.Series(f[ok]).corr(pd.Series(r['x'][ok]), method='spearman'))
                q = pd.Series(f[ok]).rank(pct=True).to_numpy(); top, bot = q > 0.8, q <= 0.2
                spr.append(r['x'][ok][top].mean() - r['x'][ok][bot].mean()); lt.append(r['lo'][ok][top].mean()); rt.append(r['hi'][ok][top].mean())
            out[layer] = (np.nanmean(ics), *nw(spr), np.nanmean(lt), np.nanmean(rt))
        ic, sp, t, lt, rt = out['mid']; ok = sp >= 0.015 and t >= 2 and lt <= 0.12; keep[nm] = ok
        L.append(f"| {nm} | {ic:+.3f} | {sp:+.2%}（{t:.1f}） | {lt:.1%} | {rt:.1%} | {out['all'][0]:+.3f} | {'入選' if ok else '—'} |")
    # 相關
    allf = names + ['T_ld']; C = np.zeros((len(allf), len(allf))); cnt = 0
    for r in (x for x in recs if x['layer'] == 'mid'):
        df = pd.DataFrame({**r['F'], 'T_ld': r['tl']}); c = df.corr(method='spearman').reindex(index=allf, columns=allf).to_numpy()
        if np.isfinite(c).all(): C += c; cnt += 1
    C /= max(cnt, 1); CM = pd.DataFrame(C, index=allf, columns=allf)
    L.append('\n## 因子間截面相關（中段層，取樣日平均 Spearman）\n| | ' + ' | '.join(allf) + ' |\n|' + '---|' * (len(allf) + 1))
    for a in allf: L.append(f'| {a} | ' + ' | '.join(f'{CM.loc[a, b]:+.2f}' for b in allf) + ' |')
    # 組合
    L.append('\n## 兩兩組合：雙前 1/3 交集（中段層）\n| 組合 | 事件數 | 60 日超額 | 左尾 | 右尾 | 相關 | 判定 |\n|---|---|---|---|---|---|---|')
    pairs_ok = []
    for a, b in combinations(names, 2):
        xs, lt, rt = [], [], []
        for r in (x for x in recs if x['layer'] == 'mid'):
            fa, fb = r['F'][a], r['F'][b]; ok = np.isfinite(fa) & np.isfinite(fb)
            if ok.sum() < 25: continue
            qa = pd.Series(fa[ok]).rank(pct=True).to_numpy(); qb = pd.Series(fb[ok]).rank(pct=True).to_numpy(); m = (qa > 2 / 3) & (qb > 2 / 3)
            xs += list(r['x'][ok][m]); lt += list(r['lo'][ok][m]); rt += list(r['hi'][ok][m])
        mx = np.mean(xs) if xs else np.nan; rho = CM.loc[a, b]; ok = mx >= 0.02 and len(xs) >= 200 and abs(rho) < 0.5
        if ok: pairs_ok.append(f'{a} × {b}')
        L.append(f'| {a} × {b} | {len(xs)} | {mx:+.2%} | {np.mean(lt):.1%} | {np.mean(rt):.1%} | {rho:+.2f} | {"入選" if ok else "—"} |')
    head = '單因子入選：' + ('、'.join(k for k, v in keep.items() if v) or '無') + '；組合入選：' + ('、'.join(pairs_ok) or '無')
    L.insert(1, f'**{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
