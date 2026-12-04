# M-410：X 選股內 MACD 頂背離（日 12/26/9；長 60/130/45），與營收連續 ≥ 4 月的關係。奇數 2005–15。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
from M403 import nw

VAR = [('日 MACD 12／26', 12, 26), ('長 MACD 60／130', 60, 130)]


def diverge(C, f, s, W=60, X=10):
    Cd = pd.DataFrame(C)
    dif = (Cd.ewm(span=f, adjust=False).mean() - Cd.ewm(span=s, adjust=False).mean()).to_numpy()
    T, N = C.shape; out = np.zeros((T, N), bool)
    return dif, out


def main(parity=1, HI='2015-12-31', tag='M-410'):
    B = Base(); d = pd.DatetimeIndex(B.dates); T = len(d); sid = np.asarray(B.sid).astype(str)
    par = np.array([s[-1].isdigit() and int(s[-1]) % 2 == parity for s in sid])
    fs = full.FullSim(engine.load_spec('x_dh5'), B); U, OA = fs.U, fs.OA
    CA = np.asarray(B.get('CAff'), np.float64); R4 = np.asarray(B.get('R4M'), np.float64); WR = np.asarray(B.get('WR50'), np.float64)
    Cd = pd.DataFrame(CA); DIF = {nm: (Cd.ewm(span=f, adjust=False).mean() - Cd.ewm(span=s, adjust=False).mean()).to_numpy() for nm, f, s in VAR}
    RDall = sorted(fs.rd); N = CA.shape[1]; pool = {}; streak = {}; prev = np.zeros(N, int)
    for i in RDall:
        ur = U[i] & np.isfinite(R4[i]); rp = np.full(N, np.nan); rp[ur] = pd.Series(R4[i][ur]).rank(pct=True).to_numpy()
        pool[i] = (rp > 0.9) & ur; prev = np.where(pool[i], prev + 1, 0); streak[i] = prev.copy()
    RD = [i for i in RDall if pd.Timestamp('2005-02-01') <= d[i] <= pd.Timestamp(HI) and i + 61 < T and i > 200]
    acc = {(v[0], g, h): [] for v in VAR for g in ('div', 'no') for h in (20, 60)}; tl = {(v[0], g, k): [] for v in VAR for g in ('div', 'no') for k in ('lo', 'hi')}
    frac = {v[0]: [] for v in VAR}; flags = {v[0]: [] for v in VAR}; stk = []; cross = {}
    for i in RD:
        xs = pool[i] & (WR[i] < 20) & par & (OA[i + 1] > 0); js = np.nonzero(xs)[0]
        if not len(js): continue
        X = {}; ok = U[i] & (OA[i + 1] > 0)
        for h in (20, 60):
            o = OA[i + 1 + h].copy(); bad = ~(o > 0); o[bad] = CA[i + 1 + h][bad]
            with np.errstate(all='ignore'): r = o / OA[i + 1] - 1
            m = ok & np.isfinite(r); X[h] = r - r[m].mean(); X[('p', h)] = np.percentile(r[m] - r[m].mean(), [10, 90])
        t = i - 1; win = slice(t - 60, t - 10 + 1)
        s4 = streak[i][js] >= 4; stk += list(s4)
        for nm, f, s in VAR:
            Cw = CA[win][:, js]; k = np.nanargmax(np.where(np.isfinite(Cw), Cw, -np.inf), axis=0); pk = Cw[k, np.arange(len(js))]
            dpk = DIF[nm][win][:, js][k, np.arange(len(js))]
            dv = (CA[t, js] >= pk) & (DIF[nm][t, js] < dpk); frac[nm].append(dv.mean()); flags[nm] += list(dv)
            for g, sel in (('div', dv), ('no', ~dv)):
                for h in (20, 60):
                    v = X[h][js[sel]]; v = v[np.isfinite(v)]; acc[(nm, g, h)].append(v.mean() if len(v) else np.nan)
                v = X[60][js[sel]]; v = v[np.isfinite(v)]
                if len(v): p10, p90 = X[('p', 60)]; tl[(nm, g, 'lo')].append((v < p10).mean()); tl[(nm, g, 'hi')].append((v > p90).mean())
            for a in (True, False):
                for b in (True, False):
                    v = X[60][js[(dv == a) & (s4 == b)]]; v = v[np.isfinite(v)]; cross.setdefault((nm, a, b), []).extend(v)
    L = [f'# {tag}：X 選股內 MACD 頂背離（{"奇數" if parity else "偶數"}代碼 2005-02～{HI[:7]}，{len(RD)} 個月；超額＝減同日 U 平均）\n',
         '| 版本 | 背離比例 | 背離 20 日 | 未背離 20 日 | 背離 60 日 | 未背離 60 日 | 差（60 日，t） | 左尾 背離／未 | 右尾 背離／未 | 提名 |', '|' + '---|' * 10]
    nom = []
    for nm, _, _ in VAR:
        a, b = np.array(acc[(nm, 'div', 60)]), np.array(acc[(nm, 'no', 60)]); ok = np.isfinite(a) & np.isfinite(b); dm, dt = nw(a[ok] - b[ok])
        fr = np.mean(frac[nm]); ld, ln = np.mean(tl[(nm, 'div', 'lo')]), np.mean(tl[(nm, 'no', 'lo')]); hd, hn = np.mean(tl[(nm, 'div', 'hi')]), np.mean(tl[(nm, 'no', 'hi')])
        ok_ = dm <= -0.015 and dt <= -2 and 0.1 <= fr <= 0.5 and ld > ln
        if ok_: nom.append(nm)
        L.append(f'| {nm} | {fr:.0%} | {np.nanmean(acc[(nm, "div", 20)]):+.2%} | {np.nanmean(acc[(nm, "no", 20)]):+.2%} | {np.nanmean(a):+.2%} | {np.nanmean(b):+.2%} | {dm:+.2%}（{dt:.1f}） | {ld:.1%}／{ln:.1%} | {hd:.1%}／{hn:.1%} | {"✓" if ok_ else "—"} |')
    stk = np.array(stk)
    L.append('\n## 與營收連續在池 ≥ 4 月的關係（奇數）\n| 版本 | phi 相關 | 連續 ≥ 4 的背離比例 | 連續 1～3 的背離比例 |\n|---|---|---|---|')
    for nm, _, _ in VAR:
        fl = np.array(flags[nm]); phi = np.corrcoef(fl.astype(float), stk.astype(float))[0, 1]
        L.append(f'| {nm} | {phi:+.2f} | {fl[stk].mean():.0%} | {fl[~stk].mean():.0%} |')
    L.append('\n## 2×2 交叉：60 日超額（筆數）\n| 版本 | 背離 × 連續 ≥ 4 | 背離 × 1～3 | 未背離 × 連續 ≥ 4 | 未背離 × 1～3 |\n|---|---|---|---|---|')
    for nm, _, _ in VAR:
        c = [cross.get((nm, a, b), []) for a, b in ((True, True), (True, False), (False, True), (False, False))]
        L.append(f'| {nm} | ' + ' | '.join(f'{np.mean(v):+.2%}（{len(v):,}）' if len(v) else '—' for v in c) + ' |')
    head = ('提名：' + '、'.join(nom)) if nom else '兩個版本都不提名'
    L.insert(1, f'**{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
