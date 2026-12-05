# M-468／M-468B：T_ld 強勢池內的壓力區突破事件（SR-Breakout Pro 核心規則的日線翻譯）。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M416 import setup
from M403 import nw
from M469 import adj_ohlc


def weekly_bias(d, H, L, C):
    wk = pd.DatetimeIndex(d).to_period('W-FRI'); keys = np.unique(wk); idx = np.searchsorted(keys, wk)
    nW, N = len(keys), H.shape[1]
    Hw = np.full((nW, N), np.nan); Lw = np.full((nW, N), np.nan); Cw = np.full((nW, N), np.nan)
    for k in range(nW):
        s = idx == k
        with np.errstate(all='ignore'):
            Hw[k] = np.nanmax(H[s], axis=0); Lw[k] = np.nanmin(L[s], axis=0)
        cs = pd.DataFrame(C[s]).ffill().to_numpy()[-1]; Cw[k] = cs
    lp = lpp = lq = lqq = np.full(N, np.nan); bias = np.zeros(N); out = np.zeros((nW, N))
    lp = lp.copy(); lpp = lpp.copy(); lq = lq.copy(); lqq = lqq.copy()
    for k in range(nW):
        c = k - 2
        if c >= 8:
            win = Hw[c - 8:c + 3]; wl = Lw[c - 8:c + 3]
            with np.errstate(all='ignore'):
                isph = Hw[c] >= np.nanmax(win, axis=0); ispl = Lw[c] <= np.nanmin(wl, axis=0)
            isph &= np.isfinite(Hw[c]); ispl &= np.isfinite(Lw[c])
            lpp = np.where(isph, lp, lpp); lp = np.where(isph, Hw[c], lp); lqq = np.where(ispl, lq, lqq); lq = np.where(ispl, Lw[c], lq)
        with np.errstate(invalid='ignore'):
            full = np.isfinite(lp) & np.isfinite(lpp) & np.isfinite(lq) & np.isfinite(lqq)
            b = np.where(full & (lp > lpp) & (lq > lqq), 1, np.where(full & (lp < lpp) & (lq < lqq), -1,
                np.where(Cw[k] > lp, 1, np.where(Cw[k] < lq, -1, bias))))
        bias = b; out[k] = b
    prev = np.vstack([np.zeros((1, N)), out[:-1]])          # 用上一個已完成的週
    return prev[idx]


def events(B, d):
    O, H, L, C, tr, atr, V = adj_ohlc(B)
    vol = np.asarray(B.P['V'], np.float64); vol = np.where(V, vol, np.nan); vma = pd.DataFrame(vol).rolling(20, min_periods=20).mean().to_numpy()
    WB = weekly_bias(d, H, L, C)
    T, N = C.shape; Cf = pd.DataFrame(C).ffill().to_numpy()
    nbreak = np.zeros((T, N), int); mintop = np.full((T, N), np.inf)
    for j in range(N):
        h = H[:, j]; c = Cf[:, j]; lo = L[:, j]; a = atr[:, j]
        hh = np.where(np.isfinite(h), h, -np.inf)
        roll = pd.Series(hh).rolling(11, center=False).max().to_numpy()      # 視窗 [t-8, t+2] 的最大值在 t+2 才知道
        for t0 in np.nonzero(np.isfinite(h[8:T - 2]) & (h[8:T - 2] >= roll[10:T]) )[0] + 8:
            cfm = t0 + 2
            if not np.isfinite(a[cfm]): continue
            top = h[t0] + 0.20 * a[cfm]; bot = h[t0] - 0.20 * a[cfm]
            if c[cfm] > top: continue                                       # 確認時已穿過＝翻轉，不發訊號
            seg_c = c[cfm + 1:]; seg_h = h[cfm + 1:]; seg_l = lo[cfm + 1:]
            br = np.nonzero(seg_c > top)[0]
            end = br[0] if len(br) else len(seg_c) - 1
            touch = np.nonzero((seg_h[:end + 1] >= bot) & (seg_l[:end + 1] <= top))[0]
            pts = np.concatenate([[-1], touch]); gapmax = np.diff(np.concatenate([pts, [end]])).max() if len(pts) else end + 1
            if len(br) and gapmax <= 140:
                k = cfm + 1 + end; nbreak[k, j] += 1; mintop[k, j] = min(mintop[k, j], top)
    with np.errstate(all='ignore'):
        top_used = None
        body = (C - O); bodyout_ok = body > 0
        pc = np.vstack([np.full((1, N), np.nan), Cf[:-1]])
    return dict(O=O, H=H, L=L, C=C, tr=tr, atr=atr, vol=vol, vma=vma, WB=WB, nb=nbreak, top=mintop)


def main(parity=1, HI='2015-12-31', tag='M-468', eras=None):
    B, d, fs = setup(); T = len(d); sid = np.asarray(B.sid).astype(str); U, OA = fs.U, fs.OA
    par = np.array([s[-1].isdigit() and int(s[-1]) % 2 == parity for s in sid]); CA = np.asarray(B.get('CAff'), np.float64)
    POOL = np.asarray(B.get('pool'), bool)
    cache = LAB / 'cache' / 'M468' / 'ev2.npz'
    if cache.exists(): E = dict(np.load(cache))
    else:
        E = events(B, d); cache.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(cache, **{k: v for k, v in E.items()})
    O, H, L, C, tr, atr, vol, vma, WB, nb, TOP = (E[k] for k in ('O', 'H', 'L', 'C', 'tr', 'atr', 'vol', 'vma', 'WB', 'nb', 'top'))
    with np.errstate(all='ignore'):
        rng = np.maximum(H - L, 1e-9); clv = (C - L) / rng; volr = vol / vma
        g1 = (C > O) & (((C - O) - np.maximum(0, 0)) > 0)            # 收紅；實體突破比例需用壓力價，近似：收盤−開盤中至少 32% 在昨收之上
        pcl = pd.DataFrame(C).ffill().shift(1).to_numpy()
        g1 = (C > O) & ((C - np.maximum(O, TOP)) / np.maximum(C - O, 1e-9) >= 0.32)
        g2 = tr >= 1.02 * atr; g3 = ~(vol > 0) | (volr >= 1.10); g4 = WB >= 0
        strength = (35 * np.minimum(1, tr / atr / 2) + 30 * clv + 20 * np.minimum(1, volr / 2.5) + 15 * np.where(nb > 1, 0.4, 0)) / 100 * 100
    EV1 = (nb > 0) & g1 & g2 & g3 & g4; EV2 = EV1 & (strength >= 38)
    rows = []
    for t in range(260, T - 61):
        if not (pd.Timestamp('2005-02-01') <= d[t] <= pd.Timestamp(HI)): continue
        pm = POOL[t] & par & (OA[t + 1] > 0)
        if pm.sum() < 10: continue
        rec = dict(t=d[t])
        for h in (20, 60):
            o = OA[t + 1 + h].copy(); bad = ~(o > 0); o[bad] = CA[t + 1 + h][bad]
            with np.errstate(all='ignore'): r = o / OA[t + 1] - 1
            ok = U[t] & (OA[t + 1] > 0) & np.isfinite(r); x = r - r[ok].mean()
            if h == 20: p10, p90 = np.percentile(x[ok], [10, 90])
            for g, m in (('pool', pm), ('e1', pm & EV1[t]), ('e2', pm & EV2[t])):
                v = x[m & np.isfinite(x)]; rec[f'{g}{h}'] = v.sum(); rec[f'{g}n{h}'] = len(v)
                if h == 20: rec[f'{g}L'] = (v < p10).sum(); rec[f'{g}R'] = (v > p90).sum()
        rows.append(rec)
    D = pd.DataFrame(rows).set_index('t'); M = D.resample('ME').sum()
    L_ = [f'# {tag}：強勢池內壓力區突破事件（{"奇數" if parity else "偶數"}代碼 2005-02～{HI[:7]}；超額＝減同日 U 平均；事件日每天計）\n',
          '| 組 | 事件數 | 每月平均 | 20 日超額 | 60 日超額 | 20 日左尾 | 20 日右尾 | − 強勢池 20 日（t） | − 強勢池 60 日 | 提名 |', '|' + '---|' * 10]
    nom = []
    for g, nm in (('pool', '強勢池全體（對照）'), ('e1', '突破：四道閘門'), ('e2', '突破：四道閘門＋強度 ≥ 38')):
        n20 = M[f'{g}n20']; a20 = M[f'{g}20'] / n20; a60 = M[f'{g}60'] / M[f'{g}n60']; p20 = M['pool20'] / M['pooln20']; p60 = M['pool60'] / M['pooln60']
        tot20 = D[f'{g}20'].sum() / D[f'{g}n20'].sum(); tot60 = D[f'{g}60'].sum() / D[f'{g}n60'].sum()
        lt = D[f'{g}L'].sum() / D[f'{g}n20'].sum(); rt = D[f'{g}R'].sum() / D[f'{g}n20'].sum(); plt = D['poolL'].sum() / D['pooln20'].sum()
        if g == 'pool': L_.append(f'| {nm} | {int(D.pooln20.sum()):,} | {n20.mean():.0f} | {tot20:+.2%} | {tot60:+.2%} | {lt:.1%} | {rt:.1%} | | | |'); continue
        dm, dt = nw((a20 - p20).dropna()); dm6, _ = nw((a60 - p60).dropna())
        ok = dm >= 0.01 and dt >= 2 and lt - plt <= 0.01 and n20.mean() >= 10
        if ok: nom.append(nm)
        L_.append(f'| {nm} | {int(D[f"{g}n20"].sum()):,} | {n20.mean():.0f} | {tot20:+.2%} | {tot60:+.2%} | {lt:.1%} | {rt:.1%} | {dm:+.2%}（{dt:.1f}） | {dm6:+.2%} | {"✓" if ok else "—"} |')
    if eras:
        L_.append('\n分期（事件 − 強勢池，20 日）：')
        for g in ('e1', 'e2'):
            a20 = M[f'{g}20'] / M[f'{g}n20']; p20 = M['pool20'] / M['pooln20']; dd = (a20 - p20).dropna(); parts = []
            for nm_, a, b in eras:
                s_ = dd[(dd.index >= pd.Timestamp(a)) & (dd.index <= pd.Timestamp(b))]; mm, tt = nw(s_); parts.append(f'{nm_} {mm:+.2%}（t {tt:.1f}）')
                if mm <= 0 and g == 'e1': nom = [x for x in nom if '強度' in x]
                if mm <= 0 and g == 'e2': nom = [x for x in nom if '強度' not in x]
            L_.append(f'- {g}：' + '、'.join(parts))
    head = ('提名：' + '、'.join(nom)) if nom else '兩個變體都不提名'
    if tag.endswith('B'): head = head.replace('提名', '確認通過').replace('兩個變體都不提名', '確認不通過')
    L_.insert(1, f'**{head}**\n')
    L_.append('\n執行備註：未實作指標的「同側相近壓力合併」與「最多 12 個壓力」上限；同日突破多個壓力時，實體突破比例用其中最低的壓力上緣。（首次執行誤以前一日收盤近似壓力價，已改回登記定義並重跑，判準不變。）')
    return dict(summary='\n'.join(L_) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
