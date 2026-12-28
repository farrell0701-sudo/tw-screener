"""O-208：X1 訊號中報酬前 25% 者，訊號前 60 日～後 60 日的 K 線結構——歸因與觀察（使用者 2026-12-29 指定）
【執行前覆盤，寫於看任何結果之前】
查舊：M-276／M-277（X1 名單內 45 個技術特徵 AUC 0.47～0.53，分不出強弱、只分出波動）、M-278（使用者看圖盲測 40 題，沒有挑出來、甚至略反向）、M-279／M-280（週線壓力，確認失敗）、O-140（營收池新訊號：前 20 日型態不能預告後 40 日）、O-113（報酬五組：輸家與贏家長得很像）。
  這次沒做過的：①多根 K 棒的結構（重疊、平台、擺動次數、收縮、量價）②前 60＋後 60 日一起看 ③贏家漲的過程拆解。
最大陷阱：「前 25%」是用事後報酬挑的 → 訊號後的圖一定漂亮，任何股池都一樣。所以每個結論都要有：①後 25%（輸家）②中間 50% ③對照股（同一天、同樣貼高、波動相近、但營收沒創高）自己的前 25%。
樣本：X1 主候選名單（x_dh5），奇數代碼，2005-01～訊號後 60 日 ≤ 2024-11-24；同一檔 60 個交易日內只取第一次；隔日漲停買不到者剔除。
報酬：隔日開盤買 → 第 60 個交易日收盤（還原、未扣成本）；全部訊號合併排序分 前 25%／中 50%／後 25%。穩健：改用「減同日股池」的報酬、在同一年內分組。
訊號前特徵 32 個（事前列完，見 feat）：全部只用訊號日收盤以前的 K 棒。兩個問題分開：方向＝前 25% vs 後 25% 的 AUC（0.5＝分不出）；幅度＝前後兩端 vs 中間的 AUC（只是波動大）。
【「結構有用」標準】方向 AUC 偏離 0.5 ≥0.05、年區塊 95% 不含 0.5、2005–15 與 2016–24 同向、改用同年＋超額分組仍同向且偏離 ≥0.03、波動三等分內都同向。32 個特徵中運氣約會有 1～2 個 95% 不含 0.5。
全部一起用：特徵丟進模型（邏輯迴歸、梯度提升樹），一次留一年當考題 → 跨年 AUC。
前 60 日型態：走勢 ÷ 波動後 k-means 5 型（中心只用 2005–15 估）→ 各型的前 25%／後 25% 比例。
本項是觀察，不提名、不改 X1（L-186 期間不改規則）。
事前預期：過標準 0～2 個；跨年 AUC（前 vs 後）0.50～0.56；贏家與輸家的訊號前平均 K 線幾乎重疊；贏家漲幅集中在少數幾天；約三分之一贏家買進後先跌超過 5%；對照股的贏家後段圖形一樣漂亮。"""
import sys, io, contextlib, pickle
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
from M494 import setup
d, B, X, dt, SUR, wb = setup(); END = int(dt.searchsorted(pd.Timestamp('2024-11-24'), side='right')) - 1; odd = np.asarray(d.parity) == 1
O, H, L, C, AM = (np.asarray(getattr(d, k)) for k in ('O', 'H', 'L', 'C', 'AMT')); Cf = np.asarray(X.Cf, float); LUL = np.asarray(d.LUL, bool); U = np.asarray(B.get('U'), bool); R4 = np.asarray(B.get('R4M')); DH = np.asarray(B.get('DHC250')); PN = LAB / 'cache/panel'; LU_ = np.load(PN / 'LIMU.npy', mmap_mode='r'); rawC = np.load(PN / 'C.npy', mmap_mode='r'); LD_ = np.load(PN / 'LIMD.npy', mmap_mode='r')
with contextlib.redirect_stdout(io.StringIO()): AT = np.asarray(wb.f('atrp', n=20).a)
def bars(t, j, n):                                                    # 該股自己的交易日，跳過沒交易的日子
    i = np.nonzero(np.isfinite(C[max(0, t - n - 60):t + 1, j]) & np.isfinite(H[max(0, t - n - 60):t + 1, j]))[0] + max(0, t - n - 60); return i[-n:]
def feat(t, j):
    ix = bars(t, j, 121)
    if len(ix) < 121 or ix[-1] != t: return None
    o, h, l, c, v = (a[ix, j].astype(float) for a in (O, H, L, C, AM)); pc = c[:-1]; o, h, l, c, v = o[1:], h[1:], l[1:], c[1:], v[1:]; tr = np.maximum(h, pc) - np.minimum(l, pc); trp = tr / pc; O_, H_, L_, C_, V_, P_, T_ = (z[-60:] for z in (o, h, l, c, v, pc, trp)); a20, a60 = trp[-20:].mean(), T_.mean()
    if not a20 > .002: return None
    lr = np.log(C_ / P_); lc = np.r_[0, np.cumsum(lr)]; x = np.arange(61); b = np.polyfit(x, lc, 1); r2 = 1 - ((lc - np.polyval(b, x)) ** 2).sum() / max(((lc - lc.mean()) ** 2).sum(), 1e-12); rng = np.maximum(H_ - L_, 1e-9); f = {}
    f['60日漲幅÷ATR'] = lc[-1] / a60; f['前40日漲幅÷ATR'] = lc[40] / a60; f['近20日漲幅÷ATR'] = (lc[-1] - lc[40]) / a60; f['近5日漲幅÷ATR'] = (lc[-1] - lc[55]) / a60; f['走勢效率'] = abs(lc[-1]) / max(np.abs(lr).sum(), 1e-9); f['直線度R²'] = r2; f['最低點距今日數'] = 59 - int(L_.argmin()); f['最大回檔÷ATR'] = (np.maximum.accumulate(lc) - lc).max() / a60
    # 擺動次數：反轉 ≥3 倍 ATR 才算一段
    piv, dr, n = lc[0], 0, 0; hi = lo = lc[0]
    for z in lc[1:]:
        hi, lo = max(hi, z), min(lo, z)
        if dr >= 0 and hi - z >= 3 * a60: dr = -1; n += 1; lo = hi = z
        elif dr <= 0 and z - lo >= 3 * a60: dr = 1; n += 1; lo = hi = z
    f['擺動次數'] = n
    best = (0, 0); s = 0                                              # 最長平台：區間高低差 ≤4 倍 ATR
    for e in range(60):
        while s <= e and H_[s:e + 1].max() - L_[s:e + 1].min() > 4 * a60 * C_[e]: s += 1
        if e + 1 - s >= best[0]: best = (e + 1 - s, 59 - e)
    f['最長平台日數'] = best[0]; f['平台結束距今日數'] = best[1]; f['近20日區間÷ATR'] = (H_[-20:].max() / L_[-20:].min() - 1) / a60; f['振幅收縮(近10÷前50)'] = T_[-10:].mean() / T_[:50].mean()
    ov = np.maximum(0, np.minimum(H_[1:], H_[:-1]) - np.maximum(L_[1:], L_[:-1])) / np.maximum(np.maximum(H_[1:], H_[:-1]) - np.minimum(L_[1:], L_[:-1]), 1e-9); f['K棒重疊率60日'] = ov.mean(); f['重疊率變化(近10−前)'] = ov[-10:].mean() - ov[:-10].mean()
    r1, r2_ = (L_[:40].min(), H_[:40].max()), (L_[40:].min(), H_[40:].max()); f['前40與近20日區間重疊'] = max(0, min(r1[1], r2_[1]) - max(r1[0], r2_[0])) / (max(r1[1], r2_[1]) - min(r1[0], r2_[0])); q = (L_[-21:-1].min(), H_[-21:-1].max()); f['訊號K與前20日區間重疊'] = max(0, min(q[1], H_[-1]) - max(q[0], L_[-1])) / rng[-1]
    bd = (C_ - O_) / P_; f['紅K比例'] = (C_ > O_).mean(); f['大紅K次數'] = (bd >= 1.5 * a60).sum(); f['大黑K次數'] = (bd <= -1.5 * a60).sum(); i6 = ix[1:][-60:]; f['漲停次數'] = (np.asarray(rawC[i6, j]) >= np.asarray(LU_[i6, j]) - 1e-6).sum(); f['收盤位置平均'] = ((C_ - L_) / rng)[H_ > L_].mean() if (H_ > L_).any() else .5; f['上影線占比'] = ((H_ - np.maximum(O_, C_)) / rng)[H_ > L_].mean(); f['下影線占比'] = ((np.minimum(O_, C_) - L_) / rng)[H_ > L_].mean()
    ph, pl = h[-61:-1], l[-61:-1]; f['跳空上漲缺口數'] = (L_ > ph).sum(); f['隔夜漲幅占比÷ATR'] = np.log(O_ / P_).sum() / a60; f['訊號K實體÷ATR'] = bd[-1] / a60
    f['量能放大(近20÷前40)'] = np.log(V_[-20:].mean() / max(V_[:40].mean(), 1)); f['紅K量÷黑K量'] = np.log((V_[C_ > O_].mean() if (C_ > O_).any() else 1) / max(V_[C_ < O_].mean() if (C_ < O_).any() else 1, 1)); f['訊號日量比'] = np.log(max(V_[-1], 1) / V_[-20:].mean()); f['量價相關'] = np.corrcoef(lr, np.log(np.maximum(V_, 1)))[0, 1]; f['ATR%'] = a20 * 100
    return f, lc - lc[-1], np.stack([O_, H_, L_, C_], 1) / C_[-1] * 100, V_ / V_[:40].mean(), a20
def post(t, j):
    i = np.arange(t + 1, t + 61); c = Cf[i, j]; o, h, l = (np.where(np.isfinite(a[i, j]), a[i, j], c) for a in (O, H, L)); c0 = C[t, j]; v = np.nan_to_num(AM[i, j].astype(float)); lu = np.asarray(rawC[i, j]) >= np.asarray(LU_[i, j]) - 1e-6; return o, h, l, c, c0, v, lu
def ok(t, j): return np.isfinite(O[t + 1, j]) and O[t + 1, j] > 0 and not LUL[t + 1, j] and np.isfinite(Cf[t + 60, j])
def build(pairs, tag):
    R = []; K = []; PT = []; last = {}; VV = []
    for t, j in pairs:
        if tag == 'X1' and t - last.get(j, -999) < 60: continue
        if not ok(t, j): continue
        z = feat(t, j)
        if z is None: continue
        last[j] = t; f, p, k, v, a = z; o, h, l, c, c0, v2, lu = post(t, j); e = o[0]; path = c / e - 1; r = np.log(np.r_[c[0] / e, c[1:] / c[:-1]]); on = np.log(np.r_[1, o[1:] / c[:-1]]); pk = int(c.argmax()); g = dict(t=t, j=j, y=dt[t].year, r=path[-1], 跳空=e / c0 - 1, mae=l.min() / e - 1, maec=path.min(), mae前峰=l[:pk + 1].min() / e - 1, pk=pk + 1, pkr=path[pk], r5=path[4], r10=path[9], r20=path[19], r40=path[39], top3=np.sort(r)[-3:].sum(), lr=r.sum(), on=on.sum(), lu=int(lu.sum()), atr=a, 天線上=(path > 0).mean(), 回吐=path[pk] - path[-1], dd=(1 - np.exp(np.cumsum(r)) / np.maximum.accumulate(np.exp(np.r_[0, np.cumsum(r)]))[1:]).max())
        dm = dt[t + 1:t + 61].day; g['月初報酬'] = r[(dm <= 11)].sum(); g['月初天數'] = (dm <= 11).mean(); R.append({**g, **f}); K.append(np.r_[k, np.stack([o, h, l, c], 1) / c0 * 100]); PT.append(p); vb = AM[bars(t, j, 60)[:40], j].mean(); VV.append(np.r_[v, v2 / vb])
    return pd.DataFrame(R), np.array(K), np.array(PT), np.array(VV)
if __name__ == '__main__':
    rd = [t for t in X.rd if dt[t] >= pd.Timestamp('2005-01-01') and t + 60 <= END]; LS = {t: [int(j) for j in X.lists(t)] for t in rd}; A = build([(t, j) for t in rd for j in LS[t] if odd[j]], 'X1'); Rx = A[0]; rng = np.random.default_rng(208); cp = []
    for t, j, a in zip(Rx.t, Rx.j, Rx.atr):
        u = U[t] & odd & np.isfinite(R4[t]) & (DH[t] >= -.05) & np.isfinite(AT[t]); q = np.nanquantile(R4[t][U[t] & np.isfinite(R4[t])], .9); at = AT[t] / AT[t, j]; m = np.nonzero(u & (R4[t] < q) & (at > .8) & (at < 1.25))[0]; cp += [(t, int(z)) for z in rng.choice(m, min(3, len(m)), replace=False)]
    cp = sorted(set(cp)); Z = build(cp, 'ctl')
    for D in (Rx, Z[0]):
        P60 = {}; 
        for t in D.t.unique():
            u = np.nonzero(U[t] & odd)[0]; u = u[[ok(t, j) for j in u]]; P60[t] = np.nanmean(Cf[t + 60, u] / O[t + 1, u] - 1); w = U[t] & odd & np.isfinite(R4[t]); q = np.nanquantile(R4[t][U[t] & np.isfinite(R4[t])], .9); w = np.nonzero(w & (R4[t] >= q))[0]; w = w[[ok(t, j) for j in w]]; P60[t] = (P60[t], np.nanmean(Cf[t + 60, w] / O[t + 1, w] - 1), d.taiex_tr[t + 60] / d.taiex_tr[t] - 1)
        for k, n in enumerate(('股池', '營收池', '大盤')): D[n] = [P60[t][k] for t in D.t]
        D['x'] = D.r - D.股池
    nx = {a: b for a, b in zip(X.rd[:-1], X.rd[1:])}; Rx['續1'] = [j in set(map(int, X.lists(nx[t]))) for t, j in zip(Rx.t, Rx.j)]; Rx['持有一期'] = [Cf[nx[t] + 1, j] / O[t + 1, j] - 1 for t, j in zip(Rx.t, Rx.j)]
    Rx['名'] = [f'{d.sid[j]} {d.name[j]}' for j in Rx.j]; Rx['日'] = [str(dt[t])[:10] for t in Rx.t]; pickle.dump(dict(X=A, Z=Z), open(LAB / 'cache/x1_kbar.pkl', 'wb')); print('X1 訊號', len(Rx), '檔', Rx.j.nunique(), '｜對照', len(Z[0]), '｜平均60日', round(Rx.r.mean() * 100, 1), round(Z[0].r.mean() * 100, 1), '股池', round(Rx.股池.mean() * 100, 1))
