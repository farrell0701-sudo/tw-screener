# L-182 獨立複核（只依 lab/review/L182R_spec.md 重做；未參考研究者程式）
# 用法：python lab/review/L182R.py [路徑數每組種子，預設 100] [種子組，預設 1000,2000,3000]
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base

TWD = LAB.parent.parent / 'tw-data-v1.1.1'
H0, H1 = pd.Timestamp('2025-01-02'), pd.Timestamp('2026-11-13')
FEE, TAX, SLIP = 0.00085, 0.003, 0.0030

B = Base()
dates = B.dates; T, N = B.T, B.N
s0 = dates.searchsorted(H0); e1 = dates.searchsorted(H1, 'right') - 1
V = np.asarray(B.F['VALID'], bool)
CA = np.asarray(B.F['CA'], np.float64); OA = np.asarray(B.F['OA'], np.float64)
HA = np.asarray(B.F['HA'], np.float64); LA = np.asarray(B.F['LA'], np.float64)
CAff = pd.DataFrame(np.where(V, CA, np.nan)).ffill().to_numpy()
LUL = np.asarray(B.P['LUL'], bool); LDL = np.asarray(B.P['LDL'], bool); OSUS = np.asarray(B.P['OSUS'], bool)
U = np.asarray(B.get('U'), bool)
TR = np.asarray(B.get('TAIEX_TR_RET'), np.float64)
# 最後有效日（資料最後一日仍有效者＝不下市）
lastv = np.array([np.nonzero(V[:, j])[0].max() if V[:, j].any() else -1 for j in range(N)])
delist_row = np.where((lastv >= 0) & (lastv < T - 1), lastv, -1)

# ---------- 換股日：每月第一個日期 > 10 日的交易日 ----------
dd = pd.Series(dates[s0:e1 + 1], index=np.arange(s0, e1 + 1))
reb = dd[dd.dt.day > 10].groupby(dd[dd.dt.day > 10].dt.to_period('M')).head(1).index.to_numpy()

# ---------- R4 ----------
rv = pd.read_parquet(TWD / 'derived' / 'month_revenue.parquet', columns=['security_key', 'revenue_year', 'revenue_month', 'revenue'])
rv = rv[rv.security_key.notna()].copy()
rv['rev'] = rv.revenue.astype(float).where(rv.revenue > 0)
rv['per'] = pd.PeriodIndex.from_fields(year=rv.revenue_year, month=rv.revenue_month, freq='M')
M = rv.pivot_table(index='per', columns='security_key', values='rev', aggfunc='first')
M = M.reindex(pd.period_range(M.index.min(), M.index.max(), freq='M'))     # 連續月份，缺月＝空值
s3 = M.rolling(3, min_periods=3).sum()
den = s3.shift(1).rolling(24, min_periods=12).max()
R4 = s3 / den - 1
R4 = R4.reindex(columns=B.keys)


def wr50(t):
    out = np.full(N, np.nan)
    for j in np.nonzero(V[t])[0]:
        idx = np.nonzero(V[:t + 1, j])[0]
        if len(idx) < 50: continue
        idx = idx[-50:]
        hh, ll = np.nanmax(HA[idx, j]), np.nanmin(LA[idx, j])
        if hh > ll: out[j] = (hh - CA[t, j]) / (hh - ll) * 100
    return out


def dh250(t):
    w = np.where(V[max(0, t - 249):t + 1], CA[max(0, t - 249):t + 1], np.nan)
    with np.errstate(all='ignore'):
        return CA[t] / np.nanmax(w, 0) - 1


CAND = {}   # 換股日 → {'X': 代碼列號, 'XD5': ...}
diag = []
for t in reb:
    prev = (dates[t].to_period('M') - 1)
    r4 = R4.loc[prev].to_numpy() if prev in R4.index else np.full(N, np.nan)
    ok = U[t] & np.isfinite(r4)
    n_ok = ok.sum()
    if n_ok <= 50:
        pool = np.zeros(N, bool)
    else:
        q = np.quantile(r4[ok], 0.9)
        pool = ok & (r4 >= q)
    w = wr50(t); dh = dh250(t)
    x = pool & (w < 20)
    xd = x & (dh >= -0.05)
    CAND[t] = {'X': np.nonzero(x)[0], 'XD5': np.nonzero(xd)[0]}
    diag.append((dates[t].date(), int(n_ok), int(pool.sum()), int(x.sum()), int(xd.sum())))


def run(strat, off, seed, skip=0.2):
    rng = np.random.default_rng(seed)
    start = s0 + off
    cash = 1.0; sh = {}                   # 列號 → 股數（還原價單位）
    target = {}; pend = False; tgt_active = False
    nav = np.ones(e1 - s0 + 1); nh = np.zeros_like(nav); inv = np.zeros_like(nav)
    trades = 0
    for t in range(s0, e1 + 1):
        if t >= start:
            # --- 開盤執行（前一日換股訊號或未完成掛單） ---
            if pend:
                navo = cash + sum(s * (OA[t, j] if V[t, j] else CAff[t, j]) for j, s in sh.items())
                names = pend if isinstance(pend, set) else (set(sh) | set(target))
                sells, buys = [], []
                for j in names:
                    px = OA[t, j]; held = sh.get(j, 0.0)
                    cur = held * (px if V[t, j] else CAff[t, j])
                    tv = target.get(j, 0.0) * navo
                    if abs(tv - cur) < 1e-12: continue
                    if tv < cur: sells.append((j, cur - tv))
                    else: buys.append((j, tv - cur))
                rem = set(); late = 0.0
                for j, amt in sells:
                    if not V[t, j] or not np.isfinite(OA[t, j]) or OA[t, j] <= 0 or LDL[t, j]:
                        rem.add(j); continue
                    px = CA[t, j] if OSUS[t, j] else OA[t, j]   # 開盤可疑日以收盤賣
                    q = min(amt / OA[t, j], sh[j])
                    proceeds = q * px * (1 - FEE - TAX - SLIP)
                    if OSUS[t, j]: late += proceeds        # 收盤才成交：不可用於當日開盤買進
                    else: cash += proceeds
                    sh[j] -= q; trades += 1
                    if sh[j] <= 1e-15: del sh[j]
                okb = [(j, a) for j, a in buys if V[t, j] and np.isfinite(OA[t, j]) and OA[t, j] > 0 and not LUL[t, j] and not OSUS[t, j]]
                okset = {j for j, _ in okb}
                rem |= {j for j, _ in buys if j not in okset}
                need = sum(a for _, a in okb) * (1 + FEE + SLIP)
                sc = min(1.0, cash / need) if need > 0 else 1.0
                if sc < 1 - 1e-6: rem |= okset
                for j, a in okb:
                    a2 = a * sc
                    cash -= a2 * (1 + FEE + SLIP); sh[j] = sh.get(j, 0.0) + a2 / OA[t, j]; trades += 1
                cash += late; pend = rem if rem else False
            # --- 下市：最後有效日收盤出清 ---
            for j in [j for j in sh if delist_row[j] == t]:
                cash += sh.pop(j) * CA[t, j] * (1 - FEE - TAX - SLIP)
                target.pop(j, None)
            # --- 換股日收盤：新目標，舊掛單作廢 ---
            if t in CAND and t < e1:
                c = CAND[t][strat]
                if skip > 0: c = c[rng.random(len(c)) >= skip]
                c = [j for j in c if delist_row[j] != t]
                w = 1.0 / max(len(c), 10)
                target = {j: w for j in c}; pend = True
        v = cash + sum(s * CAff[t, j] for j, s in sh.items())
        nav[t - s0] = v; nh[t - s0] = len(sh); inv[t - s0] = 1 - cash / v
    return nav, nh, inv, trades


def stats(nav):
    days = len(nav) - 1
    ann = nav[-1] ** (252 / days) - 1
    dd = (nav / np.maximum.accumulate(nav) - 1).min()
    return ann, dd, ann / abs(dd)


if __name__ == '__main__':
    npath = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    bases = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [1000, 2000, 3000]
    print('換股日', len(reb), [str(dates[t].date()) for t in reb])
    print('診斷（日期, U內有效R4檔數, 營收池, X, X∩DH5）')
    for r in diag: print('  ', r)
    idx = np.cumprod(1 + TR[s0 + 1:e1 + 1]); idx = np.r_[1.0, idx]
    a, d, c = stats(idx)
    print(f'TAIEX TR: 年化 {a:.4f} 回撤 {d:.4f} Calmar {c:.3f}  天數 {len(idx)-1}')
    for strat in ('X', 'XD5'):
        nav, nh, inv, tr = run(strat, 0, 0, skip=0)
        a, d, c = stats(nav)
        print(f'{strat} 確定路徑: 年化 {a:.4f} 回撤 {d:.4f} Calmar {c:.3f} 平均檔數 {nh.mean():.2f} 曝險 {inv.mean():.3f} 交易 {tr}')
        allr = []
        for sb in bases:
            t0 = time.time(); res = []
            for p in range(npath):
                nav, nh, inv, tr = run(strat, p % 20, sb + p)
                st = p % 20
                res.append((*stats(nav), nh[st:].mean(), inv[st:].mean(), tr))
            res = np.array(res); allr.append(res)
            m = np.median(res, 0)
            print(f'{strat} 種子 {sb}: 年化 {m[0]:.4f} 回撤 {m[1]:.4f} Calmar {m[2]:.3f} 檔數 {m[3]:.2f} 曝險 {m[4]:.3f} 交易 {m[5]:.0f} ({time.time()-t0:.0f}s)')
        res = np.vstack(allr); m = np.median(res, 0)
        print(f'{strat} 全部 {len(res)} 路徑中位數: 年化 {m[0]:.4f} 回撤 {m[1]:.4f} Calmar {m[2]:.3f} 檔數 {m[3]:.2f} 曝險 {m[4]:.3f}')
        print(f'   年化 10/90 分位 {np.quantile(res[:,0],0.1):.4f}/{np.quantile(res[:,0],0.9):.4f}  Calmar 10/90 {np.quantile(res[:,2],0.1):.3f}/{np.quantile(res[:,2],0.9):.3f}')
