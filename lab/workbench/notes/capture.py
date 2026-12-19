# 觀察（奇數）：攫取率——股池理論優勢 → 策略實際到手，錢漏在哪一段（T2、T1、X1 主候選）
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import numpy as np, pandas as pd
from data import Base
import engine, full
from rank import RankSim
B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
odd = pd.Series(np.asarray(B.sid).astype(str)).str[-1].map(lambda c: c.isdigit() and int(c) % 2 == 1).to_numpy()
END = pd.Timestamp('2024-08-31'); H = 50
U = np.asarray(B.get('U'), bool) & np.asarray(B.F['VALID'], bool)
out = ['# 攫取率：股池理論優勢 → 實際到手（奇數代碼、決策日 2005-01～2024-08；報酬為原始報酬，另列同期股池等權供對照）\n']


def uidx(Cf):
    r = np.full((T, N), np.nan); r[1:] = Cf[1:] / Cf[:-1] - 1
    r = np.where(U & np.vstack([U[:1], U[:-1]]), r, np.nan); r = np.clip(r, -.5, 1.)
    return np.cumprod(1 + np.nan_to_num(np.nanmean(r, 1)))


def rank_sim(name, spec):
    s = RankSim(engine.load_spec(spec), B); Ov, Cf, RK = s.Ov, s.Cf, np.asarray(s.RK)
    UI = uidx(Cf); seen = set(); rows = []; ex = []
    for p in range(20):
        ser, tr, e = s.path(p, seed_base=1000); ex.append(e)
        for c_, d0, d1, w, ret, hold, why, st, lk in tr:
            if (c_, d0) in seen or d0 > END: continue
            seen.add((c_, d0)); j = s.codes.index(c_) if hasattr(s.codes, 'index') else list(s.codes).index(c_)
            if not odd[j]: continue
            t0 = d.get_loc(d0); t1 = d.get_loc(d1); sg = t0 - 1
            if t0 + H + 1 >= T or sg < 0: continue
            cand = np.nonzero(np.isfinite(RK[sg]))[0]
            pool50 = np.nanmean(Cf[min(T - 1, sg + H), cand] / Cf[sg, cand] - 1)
            sel_c = Cf[sg + H, j] / Cf[sg, j] - 1
            gap = Ov[t0, j] / Cf[sg, j] - 1
            sel_o = Ov[t0 + H, j] / Ov[t0, j] - 1 if np.isfinite(Ov[t0 + H, j]) else Cf[t0 + H, j] / Ov[t0, j] - 1
            o120 = (Ov[min(T - 1, t0 + 120), j] if np.isfinite(Ov[min(T - 1, t0 + 120), j]) else Cf[min(T - 1, t0 + 120), j]) / Ov[t0, j] - 1
            gross = (Ov[t1, j] if np.isfinite(Ov[t1, j]) else Cf[t1, j]) / Ov[t0, j] - 1
            mx = np.nanmax(Cf[t0:t1 + 1, j]) / Ov[t0, j] - 1
            rows.append(dict(t=d0, hold=t1 - t0, why=why, pool50=pool50, sel_c=sel_c, gap=gap, sel_o=sel_o, gross=gross, net=ret, o120=o120, mfe=mx,
                             u50=UI[sg + H] / UI[sg] - 1, uh=UI[t1] / UI[t0] - 1, rank=int((RK[sg] < RK[sg, j]).sum()) + 1, ncand=len(cand)))
    D = pd.DataFrame(rows); E_ = pd.concat(ex, axis=1).mean(axis=1)
    return D, E_


for name, spec in (('T2（6 檔、移動停損）', 'x1'), ('T1（4 檔、事件）', 'v41')):
    D, E_ = rank_sim(name, spec)
    D['期'] = np.where(D.t.dt.year <= 2015, '2005–15', '2016–24')
    def wf(X):
        return pd.Series({'筆數': len(X), '①股池全體 收盤 50 日': X.pool50.mean(), '②選中股 收盤 50 日': X.sel_c.mean(), '③選中股 隔日開盤 50 日': X.sel_o.mean(),
                          '④實際出場（毛）': X.gross.mean(), '⑤實際到手（淨）': X.net.mean(), '平均持有日': X.hold.mean(), '隔日跳空': X.gap.mean(),
                          '持有 120 日（毛）': X.o120.mean(), '持有中最高點': X.mfe.mean(), '股池等權同 50 日': X.u50.mean()})
    tb = D.groupby('期').apply(wf).T; tb['全期'] = wf(D)
    out.append(f'\n## {name}\n' + tb.to_markdown(floatfmt='.4f'))
    a = wf(D)
    out.append(f"\n拆解（全期，每筆）：選股 ②−① {a['②選中股 收盤 50 日'] - a['①股池全體 收盤 50 日']:+.2%}；跳空 ③−② {a['③選中股 隔日開盤 50 日'] - a['②選中股 收盤 50 日']:+.2%}；"
               f"出場 ④−③ {a['④實際出場（毛）'] - a['③選中股 隔日開盤 50 日']:+.2%}（平均持有 {a['平均持有日']:.0f} 日 vs 50 日）；成本 ⑤−④ {a['⑤實際到手（淨）'] - a['④實際出場（毛）']:+.2%}；"
               f"若抱 120 日 {a['持有 120 日（毛）']:+.2%}；持有中最高點平均 {a['持有中最高點']:+.2%}（實際只拿到 {a['④實際出場（毛）'] / a['持有中最高點']:.0%}）")
    ew = D.groupby('why').agg(筆數=('net', 'size'), 淨=('net', 'mean'), 持有日=('hold', 'mean'), 若抱50日=('sel_o', 'mean'), 若抱120日=('o120', 'mean'))
    out.append(f'\n### {name} 依出場原因\n' + ew.to_markdown(floatfmt='.4f'))
    out.append(f'\n持股比例（20 路徑平均，全部代碼）：2005–15 {E_.loc[:"2015"].mean():.0%}、2016–24 {E_.loc["2016":"2024-08"].mean():.0%}；選中名次中位 {D["rank"].median():.0f}／候選 {D.ncand.median():.0f} 檔')
    D.to_pickle(LAB / f'cache/capture_{spec}.pkl')

# X1 主候選：每月
xs = full.FullSim(engine.load_spec('x_dh5'), B); rd = [t for t in xs.rd if d[t] <= END]
R4 = np.asarray(B.get('R4M'), np.float64); WR = np.asarray(B.get('WR50'), np.float64); DH = np.asarray(B.get('DHC250'), np.float64)
V = np.asarray(B.F['VALID'], bool); CA = np.asarray(B.F['CA'], np.float64); Cff = np.asarray(B.get('CAff'), np.float64)
af = np.where(CA > 0, Cff / CA, np.nan); OA = np.asarray(B.get('OA'), np.float64); OA = np.where(V & (OA > 0), OA * af, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy()
Cv = pd.DataFrame(np.where(V & (Cff > 0), Cff, np.nan)).ffill().to_numpy(); UI = uidx(Cv)
rows = []; cash = []
for a, t in enumerate(rd[:-1]):
    t1 = rd[a + 1]; jj = np.nonzero(xs.U[t] & np.isfinite(R4[t]))[0]
    if len(jj) < 50: continue
    rp = pd.Series(R4[t, jj], index=jj).rank(pct=True); P = rp.index[rp > 0.9].to_numpy()
    xl = np.asarray(xs.lists(t)); cash.append((d[t], 1 - min(len(xl), 10) / 10))
    pool = np.nanmean(Cv[t1, P] / Cv[t, P] - 1); n = max(len(xl), 10)
    for j in xl:
        if not odd[j] or t + H + 1 >= T: continue
        rows.append(dict(t=d[t], n=len(xl), pool=pool, sel_c=Cv[t1, j] / Cv[t, j] - 1, gap=OAf[t + 1, j] / Cv[t, j] - 1, sel_o=OAf[t1 + 1, j] / OAf[t + 1, j] - 1,
                         o50=OAf[t + 1 + H, j] / OAf[t + 1, j] - 1, o120=OAf[min(T - 1, t + 121), j] / OAf[t + 1, j] - 1, w=1 / n, u=UI[t1] / UI[t] - 1,
                         nxt=j in set(xs.lists(t1))))
X = pd.DataFrame(rows); X['期'] = np.where(X.t.dt.year <= 2015, '2005–15', '2016–24'); C_ = pd.Series(dict(cash))
def wfx(Z):
    return pd.Series({'筆數（股×月）': len(Z), '①營收股池全體 收盤 1 期': Z.pool.mean(), '②名單股 收盤 1 期': Z.sel_c.mean(), '③名單股 隔日開盤 1 期': Z.sel_o.mean(),
                      '隔日跳空': Z.gap.mean(), '若抱 50 日（開盤）': Z.o50.mean(), '若抱 120 日': Z.o120.mean(), '下月仍在名單（不需交易）': Z.nxt.mean(), '股池等權同期': Z.u.mean()})
tb = X.groupby('期').apply(wfx).T; tb['全期'] = wfx(X)
out.append('\n## X1 主候選（每月換股；1 期＝到下次換股日）\n' + tb.to_markdown(floatfmt='.4f'))
out.append(f"\n現金比例（名單 < 10 檔留現金，全部代碼）：2005–15 {C_.loc[:'2015'].mean():.0%}、2016–24 {C_.loc['2016':].mean():.0%}；名單 > 10 檔的月份 {(X.groupby('t').n.first() > 10).mean():.0%}")
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_攫取率.md', 'w').write(txt); X.to_pickle(LAB / 'cache/capture_x1.pkl')
