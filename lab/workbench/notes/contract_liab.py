"""觀察（奇數；使用者同意）：合約負債（客戶先付、公司還沒交貨的錢）增加，能不能提供營收與 T_ld 以外的新資訊
【執行前覆盤，寫於看報酬之前；1% 門檻與容許範圍只依檔數／配對率決定】
舊紀錄：rq 查「合約負債／預收／訂單」皆無。相近：M-123 毛利率創高偶數不過、O-158 財報公布前股價多半先動、M-417 應計不提名。
資料：derived/financials 的 CurrentContractLiabilities（流動合約負債）。IFRS 15 自 2018Q1 起，最早可算年增＝2019Q1 財報 → 訊號 2019-05-16 起；到 2024-08-31（50 日報酬不越過 2024-11-24）。只有約 5.3 年、22 期財報。
可用日：法定期限日（遇假日順延到下一個交易日）的「再下一個」交易日起才用；金融業較晚期限照資料標示。FinMind 為現在版本，可能含事後重編（無法檢查）。
定義：
  甲（主）＝（本季合約負債 − 去年同季）÷ 近 12 月營收（多收了相當於幾 % 年營收的訂金）
  乙（副）＝本季合約負債 ÷ 前 4 季最高 − 1（和自己比是否創高）
  適用股票＝兩期都有數字、且 max(兩期)÷近 12 月營收 ≥1%；其餘視為「沒有這項資訊」，不進五分位，但可以當對照。
股池＝工作台股池奇數（20 日均額 ≥20% 分位）；每日在適用股票內排五分位（5＝增加最多）。報酬＝隔日開盤進、50 日後開盤出；超額＝減同日股池平均；左尾＝扣 0.77% ≤−20%。全部交易日，先日平均再跨日。
主檢驗（使用者同意的門檻：同一天、營收和 T_ld 都相近的股票裡還分得出好壞）：
  處理＝第 5 批；對照＝同日股池內「不在第 5 批」者（真正的替代品）；R4 百分位差 ≤10、近 3 月年增百分位差 ≤10、T_ld 百分位差 ≤10，取距離最近 3 檔。
  穩健＝再加 ATR% 百分位差 ≤15、20 日均額百分位差 ≤20。
區間：半年區塊抽樣 2000 次（只有 11 塊，偏窄要保守看）；另做「把整家公司的合約負債序列打散重配」100 次的假訊號，得出運氣範圍（保留時間相關）。
判準（事前固定；甲的主配對、50 日）：①95% 下界 >0 ②2019-05～2021 與 2022～2024-08 都 >0 ③≥16／18 個每月起點 >0 ④差 ≥ +1.5 點（夠大才值得）⑤左尾不比對照多 1 點以上。五項全過＝值得登記；①～③過、④不過＝有資訊但太小；其他＝不成立。
機制檢查（不列判準）：處理組與對照之後 6 個月營收年增的差（營收只用到 2024-10，訊號到 2024-04-30）——訂金真的會變成營收嗎？
附報：120 日報酬、離公布多久、排除建材營造（產業為現況分類，只當穩健）、T_ld 前 20%／R4 前 20% 內的差、乙同一套。
事前預期：甲 5−1 約 +1、配對後約 +0.5，五項全過 15%；機制成立 70%。試 2 定義 × 1 主口徑＝2 個主檢定。
已知限制：台積電等公司把合約負債列在其他科目、不在樣本；營收因子在 10 日遇假日時早 0～2 日（只影響配對，兩組相同）；偶數與保留集不看。"""
import sys, io, contextlib, glob, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore'); LAB = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(LAB / p) for p in ('kit', 'core', 'data', 'workbench')]
import wb; wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); dt = pd.DatetimeIndex(d.dates); keys = np.asarray(d.keys).astype(str); J = np.nonzero(np.asarray(d.parity) == 1)[0]; K = keys[J]; sid = np.asarray(d.sid)[J]
lo, hi = dt.searchsorted(pd.Timestamp('2019-05-16')), dt.searchsorted(pd.Timestamp('2024-08-31'), side='right'); day = np.arange(lo, hi); D = dt[day]
G = lambda nm, **k: np.asarray(wb.f(nm, **k).a[day][:, J], float)
um = wb._mask(wb.universe(min_amt_q=.2))[day][:, J]; F50 = wb._fwd(50)[day][:, J] * 100.; F120 = wb._fwd(120)[day][:, J] * 100.; F120[np.asarray(day) + 121 > dt.searchsorted(pd.Timestamp('2024-11-24'), side='right') - 1] = np.nan
rk = lambda x: (pd.DataFrame(np.where(um, x, np.nan)).rank(axis=1, pct=True) * 100).to_numpy()
PR, PY, PT, PA, PV = rk(G('rev_high', m=3, lookback=24)), rk(G('rev_yoy', m=3)), rk(G('tld')), rk(G('atrp', n=20)), rk(G('amt', n=20))
# 合約負債 → 每日
b = d.twd / 'derived' / 'financials'; x = pd.concat([pd.read_parquet(b / f'{y}.parquet', columns=['security_key', 'type', 'period_end', 'value', 'available_date']) for y in range(2017, 2025)]); x = x[(x.type == 'CurrentContractLiabilities') & x.security_key.isin(set(K))].copy()
x['pe'] = pd.to_datetime(x.period_end.astype(str)); x['av'] = pd.to_datetime(x.available_date.astype(str)); qs = pd.date_range('2018-03-31', '2024-06-30', freq='QE'); x = x[x.pe.isin(qs)]
W = x.pivot_table(index='pe', columns='security_key', values='value', aggfunc='last').reindex(index=qs, columns=K).to_numpy(float); AV = x.pivot_table(index='pe', columns='security_key', values='av', aggfunc='max').reindex(index=qs, columns=K)
RM = wb._rev_monthly(); S12 = RM.rolling(12, min_periods=12).sum().reindex(index=qs.to_period('M'), columns=K).to_numpy(float)
FAC = {k: np.full(W.shape, np.nan) for k in '甲乙'}; APP = np.zeros(W.shape, bool); SZ = np.full(W.shape, np.nan)
with np.errstate(all='ignore'):
    for q in range(4, len(qs)):
        mx = np.fmax(W[q], W[q - 4]); a = np.isfinite(W[q]) & np.isfinite(W[q - 4]) & (mx / S12[q] >= .01); APP[q] = a; SZ[q] = W[q] / S12[q]
        FAC['甲'][q] = np.where(a, (W[q] - W[q - 4]) / S12[q], np.nan); p4 = W[q - 4:q]; m4 = np.where(np.isfinite(p4).all(0), np.nanmax(np.nan_to_num(p4, nan=-1), 0), np.nan); FAC['乙'][q] = np.where(a & (m4 > 0), W[q] / m4 - 1, np.nan)
roll = lambda t: dt.searchsorted(t, side='left')   # 期限日（或順延後）的交易日
QI = np.full((len(day), len(J)), -1)
for q in range(len(qs)):
    v = AV.iloc[q]; g = v.dropna().unique()
    for u in g: c = np.nonzero((v == u).to_numpy())[0]; s = roll(pd.Timestamp(u)) + 1; QI[np.ix_(day >= s, c)] = q
AGE = np.full(QI.shape, np.nan)
for q in range(len(qs)): m = AV.iloc[q].dropna(); s = roll(m.min()) + 1; AGE = np.where(QI == q, day[:, None] - s, AGE)
cc = np.arange(len(J))[None, :]; lift = lambda Z: np.where((QI >= 4) & um, Z[np.clip(QI, 0, None), cc], np.nan)
yr = np.asarray(D.year); hb = np.asarray((D.year - 2019) * 2 + (D.month > 6)); hs = np.unique(hb); kk = pd.Series(1, index=D).groupby(D.to_period('M')).cumsum().to_numpy(); early = np.asarray(D < '2022-01-01'); rng = np.random.default_rng(1); IB = rng.integers(0, len(hs), (2000, len(hs)))
def summ(v, w=None):
    v = np.asarray(v, float); w = np.ones(len(v)) if w is None else w; k = np.isfinite(v); A = np.array([(v * w)[k & (hb == h)].sum() for h in hs]); M = np.array([w[k & (hb == h)].sum() for h in hs]); z = A[IB].sum(1) / M[IB].sum(1); av = lambda s: np.average(v[k & s], weights=w[k & s]) if (k & s).any() else np.nan
    off = np.array([av(kk == j) for j in range(1, 19)]); al = np.ones(len(v), bool); return dict(m=av(al), lo=np.quantile(z, .025), hi=np.quantile(z, .975), a=av(early), b=av(~early), pos=int((off > 0).sum()), omin=off.min(), omax=off.max())
fm = lambda r: f"{r['m']:+.2f}（{r['lo']:+.2f}～{r['hi']:+.2f}）前 {r['a']:+.2f}｜後 {r['b']:+.2f} 起點 {r['omin']:+.2f}～{r['omax']:+.2f} 正 {r['pos']}/18"
info = pd.read_parquet(glob.glob(str(d.twd / 'staged/TaiwanStockInfo/**/*.parquet'), recursive=True)[0]); con = set(info[info.industry_category.astype(str).str.contains('營造|建設')].stock_id.astype(str)); CON = np.isin(sid.astype(str), list(con))
bm = np.nanmean(np.where(um, F50, np.nan), 1)[:, None]; bm120 = np.nanmean(np.where(um, F120, np.nan), 1)[:, None]
VAL = um & np.isfinite(PR) & np.isfinite(PY) & np.isfinite(PT) & np.isfinite(F50)
# 未來 6 個月營收年增：以訊號日已公布的最新月 m0 起算
per = D.to_period('M'); m0 = np.where(D.day > 10, per - 1, per - 2); L6 = RM.reindex(columns=K); L6 = L6[L6.index <= pd.Period('2024-10')]; s6 = L6.rolling(6, min_periods=6).sum(); fut = (s6 / s6.shift(12) - 1).shift(-6); FR = fut.reindex(pd.PeriodIndex(m0, freq='M')).to_numpy(float) * 100; NOW = (lambda s: s / s.shift(12) - 1)(L6.rolling(3, min_periods=3).sum()).reindex(pd.PeriodIndex(m0, freq='M')).to_numpy(float) * 100
def top5(Z): return pd.DataFrame(Z).rank(axis=1, pct=True).to_numpy()
def match(TR, i, strict, NOTC=None):
    js = np.nonzero(TR[i] & VAL[i])[0]; o = np.nonzero(VAL[i] & ~(TR[i] if NOTC is None else NOTC[i]))[0]
    if not len(js) or not len(o): return js, None, None
    e = [np.abs(P[i, js][:, None] - P[i, o][None, :]) for P in (PR, PY, PT)]; ok = (e[0] <= 10) & (e[1] <= 10) & (e[2] <= 10); s = e[0] + e[1] + e[2]
    if strict: ok &= (np.abs(PA[i, js][:, None] - PA[i, o]) <= 15) & (np.abs(PV[i, js][:, None] - PV[i, o]) <= 20)
    s = np.where(ok, s, 1e9); k = min(3, len(o)); ix = np.argpartition(s, k - 1, axis=1)[:, :k]; return js, o[ix], np.take_along_axis(s, ix, 1) < 1e8
def mm(M, i, p, okk): v = np.where(okk, M[i, p], np.nan); return np.nanmean(v, 1)
if __name__ == '__main__':
    app = np.isfinite(lift(FAC['甲'])); print('交易日', len(day), '｜每日股池中位', int(np.median(um.sum(1))), '適用', int(np.median(app.sum(1))), '｜適用股合約負債÷年營收中位', f'{np.nanmedian(lift(np.where(APP, SZ, np.nan))):.1%}')
    print('不適用／無資料的股票超額（全部日）', round(np.nanmean(np.nanmean(np.where(um & ~app, F50 - bm, np.nan), 1)), 2), '適用', round(np.nanmean(np.nanmean(np.where(app, F50 - bm, np.nan), 1)), 2))
    KEEP = {}
    for nm in '甲乙':
        Z = lift(FAC[nm]); P = top5(Z); g = np.ceil(P * 5); rows = []; xs = []
        for q in range(1, 6):
            m = g == q; xq = np.nanmean(np.where(m, F50 - bm, np.nan), 1); xs.append(xq); f = np.where(m, F50, np.nan); rows.append({'批': q, '因子中位%': np.nanmedian(np.where(m, Z, np.nan)) * 100, '超額50': np.nanmean(xq), '前': np.nanmean(xq[early]), '後': np.nanmean(xq[~early]), '超額120': np.nanmean(np.nanmean(np.where(m, F120 - bm120, np.nan), 1)), '大虧%': np.nanmean(np.where(np.isfinite(f), f <= -19.23, np.nan)) * 100, '大賺%': np.nanmean(np.where(np.isfinite(f), f >= 30.77, np.nan)) * 100, 'R4位': np.nanmean(np.where(m, PR, np.nan)), '年增位': np.nanmean(np.where(m, PY, np.nan)), 'T_ld位': np.nanmean(np.where(m, PT, np.nan)), 'ATR位': np.nanmean(np.where(m, PA, np.nan)), '營造%': np.nanmean(np.where(m, CON[None, :] * 1., np.nan)) * 100})
        print(f'\n## {nm} 五分位（未配對）'); print(pd.DataFrame(rows).round(2).to_string(index=False)); print('5−1', fm(summ(xs[4] - xs[0])), '｜第5批−股池', fm(summ(xs[4])))
        TR = g == 5; KEEP[nm] = TR
        for lab, st, T_ in (('主配對', False, TR), ('穩健（加波動、成交額）', True, TR), ('排除營造', False, TR & ~CON)):
            R = {k: np.full(len(day), np.nan) for k in 'd e L Rt f fm n h120 dT dR'.split()}; nt = nm_ = 0; cell = []
            for i in range(len(day)):
                js, p, okk = match(T_, i, st, NOTC=TR | (CON[None, :] if lab == '排除營造' else False)); nt += len(js)
                if p is None: continue
                h = okk.any(1); js, p, okk = js[h], p[h], okk[h]; nm_ += len(js)
                if not len(js): continue
                a, c = F50[i, js], mm(F50, i, p, okk); R['d'][i] = np.mean(a - c); R['n'][i] = len(js); R['L'][i] = np.mean((a <= -19.23) * 100. - np.nanmean(np.where(okk, (F50[i, p] <= -19.23) * 100., np.nan), 1)); R['Rt'][i] = np.mean((a >= 30.77) * 100. - np.nanmean(np.where(okk, (F50[i, p] >= 30.77) * 100., np.nan), 1)); R['h120'][i] = np.nanmean(F120[i, js] - mm(F120, i, p, okk))
                if D[i] <= pd.Timestamp('2024-04-30'): R['f'][i] = np.nanmedian(FR[i, js]) - np.nanmedian(np.where(okk, FR[i, p], np.nan)); R['fm'][i] = np.nanmedian(NOW[i, js]) - np.nanmedian(np.where(okk, NOW[i, p], np.nan))
                cell.append(np.column_stack([np.full(len(js), i), js, a - c, PT[i, js], PR[i, js], AGE[i, js], a, c]))
            z = summ(R['d']); print(f'\n[{nm} {lab}] 配到 {nm_ / nt:.0%}、每日 {np.nanmedian(R["n"]):.0f} 檔｜50 日差 {fm(z)}'); print('  左尾差', fm(summ(R['L']))); print('  右尾差', fm(summ(R['Rt'])))
            if lab != '主配對': continue
            C = pd.DataFrame(np.vstack(cell), columns='t j d T R age a c'.split()); C['h'] = hb[C.t.astype(int)]; KEEP[nm + 'C'] = C; KEEP[nm + 'z'] = z; L = summ(R['L']); ok5 = [z['lo'] > 0, z['a'] > 0 and z['b'] > 0, z['pos'] >= 16, z['m'] >= 1.5, L['m'] <= 1]; print('  判準①～⑤', ok5, '→', '值得登記' if all(ok5) else '有資訊但太小' if all(ok5[:3]) else '不成立')
            print('  120 日差', fm(summ(R['h120']))); print('  分年', {int(y): round(float(np.nanmean(R['d'][yr == y])), 2) for y in np.unique(yr)}); print('  機制：現在營收年增差（中位）', fm(summ(R['fm'])), '\n        之後 6 個月營收年增差（中位）', fm(summ(R['f'])))
            lo_, hi_ = np.quantile(np.r_[C.a, C.c], [.05, .95]); print('  兩組同一上下限壓平', round(float((C.a.clip(lo_, hi_) - C.c.clip(lo_, hi_)).groupby(C.t).mean().mean()), 2), '｜每檔中位差', round(float(C.d.median()), 2), '｜勝過對照', f'{(C.d > 0).mean():.0%}')
            for l, m in (('公布後 0～19 日', C.age < 20), ('20～39 日', (C.age >= 20) & (C.age < 40)), ('40 日以上', C.age >= 40), ('T_ld 前 20%', C['T'] > 80), ('T_ld 其他', C['T'] <= 80), ('R4 前 20%', C.R > 80), ('R4 其他', C.R <= 80)): s = C[m].groupby('t').d.mean(); v = np.full(len(day), np.nan); v[s.index.astype(int)] = s; print(f'  {l}（{m.mean():.0%}）', fm(summ(v)))
    # 抽查
    C = KEEP['甲C']; O = np.asarray(d.O)
    for r in C.sample(3, random_state=7).itertuples():
        i, j = int(r.t), int(r.j); q = QI[i, j]; print('抽查', sid[j], str(D[i])[:10], '財報季', str(qs[q])[:10], '合約負債', W[q, j], '去年', W[q - 4, j], '近12月營收', S12[q, j], f'因子 {(W[q, j] - W[q - 4, j]) / S12[q, j]:+.4f}', f'手算報酬 {(O[day[i] + 51, J[j]] / O[day[i] + 1, J[j]] - 1) * 100:+.2f} 程式 {r.a:+.2f}')
    # 假訊號：把公司間的整條因子序列打散
    sub = np.arange(0, len(day), 10); real = KEEP['甲C']; real = real[real.t.isin(sub)].groupby('t').d.mean().mean(); pl = []; has = np.nonzero(np.isfinite(FAC['甲']).any(0))[0]
    for s in range(100):
        pm = np.arange(len(J)); pm[has] = rng.permutation(has); Z = np.where(um & (QI >= 4), FAC['甲'][:, pm][np.clip(QI, 0, None), cc], np.nan); v = []
        for i in sub:
            r_ = pd.Series(Z[i]).rank(pct=True).to_numpy(); T1 = (r_ > .8)[None, :]; js = np.nonzero(T1[0] & VAL[i])[0]; o = np.nonzero(VAL[i] & ~T1[0])[0]; e = [np.abs(P_[i, js][:, None] - P_[i, o]) for P_ in (PR, PY, PT)]; sc = np.where((e[0] <= 10) & (e[1] <= 10) & (e[2] <= 10), e[0] + e[1] + e[2], 1e9); ix = np.argpartition(sc, 2, axis=1)[:, :3]; okk = np.take_along_axis(sc, ix, 1) < 1e8; h = okk.any(1); v.append(np.mean(F50[i, js[h]] - np.nanmean(np.where(okk[h], F50[i, o[ix[h]]], np.nan), 1)) if h.any() else np.nan)
        pl.append(np.nanmean(v))
    pl = np.array(pl); print(f'\n假訊號（公司打散 100 次、每 10 日取樣）平均 {pl.mean():+.2f} 95% {np.quantile(pl, .025):+.2f}～{np.quantile(pl, .975):+.2f}；真實同取樣 {real:+.2f}，勝過 {(pl < real).mean():.0%}')
