"""觀察（新方向「非台股第二來源」；使用者同意）：黃金、美債、美股等台灣掛牌 ETF，和三個策略的相關、策略大跌時的表現、拿來取代現金有沒有用
【執行前覆盤，寫於看任何報酬之前】
舊紀錄：rq 查「黃金／美債／債券／海外」皆無；L-188（獲利定投 0050）、M-414／M-432（台股內第二來源皆拖累 X）。接 O-198（夏普、Calmar 要推高須相關接近 0 的來源）。
標的（只選不加倍、常見的）：黃金 00635U（期貨型）、美債20年 00679B、美股 00646（S&P500）、那斯達克 00662、美元 00682U、籃子＝黃金／美債／美股各 1/3（每月拉回）。日圓只有 2 倍型，不用。共 6 個。
價格：還原價（含配息），新台幣計價＝已含匯率。策略路徑同 O-198（全部代碼、種子 1000、100 條）。
期間：共同期間 2017-02～2024-11-22（美債 2017-01 才上市），分 2017–20、2021–24。**本方向從未碰過 2024-11-25～2026-11-13 → 列保留集，不看**；策略也停在同一天。沒有 2008、2011、2015。
時差：美股夜間漲跌隔天才反映在台灣掛牌價，日相關會低估 → 用週（5 日）與月相關。
對照＝現金（利息 0）：策略 70%＋現金 30% vs 策略 70%＋ETF 30%；比例事前固定，不找最佳。ETF 換手成本：每月拉回單邊 0.15%。
標準（事前固定，對 X1 50＋SP 50；每個 ETF）：
  ①低相關：週相關兩段都在 −0.2～+0.2
  ②撐得住：組合 ≥8% 的回撤段，ETF 平均報酬 ≥0 且過半數段為正
  ③比現金好：取代 30% 現金後，夏普兩段都 ≥ +0.05，且最大回撤兩段都不加深超過 1 點
  三項全過＝值得登記；只過①②＝可減震但不加分；其他＝沒用。
防自欺：另算「把 ETF 平均報酬扣成 0」的版本，看好處是來自分散還是只是這幾年剛好漲。
事前預期：①黃金、美債、美元過，美股、那斯達克不過；②美元過、黃金一半機會、美債不過（2022 股債齊跌）；③三項全過者約 0～1 個。"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
src = open('capital_ratio_risk.py', encoding='utf-8').read(); exec(src.split("print('一、實際")[0].replace('Path(__file__)', "Path('capital_ratio_risk.py')"))
TW = Path('/home/claude/tw-data-v1.1.1/staged/TaiwanStockPriceAdj'); ID = {'黃金': '00635U', '美債20年': '00679B', '美股S&P500': '00646', '那斯達克': '00662', '美元': '00682U'}
P = pd.concat([pd.read_parquet(f, columns=['date', 'stock_id', 'close']) for f in sorted(glob.glob(str(TW / '**/*.parquet'), recursive=True)) if 2015 <= int(f[-12:-8]) <= 2024]); P = P[P.stock_id.isin(ID.values())]; P['date'] = pd.to_datetime(P.date.astype(str)); P = P[P.date <= '2024-11-22'].pivot_table(index='date', columns='stock_id', values='close').reindex(ds).ffill()
R = pd.DataFrame({k: P[v].pct_change(fill_method=None) for k, v in ID.items()}); big = R.stack(); print('單日 >8%：', {(str(a)[:10], b): round(v, 3) for (a, b), v in big[big.abs() > .08].items()})
S0 = int(ds.searchsorted(pd.Timestamp('2017-04-05'))); print('共同期間', str(ds[S0])[:10], '～', str(ds[-1])[:10], len(ds) - S0, '日'); dd_ = ds[S0:]; YY = np.asarray(dd_.year); mo2 = mo[S0:]; st2 = np.r_[0, np.nonzero(np.diff(mo2))[0] + 1, len(mo2)]; RR = R.iloc[S0:].fillna(0)
def mixm(parts, w, cost):   # 每月拉回；parts 不足 1 的部分為現金
    w = np.array(w, float); E_ = np.log1p(np.array(parts)); c0 = 1 - w.sum(); W_, cw = w.copy(), c0; o = np.empty(E_.shape[1])
    for u, v in zip(st2[:-1], st2[1:]): c = (np.abs(W_ - w) * cost).sum(); g = np.exp(np.cumsum(E_[:, u:v], 1)); e = (1 - c) * (w @ g + c0); o[u:v] = np.r_[e[0], e[1:] / e[:-1]] - 1; W_ = w * g[:, -1]; t = W_.sum() + c0; W_ = W_ / t
    return o
RR['籃子'] = mixm(RR[['黃金', '美債20年', '美股S&P500']].to_numpy().T, (1 / 3,) * 3, .0015); ET = list(RR.columns)
B = {'X1＋SP': A['X1 50＋SP 50'][:, S0:], 'X1＋定版': A['X1 50＋定版 50'][:, S0:], '三者各1/3': A['三者各 1/3'][:, S0:]}; ONE = {'X1': A['X1 單獨'][:, S0:], 'SP': N['SP'][:, S0:], '定版': A['定版單獨'][:, S0:]}; mk2 = mk[S0:]
E1, E2 = YY <= 2020, YY > 2020; AL = np.ones(len(YY), bool); SGM = (('全', AL), ('17–20', E1), ('21–24', E2)); L = lambda x: np.log1p(x)
wk = lambda x: L(x)[:len(x) // 5 * 5].reshape(-1, 5).sum(1); wY = YY[:len(YY) // 5 * 5].reshape(-1, 5)[:, 0]; mn = lambda x: np.array([L(x)[a:b].sum() for a, b in zip(st2[:-1], st2[1:])]); mY = YY[st2[:-1]]
print('\n一、ETF 自己（年化／波動／最大回撤／夏普）'); [print(f'  {k}：' + '｜'.join('{} {:.1%}／{:.1%}／{:.1%}／{:.2f}'.format(g, *(lambda q: (q[0], q[2], q[1], q[3]))(met(RR[k].to_numpy()[m]))) for g, m in SGM)) for k in ET]
print('\n二、週相關（17–20｜21–24）與月相關（全）'); CO = {}
for k in ET:
    e = RR[k].to_numpy(); row = []
    for n, a in list(ONE.items()) + [('X1＋SP', B['X1＋SP']), ('三者', B['三者各1/3']), ('大盤', mk2[None])]: r = a.mean(0); c = [np.corrcoef(wk(e)[m], wk(r)[m])[0, 1] for m in (wY <= 2020, wY > 2020)]; CO[k, n] = c; row.append(f'{n} {c[0]:+.2f}｜{c[1]:+.2f}（月 {np.corrcoef(mn(e), mn(r))[0, 1]:+.2f}）')
    print(f'  {k}：' + '、'.join(row))
def segs(r, th):
    e = np.cumprod(1 + r); o = []; i = 0; pk = np.maximum.accumulate(np.r_[1, e])[1:]; u = e / pk - 1; under = u < -1e-9; j = 0
    while j < len(e):
        if not under[j]: j += 1; continue
        k = j
        while k < len(e) and under[k]: k += 1
        b = j + int(np.argmin(u[j:k])); 
        if u[b] <= th: o.append((j - 1, b, u[b]))
        j = k
    return o
base = B['X1＋SP'].mean(0); SE = segs(base, -.08); print('\n三、X1＋SP（平均路徑）回撤 ≥8% 的段，高點→低點各標的報酬（%）'); T_ = []
for a, b, u in SE: T_.append(dict(起=str(dd_[max(a, 0)])[:10], 低=str(dd_[b])[:10], 組合=u * 100, 大盤=(np.prod(1 + mk2[a + 1:b + 1]) - 1) * 100, **{k: (np.prod(1 + RR[k].to_numpy()[a + 1:b + 1]) - 1) * 100 for k in ET}))
T_ = pd.DataFrame(T_); print(T_.round(1).to_string(index=False)); print('  平均', T_[ET].mean().round(1).to_dict(), '\n  為正比例', (T_[ET] > 0).mean().round(2).to_dict())
mb = mn(base); w_ = np.argsort(mb)[:int(round(len(mb) * .15))]; print(f'\n  組合最差 {len(w_)} 個月（平均 {np.expm1(mb[w_]).mean():.1%}）ETF 平均：', {k: f'{np.expm1(mn(RR[k].to_numpy())[w_]).mean():+.1%}' for k in ET}); bd = base < -.02; print(f'  組合單日跌 >2%（{bd.sum()} 日）當日與隔日合計：', {k: f'{(RR[k].to_numpy()[bd] + np.r_[RR[k].to_numpy()[1:], 0][bd]).mean():+.2%}' for k in ET})
print('\n四、70% 策略＋30%（現金 或 ETF）：年化／最大回撤／夏普／Calmar（100 路徑中位）'); D_S = {}
def mm(a, e, m, z=False): x = e - e[m].mean() if z else e; return np.median([met(mixm([r, x], (.7, .3), .0015)[m]) for r in a], 0)[[0, 1, 3, 4]]
for n, a in B.items():
    cash = {g: np.median([met(mixm([r], (.7,), .0015)[m]) for r in a], 0)[[0, 1, 3, 4]] for g, m in SGM}; print(f' {n}＋現金：' + '｜'.join('{} {:.1%}／{:.1%}／{:.2f}／{:.2f}'.format(g, *cash[g]) for g in cash))
    for k in ET:
        e = RR[k].to_numpy(); q = {g: mm(a, e, m) for g, m in SGM}; z = {g: mm(a, e, m, True) for g, m in SGM}; D_S[n, k] = {g: (q[g] - cash[g], z[g] - cash[g]) for g in q}
        print(f'   ＋{k}：' + '｜'.join('{} {:.1%}／{:.1%}／{:.2f}／{:.2f}'.format(g, *q[g]) for g in q) + f'　[ETF 報酬歸零：全期夏普 {z["全"][2] - cash["全"][2]:+.2f}、回撤 {(z["全"][1] - cash["全"][1]) * 100:+.1f} 點]')
print('\n五、判準（X1＋SP）')
for k in ET:
    c = CO[k, 'X1＋SP']; o1 = max(map(abs, c)) <= .2; o2 = T_[k].mean() >= 0 and (T_[k] > 0).mean() > .5; x = D_S['X1＋SP', k]; o3 = all(x[g][0][2] >= .05 and x[g][0][1] >= -.01 for g in ('17–20', '21–24')); print(f'  {k}：①{"✓" if o1 else "✗"} ②{"✓" if o2 else "✗"} ③{"✓" if o3 else "✗"}（夏普 ' + '／'.join(f'{x[g][0][2]:+.2f}' for g in ('17–20', '21–24')) + '；回撤 ' + '／'.join(f'{x[g][0][1] * 100:+.1f} 點' for g in ('17–20', '21–24')) + f'）→ {"值得登記" if o1 and o2 and o3 else "可減震但不加分" if o1 and o2 else "沒用"}')
rg = np.random.default_rng(5); print('\n六、夏普差的 60 日塊抽樣 95%（全期，X1＋SP 平均路徑）')
c0 = mixm([base], (.7,), .0015); sh = lambda r: r.mean() / r.std() * 252 ** .5
for k in ET:
    e0 = mixm([base, RR[k].to_numpy()], (.7, .3), .0015); v = [sh(e0[I]) - sh(c0[I]) for I in (((rg.integers(0, len(base), len(base) // 60 + 1)[:, None] + np.arange(60)) % len(base)).ravel()[:len(base)] for _ in range(2000))]; print(f'  {k} {sh(e0) - sh(c0):+.2f}（{np.quantile(v, .025):+.2f}～{np.quantile(v, .975):+.2f}）>0 {np.mean(np.array(v) > 0):.0%}')
