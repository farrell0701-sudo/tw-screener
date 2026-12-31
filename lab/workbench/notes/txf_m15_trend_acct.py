"""O-218 補：①照使用者同意的帳戶規則算爆倉（名目＝min(主策略 0.5 倍, 帳戶權益 3 倍)，每次進場重算、不補錢；每個月初各開始一次、走到資料結束）②獨立重算 3天-甲 ③兩段的平常年成本。規則、標準不變。"""
import numpy as np, pandas as pd; from pathlib import Path; import txf_margin as mg
LAB = Path(__file__).resolve().parents[2]; K = pd.read_pickle(LAB / 'cache/m15_trend.pkl'); mdd = lambda e: (e / np.maximum.accumulate(e) - 1).min() * 100
nm = lambda N, m: f'{N}天-{"甲反向" if m == 0 else "乙回吐"}'; pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 220); rows = []
for w in ('all', 'day'):
    for N in (1, 2, 3):
        for m in (0, 1):
            Q, pn, dd, bx = K[w, N, m]; ds = pd.Series(np.arange(len(dd)), dd); ms = [int(g.index[0]) for _, g in pd.Series(dd).groupby(pd.Series(dd).dt.to_period('M'))][:-6]
            for tag, v, q in (('B只做空', pn[1], Q[Q.sd < 0]), ('A多空', pn.sum(0), Q)):
                q = q[q.d0 >= dd[0]]; i0 = ds.reindex(q.d0).to_numpy(); L, mc, mc15, bu15 = [], 0, 0, 0
                for s in ms:   # 逐筆：最低權益與追繳
                    mainv = np.cumprod(1 + bx[s:]); e = .2; lo = 1.
                    for a, r, ww, sd in zip(i0, q.r, q.w, q.sd):
                        if a < s: continue
                        nt = min(.5 * (mainv[a - s - 1] if a > s else 1.), 3 * e); low = e + nt * ww; lo = min(lo, low / .2); need = nt * (1 - sd * ww); mc += low < need * mg.MM; mc15 += low < need * mg.MM * 1.5; bu15 += low < .25 * need * mg.IM * 1.5; e += nt * r
                    L.append(lo)
                M = np.r_[1, np.cumprod(1 + bx)]; e = .2; E = [e]
                for d in range(len(bx)): e += min(.5 * M[d], 3 * e) * v[d]; E.append(e)
                tot = M + np.array(E); r = np.diff(tot) / tot[:-1]; c = M + .2; rc = np.diff(c) / c[:-1]; sh = lambda z: z.mean() / z.std() * 246 ** .5; rows.append(dict(資料={'all': '17-20', 'day': '11-16'}[w], 規則=nm(N, m), 型=tag, 最慘起點剩=min(L) * 100, 追繳=mc, 保證金高5成追繳=mc15, 爆倉=bu15, 期末帳戶=E[-1] / .2 * 100, 總回撤=mdd(tot), 放現金回撤=mdd(c), 夏普=sh(r), 放現金夏普=sh(rc), 期末總資金=tot[-1], 放現金期末=c[-1]))
print('① 帳戶規則（起始 20%、名目上限 0.5 倍主策略且 3 倍權益、不補錢）'); print(pd.DataFrame(rows).round(2).to_string(index=False))
print('\n③ 平常年（X1＋SP 當年回撤 <10%：2012、2013、2016、2017、2019）名目 0.5 倍平均損益，占主策略 %')
for N in (1, 2, 3):
    for m in (0, 1):
        o = {}
        for tag, f in (('B只做空', lambda p: p[1]), ('A多空', lambda p: p.sum(0))):
            z = []
            for w, ys in (('day', (2012, 2013, 2016)), ('all', (2017, 2019))): Q, pn, dd, bx = K[w, N, m]; y = dd.year.to_numpy(); z += [f(pn)[y == a].sum() * 50 for a in ys]
            o[tag] = round(float(np.mean(z)), 1)
        print(' ', nm(N, m), o)
# ② 獨立重算 3天-甲（逐根、只用分鐘檔與結算日表，不共用任何函式；跨換月用同合約價差銜接）
TW = '/home/claude/tw-data/staged/TaiwanFuturesTX1min/'; s = pd.read_parquet('/home/claude/tw-data-v1.1.1/staged/TaiwanFuturesFinalSettlementPrice/all.parquet'); s = s[(s.futures_id == 'TX') & s.contract_month.astype(str).str.fullmatch(r'\d{6}')]; EX = {str(a): pd.Timestamp(str(b)[:10]) for a, b in zip(s.contract_month, s.date)}
x = pd.concat([pd.read_parquet(TW + f'{y}.parquet') for y in range(2017, 2021)]); x = x[(x.trade_date >= '2017-05-15') & (x.trade_date <= '2020-12-31')].sort_values('ts'); x['e'] = x.contract_date.map(EX); near = x[x.e > x.trade_date].groupby('trade_date').e.min(); con = {d: e.strftime('%Y%m%d') for d, e in near.items()}; x['k'] = x.e.dt.strftime('%Y%m%d'); cl = x.groupby(['trade_date', 'k']).close.last(); g = x[x.k == x.trade_date.map(con)].reset_index(drop=True); D = list(near.index); fac = [1.]
for a, b in zip(D[:-1], D[1:]): fac.append(fac[-1] * (cl[a, con[a]] / cl[a, con[b]] if con[a] != con[b] else 1))
fa = dict(zip(D, fac)); mult = g.trade_date.map(fa).to_numpy(float); m_ = (g.ts.dt.hour * 60 + g.ts.dt.minute).to_numpy(); nt = (g.session == 'night').to_numpy(); slotk = np.where(nt, np.minimum(((m_ - 900) % 1440) // 15, 55), 56 + np.minimum((m_ - 525) // 15, 19)); g['g'] = pd.factorize(pd.Series(g.trade_date.astype(str)) + '|' + pd.Series(slotk).astype(str))[0]; O = g.open.to_numpy(float) * mult
B = pd.DataFrame(dict(h=g.high.to_numpy(float) * mult, l=g.low.to_numpy(float) * mult, c=g.close.to_numpy(float) * mult, g=g.g)).groupby('g').agg(h=('h', 'max'), l=('l', 'min'), c=('c', 'last'), n=('c', 'size')); last = np.cumsum(B.n.to_numpy()) - 1; h, l, c = B.h.to_numpy(), B.l.to_numpy(), B.c.to_numpy(); pos = 0; res = []; raw = g.open.to_numpy(float); td = g.trade_date.to_numpy(); dl = {}
for t in range(228, len(c) - 2):
    if t < 5 * 76: continue
    new = pos; H, L_ = h[t - 228:t].max(), l[t - 228:t].min(); hx, lx = h[t - 114:t].max(), l[t - 114:t].min()
    if pos > 0 and c[t] < lx or pos < 0 and c[t] > hx: new = 0
    if new <= 0 and c[t] > H: new = 1
    elif new >= 0 and c[t] < L_: new = -1
    if new != pos:
        i = last[t] + 1; cst = 1.8 / raw[i] + 2e-5
        if pos: res.append((pos, pos * (O[i] / en[0] - 1) - cst - en[1])); 
        if new: en = (O[i], cst)
        pos = new
z = np.array(res); Q = K['all', 3, 0][0]; print('\n② 獨立重算 3天-甲：', len(z), '筆、合計（未扣換月）', round(z[:, 1].sum() * 100, 2), '、空單', int((z[:, 0] < 0).sum()), round(z[z[:, 0] < 0, 1].sum() * 100, 2), '｜主程式', len(Q), '筆、合計', round(Q.r.sum() * 100, 2), '、空單', int((Q.sd < 0).sum()), round(Q[Q.sd < 0].r.sum() * 100, 2))
