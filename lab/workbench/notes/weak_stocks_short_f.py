# 觀察 O-220 第六段（使用者 2026-12-31：「單看空反向的年化與回撤」；描述，不改判定、不提名）
#   只空 SP 反面，不做多任何東西；空單名目＝當時權益 1 倍，每月名單日重設（月中讓部位自然漂移），成本股票期貨每邊 0.15%、每月全部換倉
#   對照：空台指期（每邊 0.02%）、空股池平均。年化以「有持倉的天數」計；2013～2014 訊號排除＝那兩年空手
#   另附：0.5 倍名目、不計成本、分年、最深回撤起訖、五段大盤下跌期間的損益
#   獨立核對：不用 book()，用第一段的每月開盤對開盤報酬連乘，年化應接近
from pathlib import Path
SRC = Path(__file__).with_name('weak_stocks_short_c.py').read_text(encoding='utf-8'); exec(SRC[:SRC.index('W3, W2 = ')])
def short(m, w=1., c=.0015, mn=3, idx=False):      # 每月重設名目＝w×權益；月內 權益＝1−w(v−1)
    r = np.zeros(T); on = np.zeros(T, bool); mo = []
    for a, b in zip(ts, ts[1:] + [None]):
        b = b if b is not None and b - a < 30 else a + 21; b = min(b, T - 2)
        if idx: v = np.r_[1, TR[a + 1:b + 2] / TR[a + 1]]; v[1:] = TR[a + 1:b + 2] / TR[a]; P1 = v
        else:
            j = Q.j[(Q.t == a) & m].to_numpy(); j = j[C_[a + 1, j] > 0]
            if len(j) < mn: continue
            P_ = np.vstack([OA_[a + 1, j], C_[a + 1:b + 1, j], OA_[b + 1, j]]); P_ = pd.DataFrame(P_).ffill().to_numpy(); P1 = (P_ / P_[0]).mean(1)
        e = 1 - w * (P1 - 1) - w * c * np.arange(len(P1)).clip(0, 1); e[-1] -= w * c * P1[-1]; x = e[1:] / e[:-1] - 1
        r[a + 1:b + 1] = (1 + r[a + 1:b + 1]) * (1 + x[:-1]) - 1; r[b + 1] = (1 + r[b + 1]) * (1 + x[-1]) - 1; on[a + 1:b + 2] = True; mo.append((a, e[-1] - 1, P1[-1] - 1))
    return r, on, pd.DataFrame(mo, columns=['t', 'net', 'px']).set_index('t')
def dd(x, D): e = np.r_[1, np.cumprod(1 + x)]; k = e / np.maximum.accumulate(e) - 1; i = int(k.argmin()); p = int(e[:i + 1].argmax()); return k[i] * 100, str(D[max(p - 1, 0)])[:7], str(D[i - 1])[:7]
S = {'空 SP 反面（全部 54 檔）': Q.G3, '空 SP 反面（成交額前 1/3，24 檔）': Q.G3 & (Q.am > 2 / 3), '空 SP 反面＋離高遠（26 檔）': Q.G4, '空 SP 反面（有股票期貨 ≥50 口，5 檔）': Q.G3 & Q.fut, '對照 空股池平均': Q.al}
O = {}; print('只空、名目 1 倍、扣成本｜年化｜最大回撤（起～底）｜夏普｜07–15 年化/回撤｜16–24 年化/回撤｜不計成本年化｜0.5 倍 年化/回撤')
for nm, m in [*S.items(), ('對照 空台指期', None)]:
    k = dict(idx=m is None, c=.0002 if m is None else .0015); r, on, mo = short(m, **k); g, *_ = short(m, **{**k, 'c': 0}); h, *_ = short(m, w=.5, **k); D = days[on]; f = lambda z, p=None: (an(z[on if p is None else on & p]), md(z[on if p is None else on & p])); y = days.year; q = dd(r[on], D); a1, a2, a3 = f(r), f(r, y <= 2015), f(r, y > 2015); O[nm] = (r, on, mo)
    print(f'{nm}｜{a1[0]:+.1f}%｜{q[0]:.1f}%（{q[1]}～{q[2]}）｜{sh(r[on]):+.2f}｜{a2[0]:+.1f}/{a2[1]:.1f}｜{a3[0]:+.1f}/{a3[1]:.1f}｜{f(g)[0]:+.1f}%｜{f(h)[0]:+.1f}/{f(h)[1]:.1f}｜{len(mo)} 月、賺錢月 {(mo.net > 0).mean():.0%}、最差月 {mo.net.min() * 100:+.1f}%（{str(dt[mo.net.idxmin()])[:7]}）、最好月 {mo.net.max() * 100:+.1f}%（{str(dt[mo.net.idxmax()])[:7]}）')
print('\n分年（%，扣成本）'); print(pd.DataFrame({nm: pd.Series(r[on], days[on]).groupby(days[on].year).apply(lambda z: (np.prod(1 + z) - 1) * 100) for nm, (r, on, _) in O.items()}).round(0).T.to_string())
nm = '空 SP 反面（成交額前 1/3，24 檔）'; r, on, mo = O[nm]; mv = pd.Series({t: TR[t + 20] / TR[t] - 1 for t in mo.index}); print('\n大盤當月 漲／跌 時每月淨損益：', '｜'.join(f'{n} 漲 {o.net[mv.reindex(o.index) > 0].mean() * 100:+.2f}%、跌 {o.net[mv.reindex(o.index) <= 0].mean() * 100:+.2f}%' for n, (_, _, o) in O.items() if n != '對照 空台指期'))
xx = xs.reindex(days).to_numpy(); e = np.cumprod(1 + np.nan_to_num(xx)); print('X1＋SP 最深幾段回撤期間，各空單賺賠：')
ep = [('2008-05', '2008-11'), ('2011-05', '2011-12'), ('2015-04', '2015-08'), ('2018-06', '2018-10'), ('2020-01', '2020-03'), ('2021-04', '2021-05'), ('2022-01', '2022-10'), ('2024-07', '2024-08')]
for a, b in ep: p = (days >= a) & (days <= pd.Period(b).end_time); print(f'  {a}～{b}：大盤 {(np.prod(1 + mkd[p]) - 1) * 100:+.0f}%、X1＋SP {(np.prod(1 + np.nan_to_num(xx[p])) - 1) * 100:+.0f}%｜' + '、'.join(f'{n[:16]} {(np.prod(1 + O[n][0][p]) - 1) * 100:+.0f}%' for n in (nm, '空 SP 反面＋離高遠（26 檔）', '對照 空台指期')))
print('\n核對（不用每日帳）：', '｜'.join(f'{n[:18]} 月報酬連乘 {(np.prod(1 + o.net) ** (12 / len(o)) - 1) * 100:+.1f}%、標的自己每月平均 {o.px.mean() * 100:+.2f}%、第一段 r20 平均 {Q[S[n]].groupby("t").r20.mean().mean() * 100:+.2f}%' for n, (_, _, o) in O.items() if n in S))
