# 觀察 O-223：「只要有合理的同質做空策略都能減少回撤」（使用者 2027-01-01）——贏不贏得過「多留現金」？X1 單做、X1＋SP 各半兩邊都看
# 【執行前覆盤，寫於看結果之前】
#   反駁：任何和主策略正相關的東西拿來空，都會降低波動和回撤；多留現金也會，而且沒有成本。所以要比「同樣年化時，誰的回撤淺、夏普高」
#   已知（O-220，每日補錢口徑）：空股池平均 0.5 倍 1.80／−16.9／18.9、空台指期 1.68／−14.3／20.4、空 SP 反面 2.19／−14.0／25.0、放現金 1.71／−19.1／25.8 → 半盲；新的是「同質配對」、X1 單做、同年化現金對照、反向 ETF
# 資料：放空籃奇數、名單 2007～2024-11、排除 2013～2014；主策略 X1、X1＋SP（各半）用全部代碼每日序列（樣本內、已用過）；保留集不看
# 做空籃（名單日 +1 開盤換；成本每邊 0.15%，台指期 0.02%）：
#   ①台指期 ②股池平均 ③同質：每檔主策略持股（奇數）配 3 檔同波動＋同成交額、不在名單內的股票 ④同質＋弱：同樣配對，但只從 SP 反面裡挑 2 檔 ⑤SP 反面（成交額前 1/3，M-501 版）
#   名目 0.2、0.5 倍；帳戶每年初調回總資金 1/6、上限 3 倍（同 M-501）
# 標準「贏過多留現金」：同年化的現金版比較，①夏普高 ≥0.10、兩期皆 >0 ②最大回撤淺 ≥2 點 ③追繳 0 日。三項全過才算
# 附：30 萬做得到的工具＝反向 ETF 00632R（可買零股、不用保證金）：主策略 80%＋00632R 20% vs 主策略 80%＋現金 20%（每年初調回；2014-11～2024-11）
# 事前預期：①②③ 都不過 85%；④⑤ 0.2 倍過 70%；④ 比 ⑤ 好 40%；反向 ETF 不過 90%
from pathlib import Path
SRC = Path(__file__).with_name('weak_stocks_timed.py').read_text(encoding='utf-8'); exec(SRC[:SRC.index("S, A, B, sig = state(); L = legs(W2)")]); ATR = f_('atrp', n=20); XD = pd.read_pickle(Path(__file__).resolve().parents[2] / 'cache/x1sp_daily.pkl').reindex(pd.DatetimeIndex(dt[:T])).fillna(0); ALL, NO = np.ones(T, bool), np.zeros(T, bool); Y = days[st:END + 1].year.to_numpy(); P3 = [np.ones(len(Y), bool), Y <= 2015, Y > 2015]
def matched(hold, cand, k):
    o = pd.Series(False, index=Q.index)
    for t, q in Q.groupby('t'):
        a, b = rk(ATR[t, q.j]), q.am.to_numpy(); u, c = np.nonzero(q[hold].to_numpy() & np.isfinite(a))[0], np.nonzero(q[cand].to_numpy() & ~q[hold].to_numpy() & np.isfinite(a))[0]
        if len(u) and len(c) >= k: ix = np.unique(np.argsort(np.abs(a[u][:, None] - a[c]) + np.abs(b[u][:, None] - b[c]), 1)[:, :k]); o.loc[q.index[c[ix]]] = True
    return o
Q['XS'] = Q.X1 | Q.SPn
def cash(k):
    M, C, t, yy = k, 1 - k, [], None; y = days.year.to_numpy()
    for d in range(st, END + 1):
        if y[d] != yy: s = M + C; M, C = s * k, s * (1 - k); yy = y[d]
        M *= 1 + main[d]; t.append(M + C)
    t = np.array(t); return np.diff(np.r_[1., t]) / np.r_[1., t[:-1]]
def same(a):      # 年化等於 a 的現金版
    lo, hi = 0., 1.
    for _ in range(30): k = (lo + hi) / 2; lo, hi = (k, hi) if an(cash(k)) < a else (lo, k)
    return k, cash(k)
F3 = lambda r: f'{sh(r):.2f}／{md(r):.1f}%／{an(r):+.1f}%'; nl = legs(Q.G3)[3:]; Lx = (mkd, np.zeros(T), mkd, *nl); RES = {}
for mn, hold in (('X1', 'X1'), ('組合', 'XS')):
    main = XD[mn].to_numpy(); m3, m4 = matched(hold, 'al', 3), matched(hold, 'G3', 2); B = {'①台指期': (Lx, .0002, None), '②股池平均': (legs(Q.al), .0015, Q.al), '③同質（隨便挑）': (legs(m3), .0015, m3), '④同質＋弱': (legs(m4), .0015, m4), '⑤SP 反面': (legs(W2), .0015, W2)}
    print(f'\n═══ 主策略 {"X1 單做" if mn == "X1" else "X1＋SP 各半"}（夏普／回撤／年化）｜100% {F3(cash(1.))}｜83%＋現金 17% {F3(cash(5 / 6))}\n做空籃｜每月檔數｜和主策略日相關｜籃子自己年化｜名目｜搭配後｜同年化的現金版（投入比例）｜夏普差（07–15／16–24）｜回撤差｜追繳｜標準')
    for n, (L, c, m) in B.items():
        g = (np.arange(T) >= st) & (np.arange(T) <= END) & L[4]; full = np.where(L[3], (1 + L[1]) * (1 + L[2]) - 1, L[0]) if m is not None else mkd
        for w in (.2, .5):
            r, mc, _ = acct(ALL, L, w, c); k, q = same(an(r)); d_ = [sh(r[p]) - sh(q[p]) for p in P3]; ok = [d_[0] >= .10 and min(d_[1:]) > 0, md(r) >= md(q) + 2, mc == 0]; RES[mn, n, w] = (r, q); print(f'{n}｜{m.sum() / Q.t.nunique() if m is not None else 1:.0f}｜{np.corrcoef(full[g], main[g])[0, 1]:.2f}｜{an(full[g]):+.1f}%｜{w}｜{F3(r)}｜{F3(q)}（{k:.0%}）｜{d_[0]:+.2f}（{d_[1]:+.2f}／{d_[2]:+.2f}）｜{md(r) - md(q):+.1f}｜{mc}｜{"".join("✓" if x else "✗" for x in ok)}')
# 反向 ETF
import glob
e = pd.concat([pd.read_parquet(p, filters=[('stock_id', '==', '00632R')]) for p in sorted(glob.glob(TT_ + 'TaiwanStockPriceAdj/*.parquet')) if p[-12:-8].isdigit() and 2014 <= int(p[-12:-8]) <= 2024]); e = e.assign(date=pd.to_datetime(e.date)).drop_duplicates('date').set_index('date').sort_index().close.astype(float)[:'2024-11-22']; e = e[e > 0]; i0 = int(days.searchsorted(e.index[0])) + 1; er = e.reindex(days).ffill().pct_change().fillna(0).to_numpy(); print(f'\n反向 ETF 00632R：{str(e.index[0])[:10]} 起、{len(e)} 天；和大盤日相關 {np.corrcoef(er[i0:END + 1], mkd[i0:END + 1])[0, 1]:.2f}；自己年化 {an(er[i0:END + 1]):+.1f}%、大盤 {an(mkd[i0:END + 1]):+.1f}%')
def mix(a, c2):
    M, C, t, yy = 1 - a, a, [], None; y = days.year.to_numpy()
    for d in range(i0, END + 1):
        if y[d] != yy: s = M + C; C = s * a; M = s - C; yy = y[d]
        M *= 1 + main[d]; C *= 1 + c2[d]; t.append(M + C)
    t = np.array(t); return np.diff(np.r_[1., t]) / np.r_[1., t[:-1]]
for mn in ('X1', '組合'):
    main = XD[mn].to_numpy(); z = np.zeros(T); r = mix(.2, er); lo, hi = 0., 1.
    for _ in range(30): k = (lo + hi) / 2; lo, hi = (k, hi) if an(mix(k, z)) > an(r) else (lo, k)
    print(f'  {"X1" if mn == "X1" else "X1＋SP"}：80%＋反向 ETF 20% {F3(r)}｜80%＋現金 20% {F3(mix(.2, z))}｜同年化現金版（投入 {1 - k:.0%}）{F3(mix(k, z))}')
