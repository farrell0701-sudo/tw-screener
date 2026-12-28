"""O-209：日盤前 15 分鐘高低點突破後「拉回到線」才進場（使用者 2026-12-29 規則）
【執行前覆盤，寫於看本規則任何結果之前】
使用者原文：日盤開盤前 15 分 K 收盤後標記高低點；突破高點後拉回高點進場多，跌破低點後拉回進場空；停損為標記低點（空單為標記高點）；停利測 抱到 13:45、1R、2R。
解讀：「開盤前 15 分 K」＝開盤後第一根 15 分 K（08:45～09:00）；08:45 以前夜盤已收，沒有 K 棒。
查舊：O-201 測過「突破就追」（同資料；前 15 分＋停損：1,471 次、毛 +0.031%、淨 −0.016%、毛夏普 0.85、淨 −0.45）；O-205（均線突破回測）與 O-206（突破後第一次回到線）都沒用。拉回進場沒測過日內開盤區間。
反證先講：拉回進場會漏掉「突破後一路走、不回頭」的日子——那些正是最賺的；而突破失敗的日子一定會拉回 → 進場的日子偏向失敗的突破。
資料：TX 日盤 1 分鐘 K，**只讀 2011～2016（探索）**；2017～2024-11-24 不讀。合約、補值與 O-201 相同（直接沿用其載入程式）。出場「13:45」用 13:44 那一分鐘的收盤（之後停止交易）。
定義（主規則）：HH、LL＝08:45～08:59 的最高、最低。突破＝之後任一根 15 分 K 收盤 > HH（空單 < LL）。拉回＝突破那根收完後，價格第一次 ≤ HH（空單 ≥ LL），掛在線上成交，跳空用該分鐘開盤價；最晚 13:29 進場。停損＝另一端；同一分鐘先算停損；停損跳空用開盤價。R＝進場價到停損的距離。每天最多一筆、1 倍、不留倉。
成本：來回 3.6 點＋期交稅十萬分之四（當時約 0.047%）；另列現在水準 0.020% 的敏感度（不當標準）。
格子（事前列完 7 × 3 種出場＝21 格）：主規則；突破改用 1 分鐘收盤；改用 5 分 K 收盤；區間改 30 分鐘；60 分鐘；要穿過線 1 點才算成交；每個方向各一次（一天最多兩筆）。
對照：A 同一個突破訊號但不等拉回、直接追（3 格）→ 拉回有沒有加分；B 隨機日子（前後 60 日內隨機一天，同一分鐘、同方向、同樣 R%）1,000 次 → 有沒有比亂選日子好。
標準（使用者）：淨夏普 >1.5、與 X1＋SP 相關 <0.40、X1＋SP 最差 10% 週平均 >0。提名另需：勝過 97.5% 隨機日子、前後半皆正、鄰居同號。
事前預期：1R 勝率 48%～52%、2R 33%～38%、抱到收盤 40%～45%；每筆毛 0～+0.03%、淨為負；淨夏普 −1.0～0；拉回輸給直接追 65%；提名機率 2%。"""
import io, contextlib, numpy as np, pandas as pd; from pathlib import Path; from scipy.stats import skew
src = open('txf_intraday_map.py', encoding='utf-8').read().split("P = {}\n")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src.replace('Path(__file__)', "Path('txf_intraday_map.py')"))
assert x.ts.max() < pd.Timestamp('2017-01-01'); pd.set_option('display.width', 270); pd.set_option('display.unicode.east_asian_width', True)
B = pd.read_pickle(LAB / 'cache/x1sp_daily.pkl')['組合'].reindex(days).fillna(0).to_numpy(); wk = pd.Series(days).dt.to_period('W').astype(str).to_numpy(); w = lambda v: pd.Series(np.log1p(v)).groupby(wk).sum(); bw = w(B); worst = bw <= bw.quantile(.1); sh = lambda v: v.mean() / v.std() * 246 ** .5; eq = lambda v: np.cumprod(1 + v); mdd = lambda v: (eq(v) / np.maximum.accumulate(np.r_[1, eq(v)])[1:] - 1).min(); hf = np.asarray(days.year <= 2013); OK = np.isfinite(C[:, 0]) & np.isfinite(END)
def exit_(d, m, s, p, st, tgt):                                       # 回傳出場價、出場分鐘、原因
    o, h, l = O[d], H[d], L[d]
    if s * ((l[m] if s > 0 else h[m]) - st) <= 0: return st, m, '停損'
    for t in range(m + 1, 300):
        if s * (o[t] - st) <= 0: return o[t], t, '停損'
        if s * ((l[t] if s > 0 else h[t]) - st) <= 0: return st, t, '停損'
        if tgt is not None:
            if s * (o[t] - tgt) >= 0: return o[t], t, '停利'
            if s * ((h[t] if s > 0 else l[t]) - tgt) >= 0: return tgt, t, '停利'
    return C[d, 299], 299, '收盤'
def signals(n0=15, bar=15, thru=0., pull=True, both=False):
    out = []; miss = []
    for d in np.nonzero(OK)[0]:
        HH, LL = H[d, :n0].max(), L[d, :n0].min(); k = n0 + bar - 1; done = set(); fr = 0
        if not HH > LL: continue
        while k < 285:
            c = C[d, k]; s = 1 if c > HH else -1 if c < LL else 0
            if s == 0 or s in done or k < fr: k += bar; continue
            ln, st = (HH, LL) if s > 0 else (LL, HH)
            if pull:
                q = np.nonzero(s * ((L[d, k + 1:285] if s > 0 else H[d, k + 1:285]) - ln) <= -thru)[0]
                if not len(q): miss.append((d, k + 1, s, O[d, k + 1], st)); break
                m = k + 1 + int(q[0]); p = O[d, m] if s * (O[d, m] - ln) <= 0 else ln
                if s * (p - st) <= 0: break
            else: m = k + 1; p = O[d, m]
            out.append((d, m, s, p, st)); done.add(s)
            if not both or len(done) == 2: break
            fr = exit_(d, m, s, p, st, None)[1]; k += bar
    return out, miss
def run(sg, rr):
    r = []
    for d, m, s, p, st in sg: e, t, why = exit_(d, m, s, p, st, None if rr is None else p + s * rr * abs(p - st)); r.append((d, s, s * (e / p - 1), abs(p - st) / p, why, t - m, m, 3.6 / p + 4e-5))
    return pd.DataFrame(r, columns='d s g R why hold m c'.split())
EX_ = (('抱到收盤', None), ('1R', 1), ('2R', 2)); rng = np.random.default_rng(209)
def rnd(T, sg, rr, n_=1000):
    z = []; dd = np.array([q[0] for q in sg]); 
    for _ in range(n_):
        j = np.clip(dd + rng.integers(1, 61, len(dd)) * rng.choice([-1, 1], len(dd)), 0, n - 1); g = []
        for (d, m, s, p, st), k in zip(sg, j):
            if not OK[k]: continue
            q = O[k, m]; R_ = abs(p - st) / p * q; e = exit_(k, m, s, q, q - s * R_, None if rr is None else q + s * rr * R_)[0]; g.append(s * (e / q - 1))
        z.append(np.mean(g))
    return np.array(z) * 100
def row(nm, ex, T, z=None):
    net = (T.g - T.c).to_numpy(); day = lambda v: np.bincount(T.d, v, n); G, N_ = day(T.g.to_numpy()), day(net); now = day((T.g - (3.6 / 22000 + 4e-5)).to_numpy()); y = hf[T.d]; Rm = (T.g / T.R).to_numpy()
    return dict(規則=nm, 停利=ex, 次=len(T), 勝率毛=(T.g > 0).mean() * 100, 勝率淨=(net > 0).mean() * 100, 停損率=(T.why == '停損').mean() * 100, 每筆R=Rm.mean(), 每筆毛=T.g.mean() * 100, t=T.g.mean() / T.g.std() * len(T) ** .5, 每筆淨=net.mean() * 100, 多毛=T.g[T.s > 0].mean() * 100, 空毛=T.g[T.s < 0].mean() * 100, 勝隨機=(z < T.g.mean() * 100).mean() * 100 if z is not None else np.nan, 毛夏普=sh(G), 淨夏普=sh(N_), 現在成本夏普=sh(now), 前半淨=net[y].mean() * 100, 後半淨=net[~y].mean() * 100, 年化=(eq(N_)[-1] ** (246 / n) - 1) * 100, 回撤=mdd(N_) * 100, 偏態=skew(net), 相關=np.corrcoef(N_, B)[0, 1], 最差週=np.expm1(w(N_)[worst]).mean() * 100)
if __name__ == '__main__':
    rows = []; KP = {}
    for nm, kw in (('主規則 拉回進場', {}), ('突破用1分收盤', dict(bar=1)), ('突破用5分K', dict(bar=5)), ('區間30分', dict(n0=30)), ('區間60分', dict(n0=60)), ('穿過1點才成交', dict(thru=1.)), ('每方向各一次', dict(both=True)), ('對照A 不等拉回直接追', dict(pull=False))):
        sg, ms = signals(**kw)
        for ex, rr in EX_: T = run(sg, rr); KP[nm, ex] = (T, sg, ms); rows.append(row(nm, ex, T, rnd(T, sg, rr) if nm.startswith('主') else None))
    R = pd.DataFrame(rows); print('交易日', int(OK.sum()), '成本中位 %.3f%%' % (KP['主規則 拉回進場', '1R'][0].c.median() * 100)); print(R.round(3).to_string(index=False))
    T, sg, ms = KP['主規則 拉回進場', '抱到收盤']; dr = KP['對照A 不等拉回直接追', '抱到收盤'][0]; a = dr[dr.d.isin(T.d)]; b = dr[dr.d.isin([q[0] for q in ms])]
    print(f'\n有突破 {len(dr)} 天：有拉回 {len(a)}（{len(a) / len(dr):.0%}）、沒拉回 {len(b)}｜直接追抱到收盤 毛：有拉回的日子 {a.g.mean() * 100:+.3f}%（勝率 {(a.g > 0).mean():.0%}）、沒拉回的日子 {b.g.mean() * 100:+.3f}%（勝率 {(b.g > 0).mean():.0%}）'); print('R（停損距離）中位 %.2f%%、25～75%% %.2f～%.2f%%；成本占 R 中位 %.0f%%；進場時間中位 %s；持有分鐘中位' % (T.R.median() * 100, T.R.quantile(.25) * 100, T.R.quantile(.75) * 100, (T.c / T.R).median() * 100, str(pd.Timestamp('2000-01-01 08:45') + pd.Timedelta(minutes=int(T.m.median())))[11:16]), {e: int(KP['主規則 拉回進場', e][0].hold.median()) for e, _ in EX_})
    for e, _ in EX_: T = KP['主規則 拉回進場', e][0]; net = (T.g - T.c) * 100; q = (T.g / T.R); print(e, '出場', T.why.value_counts(normalize=True).round(2).to_dict(), '｜賺的平均 %.2fR、賠的平均 %.2fR｜最長連賠 %d' % (q[q > 0].mean(), q[q <= 0].mean(), max(map(len, ''.join('1' if v < 0 else '0' for v in net).split('0')))), '｜分年淨%', {int(y): round(float(net[days.year[T.d] == y].sum()), 1) for y in range(2011, 2017)})
    T = KP['主規則 拉回進場', '抱到收盤'][0]; tq = np.ceil(T.R.rank(pct=True) * 3); print('依區間大小三等分（觀察）', {e: [round(float(KP['主規則 拉回進場', e][0].g[tq == k].mean() * 100), 3) for k in (1, 2, 3)] for e, _ in EX_}, '每筆毛%（小→大）')
    for i in (5, 700): d, m, s, p, st = sg[i]; t = KP['主規則 拉回進場', '2R'][0].iloc[i]; f = lambda k: str(pd.Timestamp('2000-01-01 08:45') + pd.Timedelta(minutes=int(k)))[11:16]; print('抽查', str(days[d])[:10], '多' if s > 0 else '空', '區間', H[d, :15].max(), L[d, :15].min(), '15分收', [float(C[d, k]) for k in range(29, 90, 15)], '進', f(m), p, '停損', st, '2R', t.why, f(m + t.hold), f'{t.g * 100:+.2f}%')
