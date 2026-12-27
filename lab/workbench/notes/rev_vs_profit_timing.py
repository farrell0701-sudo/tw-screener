# 觀察 O-158：月營收 vs 季獲利——誰先反映在股價；內部人都即時知道的話，公布前應該都已先動（使用者看法）
# 事前寫定（描述）：
#   意外＝和自己近期比：月營收 年增 − 前 3 個月年增平均；季獲利 G_q − G_{q−1}（G 同 O-157）；季營收 年增_q − 年增_{q−1}。只用橫斷面排名
#   利潤率部分＝獲利意外排名，扣掉同季營收意外與營收年增水準（橫斷面迴歸殘差）＝財報前沒有公開數字的部分
#   窗：A 期間開始前（同長度）、B 期間內（一定沒公布）、C 期末→法定期限（可能已公布，混合）、D 期限隔日開盤→20／60 日
#   「有人先知道」＝B 段高 1/5 − 低 1/5 > 0、95% 不含 0、兩期同號；「都已反映」＝D 段接近 0。每日幅度＝差距 ÷ 天數，兩種資料才可比
#   資料：奇數、2007～2024-11-24、股池＝期間開始時的 U、每期 ≥100 檔、年區塊 95%
from pathlib import Path
s = Path(__file__).with_name('profit_lead_lag.py').read_text(encoding='utf-8'); exec(s[:s.index("rk = lambda v")])
rk = lambda v: pd.Series(v).rank(pct=True).to_numpy(); rg = np.random.default_rng(158); DAY = lambda q: int(dt.searchsorted(pd.Timestamp(q).normalize(), side='right')) - 1
m = pd.read_parquet(M120.TWD / 'derived' / 'month_revenue.parquet'); m = m[m.security_key.isin(set(keys))]; m['p'] = pd.PeriodIndex(year=m.revenue_year, month=m.revenue_month, freq='M') if False else pd.PeriodIndex([f'{a}-{b:02d}' for a, b in zip(m.revenue_year, m.revenue_month)], freq='M')
mi = pd.period_range('2005-01', '2024-10', freq='M'); MR = m.pivot_table(index='p', columns='security_key', values='revenue', aggfunc='last').reindex(index=mi, columns=keys).to_numpy(float); Y = np.full_like(MR, np.nan); Y[12:] = np.where(MR[:-12] > 0, MR[12:] / np.where(MR[:-12] > 0, MR[:-12], 1) - 1, np.nan); Y = np.clip(Y, -1, 5)
SM = np.full_like(Y, np.nan); [SM.__setitem__(i, Y[i] - Y[i - 3:i].mean(0)) for i in range(15, len(Y))]; SG, SR = G * np.nan, G * np.nan; SG[1:] = G[1:] - G[:-1]; RC = np.clip(RG, -1, 5); SR[1:] = RC[1:] - RC[:-1]
def ev(kind):
    out = []
    P = [(DAY(mi[i - 1].end_time), DAY(mi[i].end_time), DAY(mi[i + 1].start_time + pd.Timedelta(days=9)) if i + 1 < len(mi) else T, i, mi[i].year) for i in range(24, len(mi) - 1)] if kind == 'rev' else [(en[i - 1], en[i], DAY(dl(qi[i])), i, qi[i].year) for i in range(16, len(qi))]
    for s_, e, a, i, y in P:
        if y < 2007 or a + 1 >= T: continue
        x = {'月營收意外': SM[i], '月營收年增': Y[i]} if kind == 'rev' else {'季獲利意外': SG[i], '季獲利年增': G[i], '季營收意外': SR[i], '季營收年增': RC[i]}; j = np.nonzero(U[s_] & odd & np.all([np.isfinite(v) for v in x.values()], 0))[0]
        if len(j) < 100: continue
        x = {k: rk(v[j]) for k, v in x.items()}
        if kind != 'rev': A = np.column_stack([np.ones(len(j)), x['季營收意外'], x['季營收年增']]); r = x['季獲利意外']; x['利潤率部分（扣掉營收）'] = rk(r - A @ np.linalg.lstsq(A, r, rcond=None)[0])
        w = {'A': Cf[s_, j] / Cf[2 * s_ - e, j] - 1, 'B': Cf[e, j] / Cf[s_, j] - 1, 'C': Cf[a, j] / Cf[e, j] - 1}
        for h in (20, 60):
            if a + 1 + h < T: w[f'D{h}'] = op(a + 1 + h, j) / op(a + 1, j) - 1
        for k, v in x.items():
            o = dict(k=k, y=y, n=len(j), dA=e - s_, dB=e - s_, dC=a - e, dD20=20, dD60=60)
            for c, z in w.items(): o[c] = np.nanmean(z[v > .8]) - np.nanmean(z[v <= .2]); o['i' + c] = pd.Series(v).corr(pd.Series(z).rank())
            out.append(o)
    return pd.DataFrame(out)
def ci(v, y): d_ = pd.DataFrame(dict(v=v, y=y)).dropna(); M = d_.groupby('y').v.agg(['sum', 'size']).to_numpy(); z = np.array([M[ix].sum(0) for ix in rg.integers(0, len(M), (4000, len(M)))]); return np.percentile(z[:, 0] / z[:, 1], [2.5, 97.5])
F = pd.concat([ev('rev'), ev('q')])
for k in ('月營收意外', '月營收年增', '季獲利意外', '季獲利年增', '季營收意外', '利潤率部分（扣掉營收）'):
    q = F[F.k == k]; print(f'\n{k}：{len(q)} 期、每期 {q.n.mean():.0f} 檔；天數 期間 {q.dB.mean():.0f}、期末→期限 {q.dC.mean():.0f}')
    for c, nm in (('A', 'A 期間開始前'), ('B', 'B 期間內（未公布）'), ('C', 'C 期末→期限（混合）'), ('D20', 'D 期限後 20 日'), ('D60', 'D 期限後 60 日')):
        l, h = ci(q[c], q.y); e = q.y <= 2015; print(f'  {nm}：高−低 {q[c].mean() * 100:+.2f} 點（{l * 100:+.2f}～{h * 100:+.2f}；{q[c][e].mean() * 100:+.2f}／{q[c][~e].mean() * 100:+.2f}）、每日 {q[c].mean() / q["d" + c].mean() * 1e4:+.1f} bp、IC {q["i" + c].mean():+.3f}')
    b, c_, d_ = (q[c].mean() for c in ('B', 'C', 'D60')); print(f'  從期間開始到期限後 60 日 合計 {(b + c_ + d_) * 100:.1f} 點：期間內 {b / (b + c_ + d_):.0%}、期末→期限 {c_ / (b + c_ + d_):.0%}、期限後 {d_ / (b + c_ + d_):.0%}')
z = [pd.Series(SG[i][U[en[i]] & odd]).corr(pd.Series(SR[i][U[en[i]] & odd]), method='spearman') for i in range(17, len(qi))]; print(f'\n同季 獲利意外 vs 營收意外 排名相關 {np.nanmean(z):+.2f}（解釋 {np.nanmean(z) ** 2:.0%}）'); z = [pd.Series(SM[i][odd]).corr(pd.Series(SM[i - 1][odd]), method='spearman') for i in range(24, len(mi) - 1)]; z2 = [pd.Series(SG[i][odd]).corr(pd.Series(SG[i - 1][odd]), method='spearman') for i in range(17, len(qi))]; print(f'意外的延續性（和上一期相關）：月營收 {np.nanmean(z):+.2f}、季獲利 {np.nanmean(z2):+.2f}')

# ── 第二版（看過第一版後修正，2026-12-27）：第一版「意外＝本期 − 上期」和上期負相關（季獲利 −0.31），上期壞財報在本期中間公布 → B 段被壓低；O-157 用水準則相反（延續性把前期消息算進來，高估）
#   新消息＝本期年增排名對「前幾期年增排名」橫斷面迴歸的殘差（月營收前 3 個月；季獲利前 2 季；利潤率＝再扣同季與前 1 季營收年增）
def ev2(kind):
    out = []; P = [(DAY(mi[i - 1].end_time), DAY(mi[i].end_time), DAY(mi[i + 1].start_time + pd.Timedelta(days=9)), i, mi[i].year) for i in range(24, len(mi) - 1)] if kind == 'rev' else [(en[i - 1], en[i], DAY(dl(qi[i])), i, qi[i].year) for i in range(16, len(qi))]
    for s_, e, a, i, y in P:
        if y < 2007 or a + 1 >= T: continue
        X_ = {'月營收新消息': (Y[i], [Y[i - 1], Y[i - 2], Y[i - 3]])} if kind == 'rev' else {'季獲利新消息': (G[i], [G[i - 1], G[i - 2]]), '季營收新消息': (RC[i], [RC[i - 1], RC[i - 2]]), '利潤率新消息（扣掉同季營收）': (G[i], [G[i - 1], G[i - 2], RC[i], RC[i - 1]])}
        ok = U[s_] & odd & np.all([np.isfinite(v) & np.all([np.isfinite(z) for z in zs], 0) for v, zs in X_.values()], 0); j = np.nonzero(ok)[0]
        if len(j) < 100: continue
        w = {'A': Cf[s_, j] / Cf[2 * s_ - e, j] - 1, 'B': Cf[e, j] / Cf[s_, j] - 1, 'C': Cf[a, j] / Cf[e, j] - 1}
        if kind != 'rev': h_ = s_ + (e - s_) * 2 // 3; w['B後段'] = Cf[e, j] / Cf[h_, j] - 1
        for h in (20, 60):
            if a + 1 + h < T: w[f'D{h}'] = op(a + 1 + h, j) / op(a + 1, j) - 1
        for k, (v, zs) in X_.items():
            r = rk(v[j]); A = np.column_stack([np.ones(len(j)), *[rk(z[j]) for z in zs]]); v = rk(r - A @ np.linalg.lstsq(A, r, rcond=None)[0]); o = dict(k=k, y=y, n=len(j), dA=e - s_, dB=e - s_, dC=a - e, dD20=20, dD60=60, dB後段=(e - s_) / 3)
            for c, z in w.items(): o[c] = np.nanmean(z[v > .8]) - np.nanmean(z[v <= .2]); o['i' + c] = pd.Series(v).corr(pd.Series(z).rank())
            out.append(o)
    return pd.DataFrame(out)
print('\n\n═══ 第二版：新消息（扣掉前幾期已知成長）═══'); F = pd.concat([ev2('rev'), ev2('q')])
for k in F.k.unique():
    q = F[F.k == k]; print(f'\n{k}：{len(q)} 期、每期 {q.n.mean():.0f} 檔')
    for c, nm in (('A', 'A 期間開始前'), ('B', 'B 期間內（未公布）'), ('B後段', '  其中最後 1/3（上一季財報已公布）'), ('C', 'C 期末→期限（混合）'), ('D20', 'D 期限後 20 日'), ('D60', 'D 期限後 60 日')):
        if c not in q or q[c].isna().all(): continue
        l, h = ci(q[c], q.y); e = q.y <= 2015; print(f'  {nm}：高−低 {q[c].mean() * 100:+.2f} 點（{l * 100:+.2f}～{h * 100:+.2f}；{q[c][e].mean() * 100:+.2f}／{q[c][~e].mean() * 100:+.2f}）、每日 {q[c].mean() / q["d" + c].mean() * 1e4:+.1f} bp、IC {q["i" + c].mean():+.3f}')
    b, c_, d_ = (q[c].mean() for c in ('B', 'C', 'D60')); print(f'  合計 {(b + c_ + d_) * 100:.1f} 點：期間內 {b / (b + c_ + d_):.0%}、期末→期限 {c_ / (b + c_ + d_):.0%}、期限後 {d_ / (b + c_ + d_):.0%}')
