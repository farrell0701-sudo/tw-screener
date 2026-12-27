"""觀察（奇數；使用者：「X1 買到的那些，過往合約負債是如何」）；接 O-196／M-499（合約負債當選股因子已結案，本項只描述，不提名）
【執行前覆盤，寫於看結果之前】
待驗的推論（我自己提的）：「X1 買營收已兌現，合約負債找營收快要兌現」。
  對的話：X1 買到的股票，買進前 2～4 季合約負債年增排名就已 >50，且比「單季營收年增」更早走高。
  錯的話：買進前合約負債排名約 50、或和營收同時才走高。
定義：X1＝主候選 x_dh5 換股日名單（全部代碼選出，只統計奇數）；另列「首次入選」（上月不在名單）以免同一檔重複計。股池＝工作台股池奇數。
  合約負債年增 甲＝（該季 − 去年同季）÷ 該季近 12 月營收；適用＝≥1% 年營收。單季營收年增＝3 個月合計對去年同季。
  k＝換股日當時已公布的最新一季（0）、往前 1～4 季；百分位在同日股池內、同一批「5 季都有數字」的股票裡排（平均 50）。k=4 需 2020Q1 起 → 路徑用 2020-05 以後；k=0 用 2019-05 以後。
對照：①股池 ②營收創高但離高 >5%（R4 前 10%）③T_ld 前 10%。
反過來問：不在名單的股票，合約負債增加最多的 1/5，之後 6 次換股內進 X1 名單的機率，和同日 R4、年增、T_ld 相近（±10）者比。
X1 內：合約負債增（>+1% 年營收）、減（<−1%）、其餘（持平或沒有）三組的 50 日報酬減股池。每組筆數少，只描述。
區間：半年區塊抽樣。偶數與保留集不看（名單到 2024-11 的換股日，報酬到 2024-08 訊號）。
事前預期：X1 的合約負債排名買進前約 52～58、營收排名由約 60 升到約 90（條件使然）；「更早」這點 40% 成立。"""
src = open('contract_liab.py', encoding='utf-8').read(); exec(src.split("if __name__ ==")[0].replace('Path(__file__)', "Path('contract_liab.py')").replace("pd.Timestamp('2024-08-31')", "pd.Timestamp('2024-11-22')"))
import engine, full; from L311B import env   # noqa
B = env('A')['X'].B; X = full.FullSim(engine.load_spec('x_dh5'), B); mp = {int(j): i for i, j in enumerate(J)}
assert list(map(str, B.keys)) == list(keys)
rd = [int(t) for t in X.rd if day[0] <= t <= day[-1]]; allrd = [int(t) for t in X.rd]; LS = {t: [mp[int(j)] for j in X.lists(t) if int(j) in mp] for t in allrd if t <= day[-1]}
print('換股日', len(rd), str(dt[rd[0]])[:10], str(dt[rd[-1]])[:10], '奇數入選筆數', sum(len(LS[t]) for t in rd), '每次', round(np.mean([len(LS[t]) for t in rd]), 1))
R3 = RM.rolling(3, min_periods=3).sum(); QY = (R3 / R3.shift(12) - 1).reindex(index=qs.to_period('M'), columns=K).to_numpy(float)
FQ = FAC['甲']; hbt = lambda t: (dt[t].year - 2019) * 2 + (dt[t].month > 6)
def boot(v, h, n=2000):
    v = np.asarray(v, float); h = np.asarray(h); k = np.isfinite(v); v, h = v[k], h[k]; u = np.unique(h); a = np.array([v[h == x].sum() for x in u]); m = np.array([(h == x).sum() for x in u]); ix = rng.integers(0, len(u), (n, len(u))); z = a[ix].sum(1) / m[ix].sum(1); return f'{v.mean():.1f}（{np.quantile(z, .025):.1f}～{np.quantile(z, .975):.1f}，n={len(v)}）'
pct = lambda v, m: (lambda s: s.rank(pct=True).to_numpy() * 100)(pd.Series(np.where(m, v, np.nan)))
# 1 最新一季狀態
st = {g: [] for g in ('X1', 'X1首次', '營收創高但離高>5%', 'T_ld前10%', '股池')}; path = {g: [] for g in st}; per_ = []
DH = G('dist_high', n=250) * 100
for t in rd:
    i = t - day[0]; q = QI[i]; ok = um[i] & (q >= 4); cur = np.zeros(len(J), bool); cur[LS[t]] = True; pi = allrd.index(t); prev = np.zeros(len(J), bool); prev[LS.get(allrd[pi - 1], [])] = True
    grp = {'X1': cur, 'X1首次': cur & ~prev, '營收創高但離高>5%': um[i] & (PR[i] > 90) & (DH[i] < -5) & ~cur, 'T_ld前10%': um[i] & (PT[i] > 90) & ~cur, '股池': um[i]}
    qc = np.clip(q, 0, None); f0 = FQ[qc, cc[0]]; sz = SZ[qc, cc[0]]; p0 = pct(f0, ok & np.isfinite(f0)); y0 = pct(QY[qc, cc[0]], ok)
    for g, m in grp.items():
        m = m & ok; a = np.isfinite(f0) & m
        if m.sum(): st[g].append((hbt(t), m.sum(), a.sum(), (f0[a] > .01).sum(), (f0[a] < -.01).sum(), np.nansum(p0[a]), np.nansum(p0[a] > 80)))
    if (q[ok].max() if ok.any() else 0) < 8: continue
    fk = np.stack([FQ[np.clip(qc - k, 0, None), cc[0]] for k in range(5)]); yk = np.stack([QY[np.clip(qc - k, 0, None), cc[0]] for k in range(5)]); full_ = ok & (q >= 8) & np.isfinite(fk).all(0) & np.isfinite(yk).all(0); pf = np.stack([pct(fk[k], full_) for k in range(5)]); py = np.stack([pct(yk[k], full_) for k in range(5)])
    for g, m in grp.items():
        for j in np.nonzero(m & full_)[0]: path[g].append((hbt(t), j, *pf[:, j], *py[:, j], *(fk[:, j] * 100), *(yk[:, j] * 100)))
print('\n1 買進當時（最新已公布一季）'); rows = []
for g, v in st.items(): v = np.array(v, float); s = v.sum(0); rows.append({'組': g, '筆數': int(s[1]), '有合約負債%': s[2] / s[1] * 100, '增(>+1%年營收)%': s[3] / s[1] * 100, '減(<−1%)%': s[4] / s[1] * 100, '年增排名(有者平均)': s[5] / s[2], '屬增加最多1/5%（有者）': s[6] / s[2] * 100})
print(pd.DataFrame(rows).round(1).to_string(index=False))
v = np.array([(a[0], a[5] / a[2]) for a in st['X1'] if a[2] > 0]); 
print('\n2 往前 4 季的路徑（同一批 5 季都有數字者；平均百分位，股池＝50）')
for g in path:
    P = np.array(path[g], float); h = P[:, 0]; print(f'{g}（{len(P)} 筆、{len(np.unique(P[:, 1]))} 家）')
    print('   合約負債年增排名 前4→0季', '｜'.join(boot(P[:, 2 + k], h) if g.startswith('X1') else f'{P[:, 2 + k].mean():.1f}' for k in (4, 3, 2, 1, 0))); print('   單季營收年增排名 前4→0季', '｜'.join(boot(P[:, 7 + k], h) if g.startswith('X1') else f'{P[:, 7 + k].mean():.1f}' for k in (4, 3, 2, 1, 0)))
    print('   中位 合約負債增加（占年營收%）', [round(np.median(P[:, 12 + k]), 2) for k in (4, 3, 2, 1, 0)], '單季營收年增%', [round(np.median(P[:, 17 + k]), 1) for k in (4, 3, 2, 1, 0)])
    dff = P[:, 2 + 3] - P[:, 7 + 3]; print('   前 3 季：合約負債排名 − 營收排名', boot(dff, h) if g.startswith('X1') else round(dff.mean(), 1), '｜前 1～4 季任一季屬最高 1/5', f'{(P[:, 3:7] > 80).any(1).mean():.0%}')
# 3 反過來：之後 6 次換股內進名單
print('\n3 合約負債增加最多 1/5（目前不在名單）→ 之後 6 次換股內進 X1 名單'); a_, c_, h_, allp, q5 = [], [], [], [], {k: [] for k in range(6)}
Zl = lift(FQ); g5 = np.ceil(top5(Zl) * 5)
for n_, t in enumerate(allrd):
    if t not in rd or n_ + 6 >= len(allrd) or allrd[n_ + 6] > day[-1]: continue
    i = t - day[0]; cur = np.zeros(len(J), bool); cur[LS[t]] = True; nx = np.zeros(len(J), bool); [nx.__setitem__(LS[allrd[n_ + s]], True) for s in range(1, 7)]
    base = um[i] & ~cur & np.isfinite(PR[i]) & np.isfinite(PY[i]) & np.isfinite(PT[i]); g = np.nan_to_num(g5[i], nan=0).astype(int); [q5[k].append(nx[base & (g == k)].mean() * 100) for k in range(6) if (base & (g == k)).any()]
    js, o = np.nonzero(base & (g == 5))[0], np.nonzero(base & (g != 5))[0]; e = [np.abs(P_[i, js][:, None] - P_[i, o]) for P_ in (PR, PY, PT)]; s = np.where((e[0] <= 10) & (e[1] <= 10) & (e[2] <= 10), sum(e), 1e9); ix = np.argpartition(s, 2, axis=1)[:, :3]; k = np.take_along_axis(s, ix, 1) < 1e8; h = k.any(1)
    a_.append(nx[js[h]].mean() * 100); c_.append(np.nanmean(np.where(k[h], nx[o[ix[h]]], np.nan), 1).mean() * 100); h_.append(hbt(t))
print('  各批（0＝沒有合約負債）', {k: round(np.mean(v), 1) for k, v in q5.items()}); print('  第 5 批', round(np.mean(a_), 1), '% 相近對照', round(np.mean(c_), 1), '% 差', boot(np.array(a_) - np.array(c_), h_))
# 4 X1 內三組報酬
print('\n4 X1 名單內依合約負債（50 日，減股池；訊號到 2024-08）'); R = {k: [] for k in ('增', '持平或沒有', '減')}
for t in rd:
    if dt[t] > pd.Timestamp('2024-08-31'): continue
    i = t - day[0]; q = QI[i]; f0 = np.where(q >= 4, FQ[np.clip(q, 0, None), cc[0]], np.nan); b_ = np.nanmean(np.where(um[i], F50[i], np.nan))
    for j in LS[t]:
        if np.isfinite(F50[i, j]): R['增' if f0[j] > .01 else '減' if f0[j] < -.01 else '持平或沒有'].append((hbt(t), F50[i, j] - b_, F50[i, j]))
for k, v in R.items(): v = np.array(v); print(f'  {k}', boot(v[:, 1], v[:, 0]), '中位', round(np.median(v[:, 1]), 1), f'大虧 {(v[:, 2] <= -19.23).mean():.0%} 大賺 {(v[:, 2] >= 30.77).mean():.0%}')
