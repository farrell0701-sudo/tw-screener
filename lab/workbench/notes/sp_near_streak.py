# 觀察 O-169：SP近高（SP ∩ 離 250 日高 ≤5%）裡，哪一類股票容易連續入榜、表現如何（使用者提問：價值、漲幅、型態、過去一年表現）
# 事前寫定（奇數；2007～2024-11-24、排除 2013～2014；名單同 M-497 C 組）：
#   連續入榜＝下個月換股日仍在 SP近高 名單；連續次數＝到這個月為止連續幾個月在名單
#   A 每類特徵在當月名單內高 1/3 vs 低 1/3 的「下月仍在」機率差（同月相減、年區塊 90%、兩期）；並拆成「仍是 SP」與「仍離高 ≤5%」兩道關
#   B 同時放進去看誰是獨立的（線性機率模型、月固定效果、特徵用名單內百分位）
#   C 表現：①依到目前為止的連續次數（可交易）②依同一特徵高、低（可交易）③事後：只上榜 1 次 vs ≥3 次（不能交易，只描述）
#   D 產業（現況分類、非時點，只描述）
#   「有差」＝90% 不含 0 且兩期同號；特徵約 18 個，單看會有 1～2 個碰巧過關，以獨立性與兩期一致為準
#   事前預期（先反駁）：連續入榜主要由「驚喜能不能續」與「波動小、不容易離高 >5%」決定，和價值、一年漲幅關係小；連續 ≥3 次者一年後會變差（O-160）
from pathlib import Path
s0 = Path(__file__).with_name('sp_hold_curve.py').read_text(encoding='utf-8'); exec(s0[:s0.index("def path(a, s, h=H)")]); rng = np.random.default_rng(169); PC = lambda v: f'{v * 100:+.1f}'
def bs(v, y): z = pd.DataFrame(dict(v=np.asarray(v, float), y=np.asarray(y))).dropna(); Z = z.groupby('y').v.agg(['sum', 'size']).to_numpy(); w = np.array([Z[ix].sum(0) for ix in rng.integers(0, len(Z), (4000, len(Z)))]); w = w[:, 0] / w[:, 1]; return z.v.mean(), *np.percentile(w, [5, 95]), z.v[z.y <= 2015].mean(), z.v[z.y > 2015].mean(), len(z)
fm = lambda b, k=100: f'{b[0] * k:+.1f}（{b[1] * k:+.1f}～{b[2] * k:+.1f}；{b[3] * k:+.1f}／{b[4] * k:+.1f}）'; st = lambda b: '★' if b[1] * b[2] > 0 and b[3] * b[4] > 0 else ''
RVq = Qn('Revenue'); GMq = GPq / np.where(RVq > 0, RVq, np.nan); F_ = {'20 日漲幅': f_('ret', n=20), '60 日漲幅': f_('ret', n=60), '過去一年漲幅': f_('ret', n=250), '過去三年漲幅': f_('ret', n=750), '離一年高（越近越高）': DH, '波動 ATR%': f_('atrp', n=20), '20 日區間寬度': f_('range_pct', n=20), '60 日走勢直線度': f_('trend_r2', n=60), '60 日線斜率': f_('ma_slope', n=60, k=20), 'T_ld': TL, '量比 5／60': f_('vol_ratio', short=5, long=60), '成交額': f_('amt', n=20)}; ind = np.asarray(d.industry, dtype=object)
o, prev, mem = [], None, {}
for i in L:
    a = A2[i]; j = np.nonzero(U[a] & odd & np.isfinite(y1[i]))[0]; k = max([q for q in range(len(qi)) if dls[q] <= dt[a]], default=-1); mv = S12[i, j] / np.exp(LS[i, j]); val = pd.Series(rk(rk(LS[i, j]) + (rk(GP[k, j] / mv) if k >= 0 else np.nan)), j); su = pd.Series(rk(S_[i, j]), j); mvs = pd.Series(mv, j); s = L[i]['SP近高'][0]; tr_ = set(L[i]['U'][1].tolist()); has = i + 1 in L
    mem = {v: (mem.get(v, 0) + 1) if i - 1 in L else 1 for v in s}; n_ = set(L[i + 1]['SP近高'][0].tolist()) if has else set(); n1 = set(L[i + 1]['SP'][0].tolist()) if has else set(); a2 = A2.get(i + 1)
    D = pd.DataFrame({'i': i, 'y': dt[a].year, 'j': s, 'k': [mem[v] for v in s], 'first': i - 1 in L, 'stay': [float(v in n_) for v in s] if has else np.nan, 'staySP': [float(v in n1) for v in s] if has else np.nan, 'stayH': (DH[a2, s] >= -.05).astype(float) if has else np.nan, 'ok': [v in tr_ for v in s], '便宜程度': val[s].to_numpy(), '市值': mvs[s].to_numpy(), '驚喜強度': su[s].to_numpy(), '單月年增': y1[i, s], '毛利率增幅': (GMq[k, s] - GMq[k - 4, s]) if k >= 4 else np.nan, 'ind': ind[s]})
    for n, v in F_.items(): D[n] = v[a, s]
    for n, v in F_.items(): D['u' + n] = pd.Series(rk(v[a, L[i]['U'][0]]), L[i]['U'][0]).reindex(s).to_numpy()
    D['u市值'] = pd.Series(rk(mv), j)[s].to_numpy(); spr = f_ema[a, s] if 'f_ema' in globals() else np.nan
    u = L[i]['U'][1]; nx_ = A2.get(i + 1)
    for n, b_ in (('m', nx_ + 1 if nx_ else T), ('50', a + 51), ('250', a + 251)): z = op(b_, u) / op(a + 1, u) - 1 if b_ < T else np.full(len(u), np.nan); e = pd.Series(z - np.nanmean(z) if np.isfinite(z).any() else z, u); r = pd.Series(z, u); D['e' + n] = e.reindex(s).to_numpy(); D['r' + n] = r.reindex(s).to_numpy()
    o.append(D)
Q = pd.concat(o, ignore_index=True); yr_ = Q.groupby('i').y.first(); Z = Q[Q.stay.notna()]; B_ = lambda v: bs(v, yr_[v.index]); print(f'{len(Q)} 筆、{Q.i.nunique()} 個月；下月仍在 {Z.stay.mean():.0%}（兩期 {Z.stay[Z.y <= 2015].mean():.0%}／{Z.stay[Z.y > 2015].mean():.0%}）；仍是 SP {Z.staySP.mean():.0%}、仍離高 ≤5% {Z.stayH.mean():.0%}')
z = Z[Z.stay == 0]; print(f'  掉出原因：只因離高 {((z.staySP == 1) & (z.stayH == 0)).mean():.0%}、只因不是 SP {((z.staySP == 0) & (z.stayH == 1)).mean():.0%}、兩者 {((z.staySP == 0) & (z.stayH == 0)).mean():.0%}、其他 {((z.staySP == 1) & (z.stayH == 1)).mean():.0%}'); kk = Q[Q['first'] | (Q.k > 1)]; print('  連續次數分布：' + '、'.join(f'{a_} 次 {v:.0%}' for a_, v in kk.k.clip(upper=5).value_counts(normalize=True).sort_index().items()))
FL = ['便宜程度', '市值', '驚喜強度', '單月年增', '毛利率增幅'] + list(F_); print('\nA 名單內高 1/3 − 低 1/3：下月仍在（點）｜仍是 SP｜仍離高 ≤5%｜表現 50 日、250 日（高 − 低）')
rkm = lambda q, c: q.groupby('i')[c].rank(pct=True); big = Q.groupby('i').j.transform('size') >= 6
def hl(q, c, y_): p = rkm(q, c); v = (q[p > 2 / 3].groupby('i')[y_].mean() - q[p <= 1 / 3].groupby('i')[y_].mean()).dropna(); return B_(v)
for c in FL:
    q = Q[big & Q[c].notna()]; zz = q[q.stay.notna()]; b = [hl(zz, c, k) for k in ('stay', 'staySP', 'stayH')]; t = q[q.ok]; e = [hl(t, c, k) for k in ('e50', 'e250')]; p = rkm(zz, c); print(f'  {c}：高 {zz.stay[p > 2 / 3].mean():.0%}、低 {zz.stay[p <= 1 / 3].mean():.0%}，差 {fm(b[0])}{st(b[0])}｜{PC(b[1][0])}{st(b[1])}｜{PC(b[2][0])}{st(b[2])}｜{fm(e[0])}{st(e[0])}、{fm(e[1])}{st(e[1])}')
print('\nB 同時放入（下月仍在；從名單內最低到最高百分位的影響，點；年區塊 90%）'); CH = ['便宜程度', '驚喜強度', '毛利率增幅', '20 日漲幅', '過去一年漲幅', '離一年高（越近越高）', '波動 ATR%', 'T_ld', '市值']; q = Q[big & Q.stay.notna()].copy(); X_ = pd.DataFrame({c: rkm(q, c).fillna(.5) for c in CH}); X_ = X_ - X_.groupby(q.i).transform('mean')
def lp(y_, idx): A_ = X_.to_numpy()[idx]; v = (q[y_] - q.groupby('i')[y_].transform('mean')).to_numpy()[idx]; return np.linalg.lstsq(A_, v, rcond=None)[0]
for y_ in ('stay', 'staySP', 'stayH'):
    ys = np.array(sorted(q.y.unique())); pos = {y: np.nonzero((q.y == y).to_numpy())[0] for y in ys}; b0 = lp(y_, np.arange(len(q))); w = np.array([lp(y_, np.concatenate([pos[y] for y in rng.choice(ys, len(ys))])) for _ in range(800)]); lo, hi = np.percentile(w, [5, 95], axis=0); p1, p2 = lp(y_, np.nonzero((q.y <= 2015).to_numpy())[0]), lp(y_, np.nonzero((q.y > 2015).to_numpy())[0]); print(f'  {dict(stay="下月仍在", staySP="仍是 SP", stayH="仍離高 ≤5%")[y_]}：' + '、'.join(f'{c} {PC(b)}（{PC(l)}～{PC(h)}；{PC(x)}／{PC(y)}）{"★" if l * h > 0 and x * y > 0 else ""}' for c, b, l, h, x, y in zip(CH, b0, lo, hi, p1, p2)))
print('\nC① 依到目前為止連續第幾次（贏 U，點）｜大跌＝50 日 ≤−20%、250 日 ≤−30%'); t = kk[kk.ok]
for n, m in (('第 1 次', t.k == 1), ('第 2 次', t.k == 2), ('第 3 次以上', t.k >= 3)):
    x = t[m]; print(f'  {n}（{len(x)} 筆）：到下次換股 {fm(B_(x.groupby("i").em.mean()))}、50 日 {fm(B_(x.groupby("i").e50.mean()))}、250 日 {fm(B_(x.groupby("i").e250.mean()))}｜大跌 {(x.r50 <= -.2).sum() / x.r50.notna().sum():.1%}、{(x.r250 <= -.3).sum() / x.r250.notna().sum():.1%}；大漲（250 日 ≥+50%）{(x.r250 >= .5).sum() / x.r250.notna().sum():.1%}；下月仍在 {x.stay.mean():.0%}')
for h in ('em', 'e50', 'e250'): v = (t[t.k >= 2].groupby('i')[h].mean() - t[t.k == 1].groupby('i')[h].mean()).dropna(); print(f'  第 2 次以上 − 第 1 次，{h}：{fm(B_(v))}{st(B_(v))}')
fst = kk[kk.k == 1].copy(); run = {}                                                              # 每段最後連續次數
for (i, j_), k_ in kk.set_index(['i', 'j']).k.items(): run[(i - k_ + 1, j_)] = max(run.get((i - k_ + 1, j_), 0), k_)
fst['tot'] = [run.get((i, j_), 1) for i, j_ in zip(fst.i, fst.j)]; last = {i for i in L if i + 1 not in L}
print('\nC③ 事後描述：這一段最後連續幾次（從第 1 次上榜買進算起；不能交易）'); G3 = (('只 1 次', fst.tot == 1), ('2 次', fst.tot == 2), ('≥3 次', fst.tot >= 3))
for n, m in G3: x = fst[m & fst.ok]; print(f'  {n}（{len(x)} 段、{len(x) / fst.ok.sum():.0%}）：前一個月 {PC(x.groupby("i").em.mean().mean())}、50 日 {PC(x.groupby("i").e50.mean().mean())}、250 日 {PC(x.groupby("i").e250.mean().mean())}')
print('  第 1 次上榜時的樣子（在全股池的百分位，平均）：'); [print(f'    {c}：' + '、'.join(f'{n} {fst["u" + c][m].mean():.2f}' for n, m in G3)) for c in ['市值'] + list(F_)]; [print(f'    {c}（原值中位）：' + '、'.join(f'{n} {fst[c][m].median():.2f}' for n, m in G3)) for c in ('便宜程度', '驚喜強度', '單月年增', '過去一年漲幅', '60 日漲幅', '波動 ATR%')]
print('\nD 產業（現況分類，非時點）：占名單｜下月仍在｜50 日'); g = Q.groupby('ind'); r = pd.DataFrame(dict(n=g.size(), stay=g.stay.mean(), e=g.e50.mean())).sort_values('n', ascending=False); u = pd.Series(np.concatenate([ind[L[i]['U'][0]] for i in L])).value_counts(normalize=True); [print(f'  {k}：{x.n / len(Q):.0%}（全股池 {u.get(k, 0):.0%}）｜{x.stay:.0%}｜{PC(x.e)}') for k, x in r.head(12).iterrows()]
rp = pd.Series([ind[j_] for (i, j_), k_ in run.items() if k_ >= 3]).value_counts(); print('  連續 ≥3 次的段數：' + '、'.join(f'{k} {v}' for k, v in rp.head(10).items()), '；共', rp.sum()); Q.to_pickle('/tmp/o169.pkl'); fst.to_pickle('/tmp/o169f.pkl')
