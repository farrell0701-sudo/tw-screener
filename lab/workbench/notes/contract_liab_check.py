"""O-196 的反駁檢查（主結果看過之後才加，事前寫下各項「怎樣算推翻」）
 1 對照只用「也有合約負債」的公司：差 ≤0 或區間大幅含 0 → 原結果是公司類型造成
 2 產業：a) 對照限同產業（現況分類，容許放寬到 20 百分位）b) 以產業為單位抽樣。區間含 0 且點估計 < 一半 → 只是押中產業
 3 集中度：貢獻最大的公司占比；兩端各去掉 10 家；以公司為單位抽樣
 4 時間：逐一拿掉每個半年
 5 獨立做法：每檔每季只算一次（可用日當天進場），22 季的平均與 t
 6 用在哪裡：R4 前 20%、T_ld 前 20%、近高 5% 內／外 的 50、120 日差；與 X1、T_ld 強勢池重疊"""
src = open('contract_liab.py', encoding='utf-8').read(); exec(src.split("if __name__ ==")[0].replace('Path(__file__)', "Path('contract_liab.py')"))
ind = info[info.stock_id.astype(str).isin(set(sid.astype(str)))]; ind = ind[~ind.industry_category.astype(str).isin(['電子工業', '化學生技醫療', '其他', 'Index', '大盤', '創新板股票', '創新版股票'])].drop_duplicates('stock_id').set_index('stock_id').industry_category; IN = pd.Series(sid.astype(str)).map(ind.astype(str)).fillna('其他').to_numpy(); IC, IU = pd.factorize(IN)
Z = lift(FAC['甲']); app = np.isfinite(Z); TR = np.ceil(top5(Z) * 5) == 5; F20 = wb._fwd(20)[day][:, J] * 100.; DH = G('dist_high', n=250) * 100
def run(T_, ctrl, w=10, same=False, name=''):
    out = []; nt = 0
    for i in range(len(day)):
        js = np.nonzero(T_[i] & VAL[i])[0]; o = np.nonzero(VAL[i] & ctrl[i])[0]; nt += len(js)
        if not len(js) or len(o) < 3: continue
        e = [np.abs(P[i, js][:, None] - P[i, o]) for P in (PR, PY, PT)]; ok = (e[0] <= w) & (e[1] <= w) & (e[2] <= w)
        if same: ok &= IC[js][:, None] == IC[o][None, :]
        s = np.where(ok, sum(e), 1e9); ix = np.argpartition(s, 2, axis=1)[:, :3]; k = np.take_along_axis(s, ix, 1) < 1e8; h = k.any(1)
        if not h.any(): continue
        js, p, k = js[h], o[ix[h]], k[h]; out.append(np.column_stack([np.full(len(js), i), js, F50[i, js] - mm(F50, i, p, k), F120[i, js] - mm(F120, i, p, k), F20[i, js] - mm(F20, i, p, k), PR[i, js], PT[i, js], DH[i, js], FR[i, js] - mm(FR, i, p, k)]))
    C = pd.DataFrame(np.vstack(out), columns='t j d d120 d20 R T dh f'.split()); C.attrs['cov'] = len(C) / nt; return C
def ser(C, c='d'): s = C.groupby('t')[c].mean(); v = np.full(len(day), np.nan); v[s.index.astype(int)] = s; return v
A = run(TR, ~TR); print('0 主配對重算', fm(summ(ser(A)))); print('  20 日', fm(summ(ser(A, 'd20'))))
B1 = run(TR, app & ~TR); print(f'\n1 對照只用有合約負債者（配到 {B1.attrs["cov"]:.0%}）', fm(summ(ser(B1)))); print('  120 日', fm(summ(ser(B1, 'd120')))); lowp = np.ceil(top5(Z) * 5) <= 2; B1b = run(TR, lowp); print(f'  對照只用第 1、2 批（配到 {B1b.attrs["cov"]:.0%}）', fm(summ(ser(B1b)))); B1c = run(TR, um & ~app); print(f'  對照只用沒有合約負債者（配到 {B1c.attrs["cov"]:.0%}）', fm(summ(ser(B1c))))
B2 = run(TR, ~TR, 20, True); B2w = run(TR, ~TR, 20, False); print(f'\n2a 同產業對照、±20（配到 {B2.attrs["cov"]:.0%}）', fm(summ(ser(B2)))); print('   120 日', fm(summ(ser(B2, 'd120')))); print('   不限產業、±20', fm(summ(ser(B2w))))
def cl(C, code, n, c='d'):
    t = C.t.astype(int).to_numpy(); v = C[c].to_numpy(); g = code[C.j.astype(int).to_numpy()]; k = np.isfinite(v); t, v, g = t[k], v[k], g[k]; r = []
    for b in range(1000):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[g]; N = np.bincount(t, w * v, len(day)); M = np.bincount(t, w, len(day)); q = M > 0; r.append((N[q] / M[q]).mean())
    return f'{np.quantile(r, .025):+.2f}～{np.quantile(r, .975):+.2f}，>0 機率 {np.mean(np.array(r) > 0):.0%}'
print('2b 以產業抽樣 95%', cl(A, IC, len(IU)), '｜同產業對照版', cl(B2, IC, len(IU))); a = A.assign(ind=IU[IC[A.j.astype(int)]], y=yr[A.t.astype(int)]); w = 1 / a.groupby('t').j.transform('size'); a['ct'] = a.d * w / a.t.nunique(); gi = a.groupby('ind').agg(占比=('ct', 'size'), 貢獻=('ct', 'sum'), 平均差=('d', 'mean')); gi['占比'] = gi.占比 / len(a) * 100; print(gi.sort_values('貢獻', ascending=False).round(2).head(8).to_string()); print(gi.sort_values('貢獻').round(2).head(4).to_string())
print('\n3 以公司抽樣 95%', cl(A, np.arange(len(J)), len(J))); gc = a.groupby('j').ct.sum().sort_values(); print('公司數', len(gc), '｜貢獻最大 10 家', [(sid[int(k)], round(v, 2)) for k, v in gc[::-1][:10].items()], '合計', round(gc[::-1][:10].sum(), 2), '｜最差 10 家合計', round(gc[:10].sum(), 2)); drop = set(gc.index[:10]) | set(gc.index[-10:]); print('兩端各去 10 家', fm(summ(ser(A[~A.j.isin(drop)])))); print('公司平均差 >0 的比例', f'{(A.groupby("j").d.mean() > 0).mean():.0%}')
v = ser(A); print('\n4 逐一去掉半年', {f'{2019 + h // 2}H{h % 2 + 1}': round(float(np.nanmean(v[hb != h])), 2) for h in hs}, '\n   各半年', {f'{2019 + h // 2}H{h % 2 + 1}': round(float(np.nanmean(v[hb == h])), 1) for h in hs})
first = np.zeros_like(TR); first[1:] = QI[1:] > QI[:-1]; first[0] = True
E1 = run(TR & first, ~TR)
for l, C in (('主對照', E1), ('有合約負債者對照', run(TR & first, app & ~TR)), ('同產業對照', run(TR & first, ~TR, 20, True))):
    for c in ('d', 'd120'): q = C.assign(q=QI[C.t.astype(int), C.j.astype(int)]).dropna(subset=[c]).groupby('q')[c].agg(['mean', 'size']); q = q[q['size'] >= 10]; print(f'5 每季一次 {l} {"50" if c == "d" else "120"} 日：{len(q)} 季、平均 {q["mean"].mean():+.2f}、t {q["mean"].mean() / (q["mean"].std() / len(q) ** .5):.1f}、為正 {(q["mean"] > 0).mean():.0%}')
print()
for l, m in (('R4 前 20%', A.R > 80), ('R4 其他', A.R <= 80), ('R4 後 50%', A.R <= 50), ('T_ld 前 20%', A['T'] > 80), ('離一年高 ≤5%', A.dh >= -5), ('離一年高 5～20%', (A.dh < -5) & (A.dh >= -20)), ('離一年高 >20%', A.dh < -20)): print(f'6 {l}（{m.mean():.0%}） 50日', fm(summ(ser(A[m])))); print('      120日', fm(summ(ser(A[m], 'd120')))); print('      之後半年營收年增差', round(float(np.nanmean(A[m].groupby('t').f.median())), 1))
x1 = um & (PR > 90) & (DH >= -5); print('X1 型（R4 前10% 且離高 ≤5%）每日', np.median(x1.sum(1)), '其中第5批', f'{(x1 & TR).sum() / x1.sum():.0%}', '（股池平均', f'{TR.sum() / um.sum():.0%}）｜第5批中屬 X1 型', f'{(x1 & TR).sum() / TR.sum():.0%}')
