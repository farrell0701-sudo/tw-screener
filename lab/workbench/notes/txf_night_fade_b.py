"""O-207 補充（看過主表後才加，只作解釋，不提名、不改規則）
 ① 同一段「夜盤>1%」有效、「整段隔夜>1%」無效，差在哪：把整段隔夜拆成 夜盤、05:00→08:45 跳空、沒有夜盤（連假後）
 ② 淨夏普 1.52 的範圍（週區塊抽樣）、去掉最好幾天剩多少、去掉 2020-03 兩週後的最差週保護"""
import io, contextlib
s_ = open('txf_night_fade.py', encoding='utf-8').read()
with contextlib.redirect_stdout(io.StringIO()): exec(s_)
A['g'] = [(X['M'][3][int(z.x)] / X['M'][0][int(z.e)] - 1) * 100 for _, z in A.iterrows()]; st = lambda m, sg: (lambda r: f'{len(r)} 次、反向每次毛 {r.mean():+.2f}%、勝率 {(r > 0).mean():.0%}、t {r.mean() / r.std(ddof=1) * len(r) ** .5:+.1f}' if len(r) > 2 else f'{len(r)} 次 {r.round(2).tolist()}')((-np.sign(sg[m]) * A.g[m]).to_numpy())
big = A.夜.abs() > 1; ov = A.隔夜.abs() > 1; no = A.夜.isna(); same = np.sign(A.夜) == np.sign(A.收夜開)
print('①'); print('  整段隔夜>1%、但沒有夜盤（連假後等）', st(ov & no, A.隔夜)); print('  整段隔夜>1%、夜盤不到 1%', st(ov & ~big & ~no, A.隔夜)); print('  兩者都 >1%', st(ov & big, A.夜)); print('  夜盤>1%、但到開盤整段不到 1%', st(big & ~ov, A.夜)); print('  夜盤>1% 且 05→08:45 同方向續走', st(big & same, A.夜)); print('  夜盤>1% 且 05→08:45 已回頭', st(big & ~same, A.夜)); print('  夜盤不到 1%，05→08:45 跳空>0.3% 反向', st(~big & ~no & (A.收夜開.abs() > .3), A.收夜開))
print('  2018-10 大跌週的隔夜：', A.loc['2018-10-04':'2018-10-12', ['夜', '收夜開', '隔夜', 'g']].round(2).to_string().replace('\n', '\n    '))
T, s, g, n, v = K['主規則 夜盤>1%']; W = pd.factorize(wk)[0]; nW = W.max() + 1; gs = [np.nonzero(W == i)[0] for i in range(nW)]; r_ = np.random.default_rng(3); S = [sh(v[np.concatenate([gs[i] for i in r_.integers(0, nW, nW)])]) for _ in range(3000)]
print('② 淨夏普', round(sh(v), 2), '95% 範圍', np.quantile(S, [.025, .975]).round(2), '；>1.5 的比例', round(np.mean(np.array(S) > 1.5), 2)); od_ = np.argsort(-v)
for k in (3, 5, 10): z = v.copy(); z[od_[:k]] = 0; print(f'  最好 {k} 天當作沒做：夏普 {sh(z):.2f}')
lw = w(v)[worst]; lw2 = lw[~lw.index.str.startswith(('2020-03-09', '2020-03-16'))]; print('  最差週平均：全部', round(np.expm1(lw).mean() * 100, 2), '去掉 2020-03 兩週', round(np.expm1(lw2).mean() * 100, 2)); print('  2020 占總獲利', f'{n[T.index.year == 2020].sum() / n.sum():.0%}', '｜一年次數', round(len(n) / len(D) * 246), '｜夜跌後做多占總獲利', f'{n[s > 0].sum() / n.sum():.0%}')
z = K['只做多（夜跌後）']; ls = np.asarray(A.夜 < -1); print('  對照：任一天 08:46 做多到收盤 平均毛', round(A.g.mean(), 3), '%'); vol = A.夜.rolling(20).std().shift(1); hv = (vol >= vol[A.夜.abs() > 1].median()) & (A.夜.abs() < 1); print('  對照：同樣高波動、但夜盤不到 1% 的日子 做多 平均毛', round(A.g[hv].mean(), 3), '%（', int(hv.sum()), '天）')
