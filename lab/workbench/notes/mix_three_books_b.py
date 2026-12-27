# O-183 統計（標準見 mix_three_books.py）
from pathlib import Path
S0 = (Path(__file__).resolve().parent / 'mix_three_books.py').read_text(encoding='utf-8'); exec(S0[:S0.index("if __name__ == '__main__':")])
P = lambda v, k=1: f'{v * 100:+.{k}f}'; Y = np.asarray(ds.year); mo = np.asarray(ds.to_period('M').astype('int64')); tr_ = np.asarray(d.taiex_tr, float); ix = (tr_[1:] / tr_[:-1] - 1)[i0 - 1:T - 1]; SB = (1000, 2000, 3000)
Z = {j: job(j)[1] for j in JOBS}; N = {(k, sl): np.array([Z[k, sb, p, sl][0] for sb in SB for p in range(100) if (k, sb, p, sl) in Z]) for k in ('T1', 'T2', 'SP', 'X1') for sl in (.003, .0015) if (k, 1000, 0, sl) in Z}
st = np.r_[0, np.nonzero(np.diff(mo))[0] + 1, len(mo)]
def mixn(parts, W, cost=.0107):
    W = np.array(W, float); E_ = np.log1p(np.array(parts)); w = W.copy(); o = np.empty(E_.shape[1])
    for u, v in zip(st[:-1], st[1:]): c = .5 * np.abs(w - W).sum() * cost; g = np.exp(np.cumsum(E_[:, u:v], 1)); e = (1 - c) * (W @ g); o[u:v] = np.r_[e[0], e[1:] / e[:-1]] - 1; w = W * g[:, -1]; w /= w.sum()
    return o
KS = ('X1', 'SP', 'T2', 'T1'); W = {'甲 X1 50＋SP 50': (.5, .5, 0, 0), '乙 X1 50＋定版 50': (.5, 0, .3, .2), '丙 各 1/3': (1 / 3, 1 / 3, .2, 1 / 3 * .4), '丁 X1 50＋定版 25＋SP 25': (.5, .25, .15, .1), 'X1': (1, 0, 0, 0), 'SP': (0, 1, 0, 0), '定版': (0, 0, .6, .4)}
A = {n: np.array([mixn([N[k, .003][i] for k in KS], w) for i in range(300)]) for n, w in W.items()}; A['大盤'] = ix[None]; AO = {n: np.array([mixn([N[k, .0015 if k[0] == 'T' else .003][i] for k in KS], w) for i in range(100)]) for n, w in W.items() if n not in ('X1', 'SP', '甲 X1 50＋SP 50')}
SG = (('2007–15', Y <= 2015), ('2016–20', (Y >= 2016) & (Y <= 2020)), ('2021–24', Y >= 2021), ('全期', Y > 0)); f3 = lambda v: '{:.1%}／{:.1%}／{:.2f}'.format(*v); M = {n: {g: np.array([Q.met(r[m])[:3] for r in a]) for g, m in SG} for n, a in A.items()}
print('一、各段 年化／回撤／Calmar（統一滑價 0.30%，300 路徑中位）'); [print(f'  {n}：' + '、'.join(f'{g} {f3(np.median(M[n][g], 0))}' for g, _ in SG)) for n in A]
print('\n原設滑價（定版 0.15%，100 路徑）'); [print(f'  {n}：' + '、'.join(f'{g} {f3(np.median([Q.met(r[m])[:3] for r in a], 0))}' for g, m in SG)) for n, a in AO.items()]
print('\n二、判準（− 乙 X1 50＋定版 50）'); bs = '乙 X1 50＋定版 50'; rg = np.random.default_rng(183)
def bp(a, b, m, n=2000): u, v = a[:, m].mean(0), b[:, m].mean(0); L = len(u); o = []; [o.append((lambda I: Q.met(u[I])[2] - Q.met(v[I])[2])(((rg.integers(0, L, L // 60 + 1)[:, None] + np.arange(60)) % L).ravel()[:L])) for _ in range(n)]; return np.mean(np.array(o) > 0)
for n in ('丙 各 1/3', '丁 X1 50＋定版 25＋SP 25', '甲 X1 50＋SP 50'):
    df = [np.median(M[n][g][:, 2]) - np.median(M[bs][g][:, 2]) for g in ('2016–20', '2021–24', '全期')]; sd = [[np.median(M[n][g][i * 100:i * 100 + 100, 2]) - np.median(M[bs][g][i * 100:i * 100 + 100, 2]) for i in range(3)] for g in ('2016–20', '2021–24')]; ok = df[0] + df[1] > 0 and min(df[:2]) > -.05
    print(f'  {n}：2016–20 {df[0]:+.2f}、2021–24 {df[1]:+.2f}、合計 {df[0] + df[1]:+.2f}、全期 {df[2]:+.2f} {"✓" if ok else "✗"}；三組種子 ' + '｜'.join('／'.join(f'{x:+.2f}' for x in q) for q in sd) + f'；2016–24 區塊抽樣 P(較好) {bp(A[n], A[bs], Y >= 2016):.0%}')
    do = [np.median([Q.met(r[m])[2] for r in AO[n]]) - np.median([Q.met(r[m])[2] for r in AO[bs]]) for g, m in SG[1:3]] if n in AO else None; print(f'     原設滑價：{do[0]:+.2f}／{do[1]:+.2f}') if do else None
bm = np.array([np.prod(1 + ix[mo == m]) - 1 for m in np.unique(mo)]); bl = np.array([np.prod(1 + ix[Y == y]) - 1 for y in range(2007, 2025)])
def stat(r):
    n = np.cumprod(1 + r); dd = n / np.maximum.accumulate(np.r_[1, n])[1:] - 1; uw = c = 0
    for v in dd < -1e-9: c = c + 1 if v else 0; uw = max(uw, c)
    m = np.array([np.prod(1 + r[a:b]) - 1 for a, b in zip(st[:-1], st[1:])]); y = np.array([np.prod(1 + r[Y == q]) - 1 for q in range(2007, 2025)]); r12, b12 = (np.convolve(np.log1p(q), np.ones(12), 'valid') for q in (m, bm))
    return dict(年化=n[-1] ** (252 / len(r)) - 1, 最大回撤=dd.min(), 年波動=r.std() * 252 ** .5, 夏普=r.mean() / r.std() * 252 ** .5, 月勝率=(m > 0).mean(), 最差月=m.min(), 最差單日=r.min(), 最久水下=uw, 跌逾10比例=(dd < -.1).mean(), 賺錢年=(y > 0).sum(), 贏大盤年=(y > bl).sum(), 滾動12虧=(r12 < 0).mean(), 滾動12輸大盤=(r12 < b12).mean(), 大盤漲月=m[bm > 0].mean(), 大盤跌月=m[bm <= 0].mean(), 大盤跌5月=m[bm <= -.05].mean(), beta=np.polyfit(bm, m, 1)[0])
print('\n三、總表'); print(pd.DataFrame({n[:9]: pd.DataFrame([stat(r) for r in a[::3]]).median() for n, a in A.items()}).round(3).to_string())
print('\n四、逐年'); YA = {n: np.array([np.median([np.prod(1 + r[Y == y]) - 1 for r in a]) for y in range(2007, 2025)]) for n, a in A.items()}; [print(f'  {n}：' + ' '.join(f'{y % 100:02d}:{v * 100:+.0f}' for y, v in zip(range(2007, 2025), YA[n]))) for n in A]
print('\n五、急跌段'); [print(f'  {a}～{b}：' + '、'.join(f'{n[:3].strip()} {np.median([np.prod(1 + r[(ds >= a) & (ds <= b)]) - 1 for r in q]):+.0%}' for n, q in A.items())) for a, b in Q.CRASH]
g = {n: a.mean(0) for n, a in A.items()}; e = np.cumprod(1 + g['X1']); mk = np.zeros(len(e), bool); print('  X1 最深 5 段（平均路徑）')
for _ in range(5):
    ee = np.where(mk, np.nan, e); pk = pd.Series(ee).cummax().to_numpy(); dd = ee / pk - 1; b = int(np.nanargmin(dd)); a = int(np.nanargmax(ee[:b + 1])); en = next((q for q in range(b, len(e)) if e[q] >= e[a]), len(e) - 1); mk[a:en + 1] = True; print(f'    {ds[a].date()}→{ds[b].date()}：' + '、'.join(f'{n[:3].strip()} {np.prod(1 + v[a + 1:b + 1]) - 1:+.1%}' for n, v in g.items()))
mm = pd.DataFrame({n: [np.prod(1 + v[a:b]) - 1 for a, b in zip(st[:-1], st[1:])] for n, v in g.items()}); al = mm.sub(mm['大盤'], axis=0); print('\n六、月相關（減大盤後）：' + '、'.join(f'{a}–{b} {mm[a].corr(mm[b]):.2f}（{al[a].corr(al[b]):.2f}）' for a, b in (('X1', 'SP'), ('X1', '定版'), ('SP', '定版')))); dn = ix < -.02; print('  大盤跌 >2% 的日子（' + str(dn.sum()) + ' 日）平均：' + '、'.join(f'{n[:3].strip()} {P(v[dn].mean(), 2)}' for n, v in g.items()) + '；同日相關 ' + '、'.join(f'{a}–{b} {np.corrcoef(g[a][dn], g[b][dn])[0, 1]:.2f}' for a, b in (('X1', 'SP'), ('X1', '定版'), ('SP', '定版'))))
print('  平均投入：' + '、'.join(f'{k} {np.mean([Z[k, sb, p, .003][1] for sb in SB for p in range(100)]):.0%}' for k in KS))
print('\n七、容量（2021–24，部位÷20 日均額；總資金 300 萬的第 99 百分位；10% 對應的總資金）'); cj = {c: j for j, c in enumerate(B.keys)}; PR = {}
for k in ('T1', 'T2'): v = np.array([sz / AM[dt.get_loc(dd) - 1, cj[c]] for p in range(10) for c, dd, sz in Z[k, 1000, p, .003][2] if dd.year >= 2021]); PR[k] = v[np.isfinite(v)]
for k in ('X1', 'SP'): S = Q.SIM[k]; v = np.concatenate([1 / max(len(c), 10) / AM[a, c] for a in S.rd if dt[a].year >= 2021 and dt[a] <= END for c in [S.lists(a)] if len(c)]); PR[k] = v[np.isfinite(v)]
q99 = {k: np.percentile(v, 99) for k, v in PR.items()}; print('  單本 300 萬：' + '、'.join(f'{k} {3e6 * v:.1%}' for k, v in q99.items()))
for n, w in W.items(): c = {k: a * q99[k] for k, a in zip(KS, w) if a > 0}; m = max(c, key=c.get); print(f'  {n}：總資金 300 萬最緊的是 {m} {3e6 * c[m]:.1%} → 10% 約 {.1 / c[m] / 1e4:,.0f} 萬')
