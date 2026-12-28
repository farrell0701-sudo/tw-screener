"""O-202 第二輪（看過主結果後加；仍只看 2017-05～2020）：互補效果是不是只靠 2020-02～04；疊加在 X1＋SP 上有沒有用。份量固定 0.5 倍與 1 倍，不挑。"""
import io, contextlib
s_ = open('txf_h60ma.py', encoding='utf-8').read()
with contextlib.redirect_stdout(io.StringIO()): exec(s_.replace('Path(__file__)', "Path('txf_h60ma.py')"))
wn = np.expm1(w(Nn)); q = pd.DataFrame({'組合': np.expm1(bw) * 100, '策略': wn * 100})[worst.to_numpy()]; q['危機'] = [k[:7] in ('2020-02', '2020-03', '2020-04') for k in q.index]; print(q.sort_values('組合').round(2).to_string())
a = q.策略; print('全部', len(q), '週 平均', round(a.mean(), 2), '中位', round(a.median(), 2), '為正', f'{(a > 0).mean():.0%}'); z = q[~q.危機]; print('去 2020-02～04', len(z), '週 組合平均', round(z.組合.mean(), 2), '策略平均', round(z.策略.mean(), 2), '中位', round(z.策略.median(), 2), '為正', f'{(z.策略 > 0).mean():.0%}')
L_ = np.where(P > 0, 1, 0); S_ = np.where(P < 0, 1, 0); dl = lambda v: pd.Series(v).groupby(td).sum().reindex(D).fillna(0).to_numpy(); print('毛報酬年化：多單', f'{dl(np.r_[0, c[1:] / c[:-1] - 1] * L_).mean() * 246:.1%}', '空單', f'{dl(np.r_[0, c[1:] / c[:-1] - 1] * -S_).mean() * 246:.1%}')
al = pd.Series(np.r_[0, c[1:] / c[:-1] - 1]).groupby(td).sum().reindex(D).fillna(0).to_numpy()
for nm, m in (('全期', np.ones(len(D), bool)), ('去 2020-02～04', ~cri)):
    print(nm); 
    for l, v in (('X1＋SP', B), ('X1＋SP 75%＋現金', .75 * B), ('＋0.5 倍本策略', B + .5 * Nn), ('＋1 倍本策略', B + Nn)): v = v[m]; print(f'  {l}：年化 {ann(v):.1%} 回撤 {mdd(v):.1%} 夏普 {sh(v):.2f} Calmar {ann(v) / -mdd(v):.2f}')
dif = [sh(B[i] + .5 * Nn[i]) - sh(B[i]) for i in (((rng.integers(0, len(D), len(D) // 60 + 1)[:, None] + np.arange(60)) % len(D)).ravel()[:len(D)] for _ in range(2000))]; print('＋0.5 倍 夏普差 60 日塊 95%', np.quantile(dif, [.025, .975]).round(2), '>0', f'{np.mean(np.array(dif) > 0):.0%}')
