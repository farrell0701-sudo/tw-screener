# O-225 查核（看過第一段之後）：第 1 天 −0.49% 是真的，還是「個股從開盤算、大盤從昨收算」造成的？
#   ①全股池同口徑的第 1 天 ②改用減股池平均（同樣從開盤算，口徑一致）③改用收盤進場
from pathlib import Path
import io, contextlib
SRC = Path(__file__).with_name('weak_fresh_vs_stay.py').read_text(encoding='utf-8')
with contextlib.redirect_stdout(io.StringIO()): exec(SRC[:SRC.index("s_ = K.sample(3")])
P = O[O.al] if 'al' in O else O; pm = {h: O.groupby('t')[f'm{h}'].mean() for h in H}; print('全股池 減大盤（開盤起算）：' + '｜'.join(f'{h} 日 {pm[h].mean() * 100:+.2f}' for h in H) + f'；隔日開盤跳空 股池 {O.groupby("t").gap.mean().mean() * 100:+.2f}%、反 SP {K.merge(O[["t", "j", "gap"]], on=["t", "j"], suffixes=("", "_"))["gap"].mean() * 100:+.2f}%')
for h in H: K[f'p{h}'] = K[f'm{h}'] - K.t.map(pm[h]); K[f'c{h}'] = np.nan
K['p6_20'] = K.m6_20 - K.t.map(O.groupby('t').m6_20.mean()); K['p21_50'] = K.m21_50 - K.t.map(O.groupby('t').m21_50.mean())
i, t = K.j.to_numpy(), K.t.to_numpy()
for h in H[1:]: K[f'c{h}'] = C_[t + h, i] / C_[t + 1, i] - TR[t + h] / TR[t + 1]
GR = {'剛進（全部）': ~K.stay, '  營收變差': K.rev, '續留': K.stay, '反 SP 全部': K.G3}
print('\n減股池平均（口徑一致）｜' + '｜'.join(f'{h} 日' for h in H)); [print(f'{n}｜' + '｜'.join(f'{mt(m, f"p{h}").mean() * 100:+.2f}' for h in H)) for n, m in GR.items()]
print('\n減股池，分段'); [print(f'{n}｜第 1～5 日 {fm(bs(mt(m, "p5")))}（每天 {mt(m, "p5").mean() * 20:+.3f}）｜第 6～20 日 {fm(bs(mt(m, "p6_20")))}（每天 {mt(m, "p6_20").mean() * 100 / 15:+.3f}）｜第 21～50 日 {fm(bs(mt(m, "p21_50")))}') for n, m in GR.items()]
print('\n隔日收盤進場、減大盤（口徑一致）：'); [print(f'{n}｜' + '｜'.join(f'到第 {h} 日 {mt(m, f"c{h}").mean() * 100:+.2f}' for h in H[1:])) for n, m in GR.items()]
print('\n剛進 − 續留（減股池，同一件事）20 日', fm(bs((mt(~K.stay, 'p20') - mt(K.stay, 'p20')).dropna())), '｜收盤進場到第 5 日', fm(bs((mt(~K.stay, 'c5') - mt(K.stay, 'c5')).dropna())))
a = mt(~K.stay, 'p5').mean() * 20; b = mt(~K.stay, 'p6_20').mean() * 100 / 15; print(f'改用一致口徑後「集中在前幾天」：前 5 日每天 {a:+.3f}、後 15 日每天 {b:+.3f}、前 5 日合計 {mt(~K.stay, "p5").mean() * 100:+.2f}% →', '✓' if mt(~K.stay, 'p5').mean() <= -.005 and a <= 2 * b else '✗')
