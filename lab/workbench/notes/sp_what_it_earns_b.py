# 觀察 O-166 補充（看過第一輪後的查證）：①SP近高 的防守力是不是「沒股票的月份被略過」或「近高條件」造成——同月比、四池都加近高 ②下跌月的差距是否只是平均優勢 ③換手 ④崩盤另一種定義
from pathlib import Path
s0 = Path(__file__).with_name('sp_what_it_earns.py').read_text(encoding='utf-8'); s0 = s0[:s0.index("print(f'{len(M)} 個月；每月檔數")]
s0 = s0.replace("'U': uo, 'W':", "'U': uo, 'U近高': uo[DH[a, uo] >= -.05], 'X1近高': uo[(R4[a, uo] >= q4) & (DH[a, uo] >= -.05)], 'T近高': uo[(TL[a, uo] >= qt) & (DH[a, uo] >= -.05)], 'W':").replace("**{'n' + c: len(G[c]) for c in PN},", "**{'n' + c: len(G[c]) for c in PN + ['U近高', 'X1近高', 'T近高']}, **{'S' + c: G[c] for c in PN},"); exec(s0)
N4 = ['SP近高', 'X1近高', 'T近高', 'U近高']; g = M[N4].notna().all(axis=1); print(f'四池近高都 ≥3 檔的月份 {g.sum()}／{len(M)}；SP近高 <3 檔的月份：U 平均 {P(M.U[M["SP近高"].isna()].mean())}、其中 U 下跌 {(M.U[M["SP近高"].isna()] < 0).mean():.0%}；檔數 ' + '、'.join(f'{c} {M["n" + c].mean():.0f}' for c in N4))
CS = ['SP', 'X1池', 'T_ld池', 'U'] + N4 + ['大盤']
print('一、相同月份比較（點／月）')
for n, m in (('全部', g), ('X1池 跌', g & (M['X1池'] < 0)), ('X1池 跌 ≥5%', g & (M['X1池'] <= -.05)), ('T_ld池 跌', g & (M['T_ld池'] < 0)), ('U 跌', g & (M.U < 0)), ('U 跌 ≥5%', g & (M.U <= -.05)), ('U 漲', g & (M.U > 0))): print(f'  {n}（{int(m.sum())} 月）：' + '、'.join(f'{c} {P(M[c][m].mean())}' for c in CS))
print('  近高條件本身（近高 − 整池，同月）：' + '；'.join(f'{a} 全部 {fm(bs((M[b] - M[a])[g], M.y[g]))}、U 跌月 {fm(bs((M[b] - M[a])[g & (M.U < 0)], M.y[g & (M.U < 0)]))}' for a, b in (('U', 'U近高'), ('SP', 'SP近高'), ('X1池', 'X1近高'), ('T_ld池', 'T近高'))))
z = lambda c, m: fm(bs((M['SP近高'] - M[c])[m], M.y[m])); print('  SP近高 − 其他近高：' + '；'.join(f'− {c} 全部 {z(c, g)}、U 跌月 {z(c, g & (M.U < 0))}、U 漲月 {z(c, g & (M.U > 0))}' for c in N4[1:]))
print('二、下跌月的差距 vs 平時的差距（SP − 對手）')
for o in ('X1池', 'T_ld池', 'U'): v = M.SP - M[o]; w = two(v, M.U < 0, M.U >= 0); print(f'  SP − {o}：全部 {fm(bs(v, M.y))}、U 跌月 {P(v[M.U < 0].mean())}、U 漲月 {P(v[M.U >= 0].mean())}、跌 − 漲 {fm(w)}{sig(w)}')
print('  對手相對弱（輸 U）的月份，SP 贏 U：' + '；'.join(f'{o} 輸 U {fm(bs(E["SP"][M[o] < M.U], M.y[M[o] < M.U]))}、贏 U {fm(bs(E["SP"][M[o] >= M.U], M.y[M[o] >= M.U]))}' for o in ('X1池', 'T_ld池')))
print('三、每月換手（新進比例）：' + '、'.join(f'{c} {np.mean([1 - len(set(x) & set(y)) / max(len(y), 1) for x, y, k in zip(M["S" + c][:-1], M["S" + c][1:], np.diff(M.i)) if k == 1 and len(y)]):.0%}' for c in PN) + f'；來回成本 1.07% × 換手 → 每月 ' + '、'.join(f'{c} {np.mean([1 - len(set(x) & set(y)) / max(len(y), 1) for x, y, k in zip(M["S" + c][:-1], M["S" + c][1:], np.diff(M.i)) if k == 1 and len(y)]) * 1.07:.2f}' for c in PN))
print('四、崩盤改定義（T_ld池 − U 最差 10%；X1池 − U 最差 10%；同月，SP 不參與挑選）')
for o in ('T_ld池', 'X1池'): v = M[o] - M.U; m = v <= v.quantile(.1); print(f'  {o} − U ≤ {P(v.quantile(.1))}（{int(m.sum())} 月）：' + '、'.join(f'{c} {P(M[c][m].mean())}' for c in AL) + f'；SP 贏 U {fm(bs(E["SP"][m], M.y[m]))}、SP 為正 {(M.SP[m] > 0).mean():.0%}')
cr = pd.Series(False, M.index)
for k in (M.y <= 2015, M.y > 2015): cr |= k & (M.WML <= M.WML[k].quantile(.10))
print('五、崩盤月近高四池（同月、各 ≥3 檔）', int((cr & g).sum()), '月：' + '、'.join(f'{c} {P(M[c][cr & g].mean())}' for c in CS)); x = cr & ~M.y.isin([2009]); print('  去掉 2009 年：SP 贏 U', fm(bs(E['SP'][x], M.y[x])), '、X1池', fm(bs(E['X1池'][x], M.y[x])), '、T_ld池', fm(bs(E['T_ld池'][x], M.y[x])), f'（{int(x.sum())} 月）')
print('六、對大盤（加權報酬指數）的勝負：' + '；'.join(f'{n} ' + '、'.join(f'{c} {P((M[c] - M["大盤"])[m].mean())}' for c in ('SP', 'X1池', 'T_ld池')) for n, m in (('漲勢廣', (M['大盤'] > 0) & (M.U >= M['大盤'])), ('權值帶動', (M['大盤'] > 0) & (M.U < M['大盤'])), ('大盤跌', M['大盤'] <= 0))))
