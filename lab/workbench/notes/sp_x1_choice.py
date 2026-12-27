# O-185：使用者傾向主版本用 X1 50＋SP 50，理由「SP 的研究資源比 X1、定版少得多」
# 覆盤（先寫再跑）：
#   問題 1 「研究少」要換成數字：定版的樣本內績效要被高估多少，X1＋SP 才追平 X1＋定版？（每日扣固定報酬 h，回撤一起變深；同時列 SP 也扣 O-174 的高估 0.25 點／月）
#   問題 2 X1＋SP 拿去保留集（約 23.5 個月）驗收，分不分得出 SP 有用和沒用？
#     視窗：2007-01～2024-11-22 內每月起點、長 480 交易日（≈2024-11-25～2026-11-13）；配對路徑 300 條取前 60 條、取中位
#     情境：真 SP｜超額減半｜和大盤一樣（把 SP 每日報酬減常數，使全期年化＝大盤；波動、和 X1 的相關不變）｜現金
#     候選判準（事前列好，比「真 SP 通過率 − 和大盤一樣的通過率」）：C1 ΔCalmar(X1＋SP − X1) > −0.05；C2 > 0；C3 ≥ +0.15；C4 回撤淺 ≥2 點；C5 SP 單獨年化 > 大盤；C6 SP 單獨 Calmar > 大盤 +0.15（L-311B 判準 1）；C7＝C1 且 C5；C8＝C1 且 C6
#     已知 X1 在保留集大跌過（L-182、L-309B：−29.9%）→ 另列「X1 回撤 ≤ −20% 的視窗」
#   資料：和 O-183 同一批路徑（樣本內，2007-01～2024-11-22）；**不讀 2024-11-25 之後**。視窗高度重疊，只有約 9 段獨立 → 通過率只當粗估
from pathlib import Path
F2_ = Path(__file__).resolve().parent; T2_ = (F2_ / 'mix_three_books_b.py').read_text(encoding='utf-8').replace("Path(__file__).resolve().parent / 'mix_three_books.py'", "F2_ / 'mix_three_books.py'"); exec(T2_[:T2_.index("print('一、各段")])
import re, json
t_ = json.load(open(LAB / 'registry' / 'trials.json')); v_ = {}
for x in t_['log']: v_[x['id']] = v_.get(x['id'], 0) + x['variants']
TL = 'L-108P L-114 L-115 L-116 L-117 L-111 L-119 L-120 L-121 L-122 L-123 L-124 L-125 L-129 L-130 L-131 L-132 L-133 L-147 L-148 L-149 L-150 L-152 L-153 L-156 L-161 L-164 L-181 L-197 L-198 L-199 L-300 L-301 L-306'.split()
XL = 'L-165 L-166 L-167 L-168 L-169 L-170 L-173 L-174 L-175 L-176 L-177 L-178 L-179 L-182 L-183 L-184 L-188 L-191 L-195 L-196 L-305 L-307 L-309 L-309B L-310'.split()
print(f"〇、組合層變體數（L 系列）：定版線 {sum(v_.get(k, 0) for k in TL)}（L-113 以後）＋早期粗估 {t_['N0']}（大多是 T1、T2）；X1 線 {sum(v_.get(k, 0) for k in XL)}＋前身月營收線 73；SP 線 {sum(v_.get(k, 0) for k in ('L-311', 'L-311B'))}（但近高、名額、引擎沿用 X1）")
cal = lambda r: Q.met(r)[2]; MIX = lambda x, y, w=(.5, .5): mixn([x, y], w)
DB = {i: mixn([N['T2', .003][i], N['T1', .003][i]], (.6, .4)) for i in range(300)}; X_, S_P = N['X1', .003], N['SP', .003]; seg = (('2016–20', (Y >= 2016) & (Y <= 2020)), ('2021–24', Y >= 2021), ('2007–24', Y > 0))
print('\n一、定版被高估多少，X1＋SP 才追平 X1＋定版（Calmar 中位，60 條路徑）'); PT = range(0, 300, 5)
def tab(hs):
    a = np.array([[cal(MIX(X_[i], (1 + S_P[i]) * (1 - hs / 252) - 1)[m]) for _, m in seg] for i in PT]); a = np.median(a, 0); print(f'  X1＋SP（SP 年化先扣 {hs:.0%}）：' + '、'.join(f'{g} {v:.2f}' for (g, _), v in zip(seg, a)))
    for h in (0, .02, .04, .06, .08, .10, .12): b = np.median(np.array([[cal(MIX(X_[i], (1 + DB[i]) * (1 - h / 252) - 1)[m]) for _, m in seg] for i in PT]), 0); print(f'    定版年化扣 {h:.0%}：X1＋定版 ' + '、'.join(f'{g} {v:.2f}（SP 組 {u - v:+.2f}）' for (g, _), v, u in zip(seg, b, a)))
tab(0.); tab(.03)
print('  參考：定版單獨 2007–15 年化 ' + f"{np.median([Q.met(DB[i][Y <= 2015])[0] for i in PT]):.1%}、2016–24 {np.median([Q.met(DB[i][Y >= 2016])[0] for i in PT]):.1%}；減大盤 {np.median([Q.met(DB[i][Y <= 2015])[0] for i in PT]) - Q.met(ix[Y <= 2015])[0]:+.1%}／{np.median([Q.met(DB[i][Y >= 2016])[0] for i in PT]) - Q.met(ix[Y >= 2016])[0]:+.1%}；SP 減大盤 {np.median([Q.met(S_P[i][Y <= 2015])[0] for i in PT]) - Q.met(ix[Y <= 2015])[0]:+.1%}／{np.median([Q.met(S_P[i][Y >= 2016])[0] for i in PT]) - Q.met(ix[Y >= 2016])[0]:+.1%}；X1 減大盤 {np.median([Q.met(X_[i][Y <= 2015])[0] for i in PT]) - Q.met(ix[Y <= 2015])[0]:+.1%}／{np.median([Q.met(X_[i][Y >= 2016])[0] for i in PT]) - Q.met(ix[Y >= 2016])[0]:+.1%}")
print('\n二、保留集判準的分辨力（480 日視窗）'); P0 = list(range(0, 300, 5)); L_ = 480; WS = [a for a in st[:-1] if a + L_ <= len(Y)]
def shift(r, f):  # 全期對數年化拉到 大盤 + f ×（SP − 大盤）
    k = (np.log1p(r).mean() - np.log1p(ix).mean()) * (1 - f); return np.exp(np.log1p(r) - k) - 1
SC = {'真 SP': lambda r: r, '超額減半': lambda r: shift(r, .5), '和大盤一樣': lambda r: shift(r, 0.), '現金': lambda r: r * 0}
base = np.array([[Q.met(X_[i][a:a + L_])[:3] for a in WS] for i in P0]); bx = np.median(base, 0); ib = np.array([Q.met(ix[a:a + L_])[:3] for a in WS]); deep = bx[:, 1] <= -.20
RES = {}
def mixw(x, y):
    r = mixn([x, y], (.5, .5)); return r
for n, f in SC.items():
    s_ = [f(S_P[i]) for i in P0]; m_ = [mixw(X_[i], q) for i, q in zip(P0, s_)]
    A_ = np.array([[Q.met(q[a:a + L_])[:3] for a in WS] for q in m_]); dC = np.median(A_[:, :, 2] - base[:, :, 2], 0); dD = np.median(A_[:, :, 1] - base[:, :, 1], 0); dA = np.median(A_[:, :, 0] - base[:, :, 0], 0)
    if n == '現金': sa = np.zeros((len(WS), 3))
    else: sa = np.median(np.array([[Q.met(q[a:a + L_])[:3] for a in WS] for q in s_]), 0)
    C = {'C1 ΔCalmar>−0.05': dC > -.05, 'C2 >0': dC > 0, 'C3 ≥+0.15': dC >= .15, 'C4 回撤淺≥2點': dD >= .02, 'C5 SP 年化>大盤': sa[:, 0] > ib[:, 0], 'C6 SP Calmar>大盤+0.15': sa[:, 2] > ib[:, 2] + .15}
    C['C7 C1且C5'] = C['C1 ΔCalmar>−0.05'] & C['C5 SP 年化>大盤']; C['C8 C1且C6'] = C['C1 ΔCalmar>−0.05'] & C['C6 SP Calmar>大盤+0.15']; RES[n] = C
    print(f'  {n}：ΔCalmar 中位 {np.median(dC):+.2f}（10～90% {np.quantile(dC, .1):+.2f}～{np.quantile(dC, .9):+.2f}）、回撤 {np.median(dD) * 100:+.1f} 點、年化 {np.median(dA) * 100:+.1f} 點')
print(f'  視窗 {len(WS)} 個；X1 回撤 ≤ −20% 的 {deep.sum()} 個')
for lab, m in (('全部視窗', np.ones(len(WS), bool)), ('X1 回撤 ≤ −20%', deep)):
    print('  ' + lab); [print(f'    {c}：' + '、'.join(f'{n} {RES[n][c][m].mean():.0%}' for n in SC) + f'；差 {RES["真 SP"][c][m].mean() - RES["和大盤一樣"][c][m].mean():+.0%}') for c in RES['真 SP']]
# 補（看過第二段後加；只為選保留集判準，仍是樣本內）：SP 單獨年化 − 大盤 的門檻；門檻＝樣本內的一半（同草稿附報 1 的做法）為主，其他並列
print('\n三、「SP 單獨年化 − 大盤」門檻（480 日視窗）'); EX = {}
for n, f in list(SC.items())[:3]: EX[n] = np.median(np.array([[Q.met(q[a:a + L_])[0] for a in WS] for q in (f(S_P[i]) for i in P0)]), 0) - ib[:, 0]; print(f'  {n}：中位 {np.median(EX[n]) * 100:+.1f} 點（10～90% {np.quantile(EX[n], .1) * 100:+.1f}～{np.quantile(EX[n], .9) * 100:+.1f}）')
for h in (0, .05, .08, .09, .10, .12): print(f'  ≥ +{h:.0%}：全部 ' + '、'.join(f'{n} {(EX[n] >= h).mean():.0%}' for n in EX) + '｜X1 大跌窗 ' + '、'.join(f'{n} {(EX[n][deep] >= h).mean():.0%}' for n in EX))
print('四、X1＋SP 對 X1＋定版 的 480 日視窗'); db = np.median(np.array([[Q.met(q[a:a + L_])[:3] for a in WS] for q in (mixw(X_[i], DB[i]) for i in P0)]), 0); sp = np.median(np.array([[Q.met(q[a:a + L_])[:3] for a in WS] for q in (mixw(X_[i], S_P[i]) for i in P0)]), 0); y0 = np.array([Y[a] for a in WS])
for lab, m in (('全部', y0 > 0), ('起點 2007–15', y0 <= 2015), ('起點 2016 後', y0 >= 2016), ('X1 大跌窗', deep)): print(f'  {lab}（{m.sum()}）：X1＋SP Calmar 較高 {(sp[m, 2] > db[m, 2]).mean():.0%}、年化較高 {(sp[m, 0] > db[m, 0]).mean():.0%}、回撤較淺 {(sp[m, 1] > db[m, 1]).mean():.0%}；中位差 Calmar {np.median(sp[m, 2] - db[m, 2]):+.2f}、年化 {np.median(sp[m, 0] - db[m, 0]) * 100:+.1f} 點、回撤 {np.median(sp[m, 1] - db[m, 1]) * 100:+.1f} 點')
