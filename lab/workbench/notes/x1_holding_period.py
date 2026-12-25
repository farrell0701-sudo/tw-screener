# 觀察 O-151（奇數）：X1 主候選的持有期與換股節奏——更短的事件窗、更長的持有（使用者轉貼的想法）
# 事前寫定：
#   長持有＝資金分 K 份，每月輪一份換股、每份抱 K 個月（K＝2／3／4／6；K＝1 現行）；同一份內續選者不賣；名單、1／max(n,5)、來回 1.07%、隔日開盤同 O-133
#   短窗＝換股隔日開盤買、抱 5／10／15 個交易日全賣、其餘時間現金（沿用 O-145）
#   標準：兩期 ΔCalmar 都 ≥ +0.15，且兩期都勝過「現行縮放到同波動」；季換股另列 3 個起始月各自的結果（看運氣）
#   解釋用：同一批名單固定不動，第 1～6 個月各自的超額（減可交易池等權）
#   資料：奇數、2005-06～2024-11-24
from pathlib import Path
f0 = Path(__file__).resolve().parent / 'x1_timing_sensitivity.py'; s0 = f0.read_text(encoding='utf-8'); exec(s0[:s0.index("ms = sorted(")])
EX = [e for e in shift(1) if S0 <= e < CUTI]; z0 = int(np.searchsorted(np.asarray(cal), np.datetime64('2005-09-01'))); KEEP = np.arange(len(cal)) >= z0; e1, e2 = E_ & KEEP, ~E_ & KEEP
r1, rc = run(EX); B0 = met(r1, e1), met(r1, e2); vol = lambda r, k: r[k].std() * 252 ** .5
def turn(ex, hold=None):
    w0, s = {}, 0
    for e in ex: j = lst(e - 1); w = dict.fromkeys(j.tolist(), 1 / max(len(j), MN)); s += sum(max(w.get(k, 0) - w0.get(k, 0), 0) for k in w); w0 = {} if hold else w
    return s / 19.9
def expo(ex, hold=None, K=1):
    a = np.zeros(len(dt))
    for i, e in enumerate(ex): n = len(lst(e - 1)); nx = ex[i + 1] if i + 1 < len(ex) else CUTI; a[e:min(nx, e + hold) if hold else nx] = n / max(n, MN)
    return a[A0:A1][KEEP].mean()
def show(nm, r, tv, xp):
    a, b = met(r, e1), met(r, e2); s = [met(r1 * vol(r, k) / vol(r1, k), k)[2] for k in (e1, e2)]; mo = (pd.Series(1 + r[KEEP]).groupby(cal[KEEP].to_period('M')).prod() - 1).to_numpy(); w5 = np.sort(mo)[:max(1, len(mo) // 20)].mean(); print(f'{nm}：{fm(a)}｜{fm(b)}；波動 {vol(r, e1):.0%}｜{vol(r, e2):.0%}；ΔCalmar {a[2] - B0[0][2]:+.2f}｜{b[2] - B0[1][2]:+.2f}；同波動的現行 {s[0]:.2f}｜{s[1]:.2f}；年換手 {tv:.1f} 倍、曝險 {xp:.0%}；最差 5% 月 {w5:.1%}；每年 − 現行 {yd(np.where(KEEP, r, 0), np.where(KEEP, r1, 0))}')
print('年化／最大回撤／Calmar，2005-09～2015｜2016～2024-11'); show('現行：每月換', r1, turn(EX), expo(EX))
print('\n一、更短'); [show(f'只抱 {h} 日', run(EX, hold=h)[0], turn(EX, h), expo(EX, h)) for h in (5, 10, 15)]
print('\n二、更長（資金分 K 份、每月輪一份，每份抱 K 個月）'); PH = {}
for K in (2, 3, 4, 6): PH[K] = [run(EX[p::K])[0] for p in range(K)]; show(f'抱 {K} 個月', np.mean(PH[K], 0), np.mean([turn(EX[p::K]) for p in range(K)]), np.mean([expo(EX[p::K]) for p in range(K)]))
print('\n三、一次全換、每 K 個月一次：不同起始月的結果（Calmar 前期｜後期；年化）'); [print(f'每 {K} 個月：' + '；'.join(f'起始 {p + 1}：{met(r, e1)[2]:.2f}｜{met(r, e2)[2]:.2f}（{met(r, e1)[0]:+.0%}｜{met(r, e2)[0]:+.0%}）' for p, r in enumerate(PH[K]))) for K in (2, 3)]
print('\n四、同一批名單固定不動，第 k 個月（每 21 日）的報酬、超額'); rows = {k: [] for k in range(1, 7)}
for e in EX:
    if e + 6 * 21 >= CUTI: continue
    j = lst(e - 1); j = j[X.V[e, j] & (X.OA[e, j] > 0)]; u = np.nonzero(X.U[e - 1] & (X.Cf[e - 1] > 0))[0]
    if not len(j): continue
    for k in rows: a, b = e - 1 + (k - 1) * 21, e - 1 + k * 21; g = lambda q: np.clip(X.Cf[b, q] / X.Cf[a, q] - 1, -.9, 3); rows[k].append((dt[e].year, g(j).mean(), g(j).mean() - np.nanmean(g(u)), g(j).std() if len(j) > 1 else np.nan))
for k, v in rows.items(): v = np.array(v); y = v[:, 0] - 2005; s, n = np.bincount(y.astype(int), v[:, 2], 20), np.bincount(y.astype(int), minlength=20); z = WTy * 20 @ s / np.maximum(WTy * 20 @ n, 1); print(f'第 {k} 個月：報酬 {v[:, 1].mean() * 100:+.2f}%、超額 {v[:, 2].mean() * 100:+.2f}（{np.percentile(z, 2.5) * 100:+.2f}～{np.percentile(z, 97.5) * 100:+.2f}；{v[y <= 10, 2].mean() * 100:+.2f}／{v[y > 10, 2].mean() * 100:+.2f}）')
bear = (pd.Series(np.asarray(d.taiex_tr, float)) < pd.Series(np.asarray(d.taiex_tr, float)).rolling(200).mean()).shift(1).fillna(False).to_numpy(bool)[A0:A1]; print('\n五、大盤（報酬指數）200 日線下的年化報酬與曝險：', '；'.join(f'{n} {r[bear & KEEP].mean() * 252:+.0%}' for n, r in (('每月換', r1), ('抱 2 個月', np.mean(PH[2], 0)), ('抱 3 個月', np.mean(PH[3], 0)), ('抱 6 個月', np.mean(PH[6], 0)))), f'（占 {(bear & KEEP).sum() / KEEP.sum():.0%} 的天數）'); c0 = np.r_[1, np.cumprod(1 + r1[KEEP])]
for a_, b_ in (('2008-05-20', '2008-10-28'), ('2020-01-20', '2020-03-23'), ('2021-12-30', '2022-10-25')): k = (cal >= a_) & (cal <= b_); print(f'{a_}～{b_}：' + '、'.join(f'{n} {np.prod(1 + r[k]) - 1:+.0%}' for n, r in (('每月換', r1), ('2 個月', np.mean(PH[2], 0)), ('3 個月', np.mean(PH[3], 0)), ('6 個月', np.mean(PH[6], 0)))))
