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
print('\n===== 補充（使用者追問）：1 個月 vs 2 個月（兩半資金輪流、各自滾動、第一個月只買 50%）=====')
def two(ex, start=0, reb=None):
    """兩半各自滾動；第二半晚一個月才進場；reb＝每隔幾次換股把兩半拉回各 50%（只在該半換股時補差額，忽略額外成本）"""
    a, b = run(ex[start::2])[0], run(ex[start + 1::2])[0]; na, nb = np.cumprod(1 + a), np.cumprod(1 + b); s = (na + nb) / 2; return np.r_[s[0], s[1:] / s[:-1]] - 1, na, nb
r2, na, nb = two(EX); r2b, *_ = two(EX, 1); mean2 = np.mean(PH[2], 0)
for nm, r in (('1 個月', r1), ('2 個月・兩半各自滾動（你的做法）', r2), ('同上・晚一個月開始', r2b), ('2 個月・每日拉回各半（原測試）', mean2)): a, b, c = met(r, e1), met(r, e2), met(r, KEEP); m_ = (pd.Series(1 + r[KEEP]).groupby(cal[KEEP].to_period('M')).prod() - 1); print(f'{nm}：{fm(a)}｜{fm(b)}｜全期 {fm(c)}；最差 5% 月 {np.sort(m_)[:len(m_) // 20].mean():.1%}、賺錢月 {(m_ > 0).mean():.0%}、最差 12 個月 {((1 + m_).rolling(12).apply(np.prod, raw=True) - 1).min():.0%}')
w = na / (na + nb); print(f'兩半差距：第一半占比 期末 {w[-1]:.0%}、範圍 {w[KEEP].min():.0%}～{w[KEEP].max():.0%}；兩半月報酬相關 {np.corrcoef(PH[2][0][KEEP], PH[2][1][KEEP])[0, 1]:.2f}')
Y = pd.DataFrame({'1個月': pd.Series(1 + r1[KEEP]).groupby(yc[KEEP]).prod() - 1, '2個月': pd.Series(1 + r2[KEEP]).groupby(yc[KEEP]).prod() - 1}) * 100; Y['差'] = Y['2個月'] - Y['1個月']; print(Y.round(0).astype(int).T.to_string())
print('\n滑價敏感度（每邊滑價；Calmar 前期｜後期、全期年化）'); C1_ = C1
for sl in (.003, .005, .008, .01):
    C1 = (.0017 + .003 + 2 * sl) / 2; q1, q2 = run(EX)[0], two(EX)[0]; print(f'每邊 {sl:.1%}：1 個月 {met(q1, e1)[2]:.2f}｜{met(q1, e2)[2]:.2f}、{met(q1, KEEP)[0]:+.1%}；2 個月 {met(q2, e1)[2]:.2f}｜{met(q2, e2)[2]:.2f}、{met(q2, KEEP)[0]:+.1%}')
C1 = C1_
print('\n回撤比較（1 個月版 ≥15% 的回撤段內，兩版各跌多少）'); n1 = np.cumprod(1 + np.where(KEEP, r1, 0)); pk = np.maximum.accumulate(n1); dd = n1 / pk - 1; i = 0; n2 = np.cumprod(1 + np.where(KEEP, r2, 0))
while i < len(dd):
    if dd[i] < 0:
        j = i
        while j < len(dd) and dd[j] < 0: j += 1
        k = i + int(dd[i:j].argmin())
        if dd[k] <= -.15: print(f'  {cal[i - 1].date()}～{cal[k].date()}：1 個月 {dd[k]:.0%}、2 個月 {n2[k] / n2[i - 1] - 1:.0%}')
        i = j
    else: i += 1
print('\n操作面（全部代碼、只看部位不看報酬，2005-01～2024-12）'); AM_ = np.asarray(wb.f('amt', n=20).a) if hasattr(wb, 'f') else None; RR_ = [t for t in X.rd if pd.Timestamp('2005-01-01') <= dt[t] <= pd.Timestamp('2024-12-31')]; W0 = {t: dict.fromkeys(X.lists(t).tolist(), 1 / max(len(X.lists(t)), 10)) for t in RR_}
def ops(K):
    Q, held, big = [], [], []
    for p in range(K):
        old = {}
        for t in RR_[p::K]: cur = W0[t]; Q += [(abs(cur.get(q, 0) - old.get(q, 0)) / K, dt[t].year) for q in set(cur) | set(old) if abs(cur.get(q, 0) - old.get(q, 0)) > 1e-9]; old = cur
    for i in range(K - 1, len(RR_)): m = {}; [m.__setitem__(q, m.get(q, 0) + v / K) for k in range(K) for q, v in W0[RR_[i - k]].items()]; held.append(len(m)); big += [v * 3e6 / AM_[RR_[i], q] for q, v in m.items() if AM_[RR_[i], q] > 0]
    return np.array([q[0] for q in Q]), np.mean(held), np.percentile(big, 99)
for K in (1, 2):
    dw, h, cap = ops(K); print(f'{K} 個月：平均持有 {h:.0f} 檔、每年 {len(dw) / 20:.0f} 筆單、300 萬帳戶部位占日均成交 99 百分位 {cap:.1%}；' + '；'.join(f'{c / 1e4:.0f} 萬帳戶 中位單筆 {np.median(dw) * c:,.0f} 元、最低 20 元手續費每年多付 {np.maximum(20 - dw * c * .00085, 0).sum() / 20 / c:.2%}' for c in (3e5, 1e6)))
print('\n===== 補充二：不同起跑月、各跑 3 年（兩半從 50／50 開始、各自滾動；含第一個月只買 50%）=====')
pa, pb_ = PH[2]; ei = [e - A0 for e in EX if e - A0 >= z0]; o = []
for s_, e in enumerate(ei):
    q = e + 756
    if q > len(cal): break
    first, second = (pa, pb_) if EX.index(e + A0) % 2 == 0 else (pb_, pa); x, y = first[e:q], second[e:q].copy(); nx2 = ei[s_ + 1] - e; y[:nx2] = 0; x = x.copy(); z = r1[e:q]; na_, nb_ = np.cumprod(1 + x), np.cumprod(1 + y); n_ = (na_ + nb_) / 2; two_ = np.r_[n_[0], n_[1:] / n_[:-1]] - 1; full_ = np.ones(len(z), bool); o.append((cal[e].year, *met(z, full_), *met(two_, full_)))
R3 = pd.DataFrame(o, columns=['y', 'a1', 'd1', 'c1', 'a2', 'd2', 'c2']); k = R3.y <= 2012
for n, m in (('全部', k | ~k), ('2005～12 起跑', k), ('2013～21 起跑', ~k)): v = R3[m]; print(f'{n}（{len(v)} 個起跑月，互相重疊，約 {len(v) // 36} 段獨立）：年化中位 1個月 {v.a1.median():+.1%}、2個月 {v.a2.median():+.1%}；回撤中位 {v.d1.median():.1%}、{v.d2.median():.1%}；最深 {v.d1.min():.1%}、{v.d2.min():.1%}；Calmar 中位 {v.c1.median():.2f}、{v.c2.median():.2f}；2個月勝出比例 年化 {(v.a2 > v.a1).mean():.0%}、回撤 {(v.d2 > v.d1).mean():.0%}、Calmar {(v.c2 > v.c1).mean():.0%}')
print('兩半從 50／50 開始，3 年後第一半占比 5～95%：', end=''); q = []
for s_, e in enumerate(ei):
    if e + 756 > len(cal): break
    first, second = (pa, pb_) if EX.index(e + A0) % 2 == 0 else (pb_, pa); y = second[e:e + 756].copy(); y[:ei[s_ + 1] - e] = 0; u, v = np.prod(1 + first[e:e + 756]), np.prod(1 + y); q.append(u / (u + v))
print(f'{np.percentile(q, 5):.0%}～{np.percentile(q, 95):.0%}'); print('\n反過來：用 2 個月版自己 ≥15% 的回撤段看 1 個月版'); pk = np.maximum.accumulate(n2); dd = n2 / pk - 1; i = 0
while i < len(dd):
    if dd[i] < 0:
        j = i
        while j < len(dd) and dd[j] < 0: j += 1
        g_ = i + int(dd[i:j].argmin())
        if dd[g_] <= -.15: print(f'  {cal[i - 1].date()}～{cal[g_].date()}：2 個月 {dd[g_]:.0%}、1 個月 {n1[g_] / n1[i - 1] - 1:.0%}')
        i = j
    else: i += 1
yb = np.where(KEEP, 0, 0); t = np.arange(len(cal)); 
for lab_, per in (('每年拉回 50／50', 12), ('每半年', 6)):
    na_, nb_, out_ = .5, .5, []; cnt = 0; es = set(e - A0 for e in EX)
    for i in range(len(cal)):
        if i in es:
            cnt += 1
            if cnt % per == 0: s_ = na_ + nb_; na_ = nb_ = s_ / 2
        p0_ = na_ + nb_; na_ *= 1 + pa[i]; nb_ *= 1 + pb_[i]; out_.append((na_ + nb_) / p0_ - 1)
    out_ = np.array(out_); print(f'{lab_}：{fm(met(out_, e1))}｜{fm(met(out_, e2))}')
