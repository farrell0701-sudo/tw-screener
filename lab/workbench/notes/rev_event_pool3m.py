# 觀察 O-126（奇數）：事件型專用營收股池＝近 3 個月內曾進營收池、且（最近一段）連續在池 <3 個月；用 T1 進場結構＋T1 出場。沿用 rev_pool_events_portfolio.py。
from pathlib import Path
f_ = Path(__file__).resolve().parent / 'rev_pool_events_portfolio.py'; s9 = f_.read_text(encoding='utf-8'); exec(s9[:s9.index("print('\\n二、年化")])
run = np.zeros((n, d.N), int); lagm = np.full((n, d.N), 99)                          # run＝最近一段連續在池月數；lagm＝距最近一次在池幾個月（0＝本月）
for i in range(n):
    pr_, pl = (run[i - 1], lagm[i - 1]) if i else (np.zeros(d.N, int), np.full(d.N, 99)); on = SGo[i]; run[i] = np.where(on, np.where(pl == 0, pr_ + 1, 1), pr_); lagm[i] = np.where(on, 0, np.minimum(pl + 1, 99))
PO = {'本月池（原本）': lagm == 0, '近 3 個月曾入池': lagm <= 2, '近 3 個月・連續 <3 月（你的定義）': (lagm <= 2) & (run < 3), '近 3 個月・連續 ≥3 月': (lagm <= 2) & (run >= 3)}
EVd = {'布林突破': EV1[:T9], '整理突破': EV2[:T9], '創 20 日新高': (C_ > hh)[:T9]}; EVd['布林或整理'] = EVd['布林突破'] | EVd['整理突破']; NRd = V[:T9] & (np.nan_to_num(DH[:T9], nan=-9) >= -.05); u20, u50 = wb._fwd(20), F50
exp = lambda K: np.where((np.arange(T9) >= T0)[:, None], K[np.maximum(idx, 0)], False)
b20 = np.array([np.nanmean(u20[t, um[t]]) if t >= T0 else np.nan for t in range(T9)]); b50 = np.array([np.nanmean(u50[t, um[t]]) if t >= T0 and dates[t] <= END else np.nan for t in range(T9)])
yrd = np.asarray(dates.year); rn = lambda v: f'{v * 100:+.1f}'
def evs(M):
    t, j = np.nonzero(M); g = dates[t] <= END; t, j = t[g], j[g]; a, b_ = u20[t, j] - b20[t], u50[t, j] - b50[t]; ok2 = np.isfinite(a) & np.isfinite(b_); t, j, a, b_ = t[ok2], j[ok2], a[ok2], b_[ok2]; y = yrd[t] - 2005; f = lambda v: (np.bincount(y, v, 20), np.bincount(y, minlength=20)); s, c = f(b_); z = WT @ s / np.maximum(WT @ c, 1); s2, c2 = f(a); z2 = WT @ s2 / np.maximum(WT @ c2, 1); raw = u50[t, j] - COST
    return f'{len(t)} 筆（每年 {len(t) / 19.6:.0f}）；20 日 {rn(a.mean())} [{rn(np.percentile(z2, 2.5))}, {rn(np.percentile(z2, 97.5))}]；50 日 {rn(b_.mean())} [{rn(np.percentile(z, 2.5))}, {rn(np.percentile(z, 97.5))}]（{rn(b_[y <= 10].mean())}／{rn(b_[y > 10].mean())}）；左尾 {(raw <= -.2).mean():.1%} 右尾 {(raw >= .3).mean():.1%}'
print('一、股池大小（奇數、每日貼高檔數）與事件品質（貼高才算；同檔 20 日一次）'); MM = {}
for pn, K in PO.items():
    P_ = exp(K) & NRd; print(f'\n{pn}：池 {K[st0:last + 1].sum(1).mean():.0f} 檔、貼高 {P_[T0:].sum(1).mean():.1f} 檔')
    for en in ('布林或整理', '布林突破', '創 20 日新高'): MM[(pn, en)] = first(P_ & EVd[en]); print(f'   {en}：{evs(MM[(pn, en)])}')
print('\n二、連續在池月數／距最近入池，各自的事件品質（布林或整理・貼高）')
for nm, K in (('連續 1 月', (lagm <= 2) & (run == 1)), ('連續 2 月', (lagm <= 2) & (run == 2)), ('連續 3 月', (lagm <= 2) & (run == 3)), ('連續 4～6 月', (lagm <= 2) & (run >= 4) & (run <= 6)), ('連續 7 月以上', (lagm <= 2) & (run >= 7)), ('本月在池', lagm == 0), ('上月在池、本月不在', lagm == 1), ('兩月前在池、之後不在', lagm == 2)): print(f'   {nm}：', evs(first(exp(K) & NRd & EVd['布林或整理'])), '｜創 20 日新高：', evs(first(exp(K) & NRd & EVd['創 20 日新高'])))
def sim2(M, slots):
    s = copy.deepcopy(sp1); s['portfolio'] = {'slots': slots, 'daily_drop': .2}; s['costs'] = {'fee': .00085, 'tax': .003, 'slip': .003}; s['start'] = '2005-01-11'; q = rank.RankSim(s, B); K_ = np.full((len(dates), d.N), np.nan, np.float32); m = np.nonzero(M); K_[m] = np.random.default_rng(11).random(len(m[0])); q.RK = K_; R, e, tr = [], [], []
    for p in range(NP): o = q.path(p, end=T9); R.append(pd.Series(np.asarray(o[0]), index=o[0].index if isinstance(o[0], pd.Series) else dates[:len(o[0])]).reindex(ds).fillna(0).to_numpy()); e.append(pd.Series(np.asarray(o[2]), index=o[2].index if isinstance(o[2], pd.Series) else dates[:len(o[2])]).reindex(ds).fillna(0).to_numpy()); tr += o[1]
    return np.mean(R, 0), np.mean(e, 0), tr
print('\n三、組合：T1 出場（年化／回撤／Calmar 2005–15｜2016–24）；X1', fm(S_(rx))); rows = {}
def show(k, M, sl):
    r, e, tr = sim2(M, sl); rows[k + (sl,)] = r; print(f'{k[0]}・{k[1]}・{sl} 檔：單獨 {fm(S_(r))}；資金在場 {e[ex1].mean():.0%}／{e[~ex1].mean():.0%}、每筆 {np.mean([q[4] for q in tr]):+.1%}；與 X1 日相關 {np.corrcoef(r, rx)[0, 1]:.2f}；50／50 {fm(S_(mix(rx, r, .5)))}')
for en in ('布林或整理', '布林突破', '創 20 日新高'):
    for pn in list(PO)[:3]: show((pn, en), MM[(pn, en)], 5)
rg = np.random.default_rng(7); pn = list(PO)[2]; P_ = exp(PO[pn]) & NRd; show((pn, '對照：隨機挑貼高'), P_ & (rg.random(P_.shape) < MM[(pn, '布林或整理')].sum() / P_[T0:].sum()), 5); show((pn, '布林或整理'), MM[(pn, '布林或整理')], 10); show((list(PO)[0], '布林或整理'), MM[(list(PO)[0], '布林或整理')], 10); nv = first((el[np.maximum(idx, 0)] & ~exp(lagm <= 6)) & NRd & EVd['布林或整理']); show(('對照：近半年沒營收訊號', '布林或整理'), nv, 5)
g9 = np.random.default_rng(3); qb = np.arange(len(rx)) // 60; cal = lambda z: (lambda w: (w[-1] ** (252 / len(w)) - 1) / -min((w / np.maximum.accumulate(np.r_[1, w])[1:] - 1).min(), -1e-9))(np.cumprod(1 + z))
def pb(a, b, per_): bl = np.unique(qb[per_]); return np.mean([(lambda i: cal(a[i]) > cal(b[i]))(np.concatenate([np.nonzero(qb == k)[0] for k in g9.choice(bl, len(bl))])) for _ in range(1000)])
a, b = rows[(list(PO)[2], '布林或整理', 5)], rows[(list(PO)[0], '布林或整理', 5)]; print('你的股池 vs 原本股池（單獨）Calmar 較高機率', f'{pb(a, b, ex1):.0%}／{pb(a, b, ~ex1):.0%}', '；50／50 搭配', f'{pb(mix(rx, a, .5), mix(rx, b, .5), ex1):.0%}／{pb(mix(rx, a, .5), mix(rx, b, .5), ~ex1):.0%}', '；50／50 vs X1', f'{pb(mix(rx, a, .5), rx, ex1):.0%}／{pb(mix(rx, a, .5), rx, ~ex1):.0%}')
