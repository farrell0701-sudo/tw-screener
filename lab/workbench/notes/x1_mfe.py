# 觀察 O-087（奇數）：X1 主候選持倉的最高點與回吐；理想化出場曲線（移動停損寬度 × 波動）；「哪些該抱、哪些該賣」
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
sys.path.insert(0, str(LAB / 'workbench'))
import numpy as np, pandas as pd
from data import Base
import engine, full, wb
from M469 import adj_ohlc
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
dd = wb._d(); B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N; assert list(B.keys) == list(dd.keys)
odd = dd.parity == 1; END = pd.Timestamp('2024-08-31'); CAP = int(np.searchsorted(d, pd.Timestamp('2024-11-24'), 'right')) - 1
OA, HA, LA, CC, _a, _b, _c = adj_ohlc(B)
OAf = pd.DataFrame(OA).ffill().to_numpy(); Cf = pd.DataFrame(CC).ffill().to_numpy()
U = np.asarray(B.get('U'), bool) & np.asarray(B.F['VALID'], bool)
xs = full.FullSim(engine.load_spec('x_dh5'), B); rd = [t for t in xs.rd if d[t] <= END]
AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
C = dd.C; e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan)
tx = pd.Series(dd.taiex_tr, index=d); bull = (tx > tx.rolling(200).mean()).shift(1).to_numpy()
# 股池等權開盤指數（對照）
ro = OAf[1:] / OAf[:-1] - 1; ro = np.where(U[:-1] & np.isfinite(ro), ro, np.nan)
bi = np.r_[1.0, np.cumprod(1 + np.nan_to_num(np.nanmean(ro, 1)))]
COST = 0.0077; MAXH = 250
L_ = [set(xs.lists(t)) for t in rd]
# 持倉段：連續在名單上的月份＝一段；進場＝首個換股日隔日開盤；出場＝第一個不在名單的換股日隔日開盤
eps = []
for a, t in enumerate(rd):
    for j in L_[a]:
        if not odd[j] or (a and j in L_[a - 1]): continue
        b = a
        while b + 1 < len(rd) and j in L_[b + 1]: b += 1
        if b + 1 >= len(rd): continue
        eps.append((j, t + 1, rd[b + 1] + 1, b - a + 1))
print('持倉段', len(eps))
KS = [1.5, 2, 3, 4, 5, 6]
def trail(j, e, k, a_, start_free):
    """從 e 進場，收盤 < 最高收盤×(1−k×ATR%) → 隔日開盤出場；start_free 之前不檢查（仍在名單）"""
    end = min(e + MAXH, CAP); c = Cf[e:end + 1, j]; m = np.maximum.accumulate(c)
    hit = np.nonzero((c < m * (1 - k * a_ / 100)) & (np.arange(e, end + 1) >= start_free))[0]
    x = e + hit[0] + 1 if len(hit) else end
    return min(x, CAP)
rows = []
for j, e, x, nm in eps:
    a_ = AP[e - 1, j]
    if not np.isfinite(a_) or not np.isfinite(OAf[e, j]): continue
    p0 = OAf[e, j]
    def stat(xx, tag):
        xx = min(xx, CAP); c = Cf[e:xx, j]
        mfe = np.nanmax(c) / p0 - 1 if len(c) else 0.0
        r = OAf[xx, j] / p0 - 1; bm = bi[xx] / bi[e] - 1
        return {f'{tag}_r': r - COST, f'{tag}_x': r - bm, f'{tag}_mfe': mfe, f'{tag}_h': xx - e,
                f'{tag}_pk': int(np.nanargmax(c)) if len(c) else 0}
    R = dict(j=j, e=e, t=d[e], nm=nm, atr=a_, sp=SP[e - 1, j], bull=bool(bull[e - 1]))
    R.update(stat(x, 'M'))
    # 出場後：之後 60 日最高、之後 50 日報酬
    x2 = min(x + 60, CAP); R['post_mfe'] = np.nanmax(Cf[x:x2 + 1, j]) / OAf[x, j] - 1 if x < CAP else np.nan
    R['post50'] = OAf[min(x + 50, CAP), j] / OAf[x, j] - 1 - (bi[min(x + 50, CAP)] / bi[x] - 1) if x < CAP else np.nan
    R['M_ret_at_exit_from_pk'] = Cf[x - 1, j] / (np.nanmax(Cf[e:x, j])) - 1
    for h in (50, 120): R.update(stat(e + h, f'H{h}'))
    for k in KS:
        R.update(stat(trail(j, e, k, a_, e), f'S{k}'))       # 純移動停損（不看名單）
        R.update(stat(trail(j, e, k, a_, x - 1), f'Y{k}'))   # 混合：在名單上照抱；掉出名單後改用移動停損
    rows.append(R)
D = pd.DataFrame(rows); D.to_pickle(LAB / 'cache/x1_mfe.pkl')
D['aq'] = pd.qcut(D.atr.rank(method='first'), 5, labels=['V1低', 'Q2', 'Q3', 'Q4', 'V5高'])
D['per'] = np.where(D.t.dt.year <= 2015, '2005–15', '2016–24')
out = [f'# O-087 X1 主候選持倉的最高點與回吐（奇數、進場 2005-01～2024-08、路徑截至 2024-11-24；{len(D):,} 段持倉；收盤最高點；淨＝扣來回 0.77%；超額＝減同期股池等權開盤指數）\n']
# 1 基本
m = D
out.append('## 1. 現行（每月換股）持倉段')
b = pd.Series({'持倉段': len(m), '平均持有月數': m.nm.mean(), '平均持有日': m.M_h.mean(), '最高點 平均': m.M_mfe.mean(), '最高點 中位': m.M_mfe.median(),
               '最高點 ≤ +5% 比例': (m.M_mfe <= .05).mean(), '最高點出現在第幾日（中位）': m.M_pk.median(), '實際淨 平均': m.M_r.mean(), '實際淨 中位': m.M_r.median(),
               '攫取率（平均實際毛÷平均最高點）': (m.M_r + COST).mean() / m.M_mfe.mean(), '出場時距最高點回吐（中位）': m.M_ret_at_exit_from_pk.median(),
               '出場後 60 日內再創進場以來高 比例': np.nan, '出場後 60 日最高（中位）': m.post_mfe.median(), '出場後 50 日超額 平均': m.post50.mean()})
out.append(b.to_frame('值').to_markdown(floatfmt='.3f'))
# 最高點分布
q = m.M_mfe.quantile([.1, .25, .5, .75, .9, .95, .99])
out.append('\n最高點分位數：' + '、'.join(f'{int(i * 100)}% {v:+.1%}' for i, v in q.items()))
out.append(f'\n最高點的集中度：前 10% 持倉段占全部「最高點總和」的 {m.M_mfe.nlargest(len(m) // 10).sum() / m.M_mfe.clip(lower=0).sum():.0%}；占實際淨報酬總和 {m.M_r.nlargest(len(m) // 10).sum() / m.M_r.sum():.0%}')
# 2 出場曲線
def summ(X, tags):
    rs = []
    for tg, nm in tags:
        rs.append(dict(規則=nm, 平均淨=X[f'{tg}_r'].mean(), 中位淨=X[f'{tg}_r'].median(), 平均超額=X[f'{tg}_x'].mean(), 平均持有日=X[f'{tg}_h'].mean(),
                       每日淨_bp=X[f'{tg}_r'].sum() / X[f'{tg}_h'].sum() * 1e4, 自身最高點=X[f'{tg}_mfe'].mean(),
                       攫取率=(X[f'{tg}_r'] + COST).mean() / X[f'{tg}_mfe'].mean(), 左尾_le_m20=(X[f'{tg}_r'] <= -.2).mean(), 右尾_ge_50=(X[f'{tg}_r'] >= .5).mean()))
    return pd.DataFrame(rs).set_index('規則')
tags = [('M', '現行 每月換股'), ('H50', '固定抱 50 日'), ('H120', '固定抱 120 日')] + [(f'S{k}', f'純移動停損 {k}×ATR') for k in KS] + [(f'Y{k}', f'混合 名單內抱＋掉出後 {k}×ATR') for k in KS]
out.append('\n## 2. 同一批進場，不同出場（單筆，未考慮名額與現金）\n' + summ(D, tags).to_markdown(floatfmt='.3f'))
# 同時持倉數（奇數，乘 2 約略全市場）
def conc(tg):
    z = np.zeros(T)
    for e, h in zip(D.e, D[f'{tg}_h']): z[e:e + h] += 1
    s = pd.Series(z, index=d)[(d >= '2005-03') & (d <= END)]
    return s
cc = {nm: conc(tg) for tg, nm in tags if tg in ('M', 'H50', 'H120', 'S3', 'S4', 'Y3', 'Y4')}
bear = pd.Series(~bull.astype(bool), index=d).reindex(cc['現行 每月換股'].index)
out.append('\n## 3. 同時持有檔數（奇數×2 約略；名額 10 檔）\n' + pd.DataFrame({k: {'平均': v.mean() * 2, '90 分位': v.quantile(.9) * 2, '大盤 200 日線下 平均': v[bear.to_numpy()].mean() * 2,
                                                                     '2008 平均': v['2008'].mean() * 2, '2022 平均': v['2022'].mean() * 2} for k, v in cc.items()}).T.to_markdown(floatfmt='.1f'))
# 4 依波動
for tg_set, ttl in (([('M', '現行'), ('S2', '純 2×'), ('S4', '純 4×'), ('S6', '純 6×'), ('Y2', '混合 2×'), ('Y4', '混合 4×'), ('Y6', '混合 6×'), ('H120', '抱 120 日')], '依進場 ATR% 五分位'),):
    rs = []
    for g, X in D.groupby('aq', observed=True):
        s = summ(X, tg_set); s['波動'] = g; s['ATR中位'] = X.atr.median(); rs.append(s.reset_index())
    tb = pd.concat(rs)
    out.append(f'\n## 4. {ttl}：平均淨（每格）\n' + tb.pivot(index='規則', columns='波動', values='平均淨').reindex([n for _, n in tg_set]).to_markdown(floatfmt='+.3f'))
    out.append(f'\n### 每日淨 bp\n' + tb.pivot(index='規則', columns='波動', values='每日淨_bp').reindex([n for _, n in tg_set]).to_markdown(floatfmt='.1f'))
    out.append(f'\n### 攫取率\n' + tb.pivot(index='規則', columns='波動', values='攫取率').reindex([n for _, n in tg_set]).to_markdown(floatfmt='.2f'))
    out.append(f'\n### 左尾（淨 ≤ −20%）\n' + tb.pivot(index='規則', columns='波動', values='左尾_le_m20').reindex([n for _, n in tg_set]).to_markdown(floatfmt='.3f'))
    out.append('\nATR% 中位：' + '、'.join(f'{g} {X.atr.median():.2f}' for g, X in D.groupby('aq', observed=True)))
# 5 兩期、多空
for col, ttl in (('per', '兩期'), ('bull', '進場時大盤在 200 日線上')):
    rs = []
    for g, X in D.groupby(col):
        s = summ(X, [('M', '現行'), ('S3', '純 3×'), ('S4', '純 4×'), ('Y3', '混合 3×'), ('Y4', '混合 4×'), ('H120', '抱 120 日')]); s[ttl] = g; rs.append(s.reset_index())
    tb = pd.concat(rs)
    out.append(f'\n## 5. {ttl}\n' + tb.pivot(index='規則', columns=ttl, values='平均淨').to_markdown(floatfmt='+.3f') + '\n\n每日淨 bp\n' + tb.pivot(index='規則', columns=ttl, values='每日淨_bp').to_markdown(floatfmt='.1f'))
# 6 掉出名單時：混合規則「延長的那段」本身的報酬，依剔除時特徵
D['ext_r'] = (1 + D.Y4_r + COST) / (1 + D.M_r + COST) - 1; D['ext_h'] = D.Y4_h - D.M_h
out.append('\n## 6. 混合 4×：掉出名單後多抱的那一段（毛，相對現行出場價）\n' + D.groupby('aq', observed=True).agg(筆數=('ext_r', 'size'), 多抱日數=('ext_h', 'mean'), 多抱段報酬=('ext_r', 'mean'),
                                                                                         多抱段中位=('ext_r', 'median'), 多抱段左尾=('ext_r', lambda s: (s <= -.15).mean()), 出場後50日超額_現行=('post50', 'mean')).to_markdown(floatfmt='.3f'))
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_X1最高點.md', 'w').write(txt)
