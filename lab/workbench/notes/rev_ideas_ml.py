# O-150（④機器學習）；奇數、每月換股日、可交易池；逐年前進：用 (y−1) 年 9 月以前的訊號訓練（留 3 個月隔離，50 日結果不重疊），預測 y 年，2010～2024
# 事前寫定（不調參，各模型只跑一組常用設定）：
#   特徵（同日百分位；沒有任何未來資訊）：驚喜 4 個月、連續月數、加速、年增、R4、公布期漲幅、公布前 20/60 日、20/60/120/250 日報酬、離高、W%R、波動、成交額、T_ld、同族驚喜與漲幅
#   目標＝50 日超額的同日百分位；模型：線性（ridge）、小樹（深度 3）、GBM（深度 3、300 棵、學習率 0.05、葉 ≥300）、GBM 大（深度 6、葉 ≥100）
#   ①非線性有沒有用：GBM 月 IC − 線性 ≥ +0.01、95% 不含 0、兩期（2010–16／2017–24）同號
#   ②能不能勝過 X1：每月取分數最高 10 檔（與 X1 奇數名單檔數相近），到換股超額 − X1 ≥ +0.3 點、95% 不含 0、兩期同號
#   ③疊加：X1 名單內用 GBM 分數分兩半，上半 − 下半到換股 ≥ +1.0 點、95% 不含 0、兩期同號
from pathlib import Path
import warnings; warnings.filterwarnings('ignore')
exec((Path(__file__).resolve().parent / 'rev_ideas_panel.py').read_text(encoding='utf-8').split("if __name__ ==")[0])
from sklearn.ensemble import HistGradientBoostingRegressor as H; from sklearn.linear_model import Ridge; from sklearn.tree import DecisionTreeRegressor as DT
A['stk'] = (A.p0 >= .8).astype(int); A.loc[(A.p0 >= .8) & (A.p1 >= .8), 'stk'] = 2; A.loc[(A.p0 >= .8) & (A.p1 >= .8) & (A.p2 >= .8), 'stk'] = 3; A['acc'] = A.y1 - A.y1a; A['acc3'] = A.y3 - A.y3a
FT = ['p0', 'p1', 'p2', 'p3', 'stk', 'acc', 'acc3', 'y1', 'y3', 'r4', 'ann', 'pre20', 'pre60', 'ret20', 'ret60', 'ret120', 'ret250', 'dh', 'wr', 'atr', 'amt', 'tld', 'ps_s', 'pa_s', 'pm_s']; Z = A.groupby('t')[FT].rank(pct=True).fillna(.5).to_numpy(np.float32); yv = A.groupby('t').r50.rank(pct=True).to_numpy(); yr = A.y.to_numpy(); mo = np.asarray(dt[A.t].month)
MD = {'線性': lambda: Ridge(alpha=50), '小樹': lambda: DT(max_depth=3, min_samples_leaf=500, random_state=0), 'GBM': lambda: H(max_depth=3, max_iter=300, learning_rate=.05, min_samples_leaf=300, l2_regularization=1., random_state=0), 'GBM大': lambda: H(max_depth=6, max_iter=300, learning_rate=.05, min_samples_leaf=100, random_state=0)}
PR = {k: np.full(len(A), np.nan) for k in MD}; INS = {k: [] for k in MD}
for y in range(2010, 2025):
    tr, te = (yr < y - 1) | ((yr == y - 1) & (mo <= 9)), yr == y
    if not te.any(): continue
    for k, f in MD.items(): m = f().fit(Z[tr], yv[tr]); PR[k][te] = m.predict(Z[te]); INS[k].append(np.corrcoef(m.predict(Z[tr]), yv[tr])[0, 1])
T = A.y >= 2010; Wm = np.array([np.bincount(rng.integers(0, 15, 15), minlength=15) for _ in range(3000)])
def b2(v):
    v = v.dropna(); y = np.asarray(dt[v.index].year) - 2010; x = v.to_numpy(); s, n = np.bincount(y, x, 15), np.bincount(y, minlength=15); z = Wm @ s / np.maximum(Wm @ n, 1); return x.mean(), *np.percentile(z, [2.5, 97.5]), x[y <= 6].mean(), x[y > 6].mean()
for k in MD: A[k] = PR[k]
A['X1規則分'] = (A.x1).astype(float); IC = {}
print('樣本外 2010～2024-09；訓練列數（最後一年）', int(tr.sum())); print('\n一、月 IC（分數與 50 日報酬的排名相關）與樣本內對照')
for k in MD: IC[k] = A[T].groupby('t').apply(lambda v: v[k].corr(v.r50, method='spearman')); print(f'{k}：{fm(b2(IC[k]), 1, 3)}；樣本內相關平均 {np.mean(INS[k]):.3f}')
IC['驚喜單因子'] = A[T].groupby('t').apply(lambda v: v.p0.corr(v.r50, method='spearman')); IC['離高單因子'] = A[T].groupby('t').apply(lambda v: v.dh.corr(v.r50, method='spearman')); [print(f'{k}：{fm(b2(IC[k]), 1, 3)}') for k in ('驚喜單因子', '離高單因子')]; print('GBM − 線性', fm(b2(IC['GBM'] - IC['線性']), 1, 3), '；GBM大 − 線性', fm(b2(IC['GBM大'] - IC['線性']), 1, 3))
print('\n二、每月分數最高 10 檔 vs X1（奇數）'); sel = {k: T & (A[T].groupby('t')[k].rank(ascending=False, method='first') <= 10).reindex(A.index, fill_value=False) for k in MD}; sel['X1'] = T & A.x1; sel['營收池∩GBM前10'] = T & (A[T & A.pool].groupby('t')['GBM'].rank(ascending=False, method='first') <= 10).reindex(A.index, fill_value=False); xm = gm(sel['X1'], 'e_m'); xr = gm(sel['X1'], 'e_r50')
def port(k, MN=5, cst=.00535):
    ts = sorted(A.t[T].unique()); w0 = {}; r = []
    for t in ts:
        v = A[(A.t == t) & sel[k]]; n = len(v); w = dict.fromkeys(v.j, 1 / max(n, MN)); ch = sum(abs(w.get(i, 0) - w0.get(i, 0)) for i in w.keys() | w0.keys()); g = sum(w[i] * m for i, m in zip(v.j, v.m)); r.append(g - ch * cst); w0 = {i: w[i] * (1 + m) / (1 + g) for i, m in zip(v.j, v.m)}
    return pd.Series(r, ts)
def pm(r): c = (1 + r).cumprod(); a = c.iloc[-1] ** (12 / len(r)) - 1; dd = (c / np.maximum.accumulate(np.r_[1, c])[1:] - 1).min(); return f'{a:+.0%}／{dd:.0%}／{a / -dd:.2f}'
for k in list(sel): 
    s = sel[k]; e = b2(gm(s, 'e_m')); r = port(k); h = np.asarray(dt[r.index].year) <= 2016; print(f'{k}：到換股超額 {fm(e)}｜50 日 {fm(b2(gm(s, "e_r50")))}｜左尾 {(A.r50[s] <= -.2).mean():.0%} 右尾 {(A.r50[s] >= .3).mean():.0%}｜與 X1 重疊 {(s & A.x1).sum() / max(s.sum(), 1):.0%}｜ATR {A.atr[s].median():.1%}、成交額中位 {A.amt[s].median() / 1e8:.1f} 億｜月頻組合扣成本（年化／回撤／Calmar）2010–16 {pm(r[h])}、2017–24 {pm(r[~h])}' + ('' if k == 'X1' else f'｜− X1 到換股 {fm(b2((gm(s, "e_m") - xm)))}'))
print('\n三、X1 名單內用分數分兩半（上半 − 下半）')
for k in ('線性', 'GBM'): q = A[T & A.x1].groupby('t')[k].rank(pct=True).reindex(A.index); a, b = q > .5, q <= .5; print(f'{k}：到換股 {fm(b2((gm(a, "e_m") - gm(b, "e_m"))))}；50 日 {fm(b2((gm(a, "e_r50") - gm(b, "e_r50"))))}；左尾 {(A.r50[a] <= -.2).mean():.0%} vs {(A.r50[b] <= -.2).mean():.0%}')
print('\n四、模型在看什麼（最後一年 GBM，打亂一個特徵後 IC 掉多少，2020～2024 樣本外粗估）'); te = yr >= 2020; m = MD['GBM']().fit(Z[(yr < 2019) | ((yr == 2019) & (mo <= 9))], yv[(yr < 2019) | ((yr == 2019) & (mo <= 9))]); ic = lambda p: pd.DataFrame(dict(t=A.t[te], p=p, r=A.r50[te])).groupby('t').apply(lambda v: v.p.corr(v.r, method='spearman')).mean(); b0 = ic(m.predict(Z[te])); imp = {}
for i, c in enumerate(FT): z = Z[te].copy(); z[:, i] = rng.permutation(z[:, i]); imp[c] = b0 - ic(m.predict(z))
print('基準 IC', round(b0, 3), '；', '、'.join(f'{c} {v:.3f}' for c, v in sorted(imp.items(), key=lambda x: -x[1])[:9])); lin = Ridge(alpha=50).fit(Z[yr < 2024], yv[yr < 2024]); print('線性係數前幾名：', '、'.join(f'{c} {v:+.3f}' for v, c in sorted(zip(lin.coef_, FT), key=lambda x: -abs(x[0]))[:9]))

print('\n五、補充（看過結果後加，只此一種）：目標改成「實際超額報酬」（截在 −50%～+100%），看是不是目標選錯')
ye = A.e_r50.clip(-.5, 1.).to_numpy(); P2 = {k: np.full(len(A), np.nan) for k in ('線性・報酬', 'GBM・報酬')}
for y in range(2010, 2025):
    tr, te = (yr < y - 1) | ((yr == y - 1) & (mo <= 9)), yr == y
    for k, fn in (('線性・報酬', MD['線性']), ('GBM・報酬', MD['GBM'])): P2[k][te] = fn().fit(Z[tr], ye[tr]).predict(Z[te])
for k in P2:
    A[k] = P2[k]; liq = A.amt >= 3e7; ic_ = A[T].groupby('t').apply(lambda v: v[k].corr(v.r50, method='spearman'))
    for nm, base in (('', T), ('（只選日成交 ≥3,000 萬）', T & liq)):
        s_ = T & (A[base].groupby('t')[k].rank(ascending=False, method='first') <= 10).reindex(A.index, fill_value=False); sel[k + nm] = s_; r = port(k + nm); h = np.asarray(dt[r.index].year) <= 2016
        print(f'{k}{nm}：月 IC {ic_.mean():.3f}｜到換股超額 {fm(b2(gm(s_, "e_m")))}｜50 日 {fm(b2(gm(s_, "e_r50")))}｜左尾 {(A.r50[s_] <= -.2).mean():.0%} 右尾 {(A.r50[s_] >= .3).mean():.0%}｜與 X1 重疊 {(s_ & A.x1).sum() / s_.sum():.0%}｜ATR {A.atr[s_].median():.1%}、成交額中位 {A.amt[s_].median() / 1e8:.1f} 億｜組合 2010–16 {pm(r[h])}、2017–24 {pm(r[~h])}｜− X1 到換股 {fm(b2((gm(s_, "e_m") - xm)))}')
for k in P2: q = A[T & A.x1].groupby('t')[k].rank(pct=True).reindex(A.index); a, b = q > .5, q <= .5; print(f'X1 名單內 {k} 上半 − 下半：到換股 {fm(b2((gm(a, "e_m") - gm(b, "e_m"))))}；50 日 {fm(b2((gm(a, "e_r50") - gm(b, "e_r50"))))}；左尾 {(A.r50[a] <= -.2).mean():.0%} vs {(A.r50[b] <= -.2).mean():.0%}')
c1 = port('GBM・報酬'); c2 = port('X1'); print('GBM・報酬 與 X1 月報酬相關', round(c1.corr(c2), 2), '；各半月頻組合', *(pm(((c1 + c2) / 2)[z_]) for z_ in (np.asarray(dt[c1.index].year) <= 2016, np.asarray(dt[c1.index].year) > 2016)))
