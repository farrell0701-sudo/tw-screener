"""O-208 第二段：讀第一段的資料集，做分組比較、特徵 AUC、模型、型態分群、贏家後段拆解。標準見 x1_kbar_structure.py 檔頭（看結果前寫定）。"""
import pickle, warnings, numpy as np, pandas as pd; from pathlib import Path
warnings.filterwarnings('ignore'); LAB = Path(__file__).resolve().parents[2]; Q = pickle.load(open(LAB / 'cache/x1_kbar.pkl', 'rb')); X, KX, PX, VX = Q['X']; Z, KZ, PZ, VZ = Q['Z']; pd.set_option('display.width', 260); pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.max_rows', 80)
F = list(X.columns[X.columns.get_loc('60日漲幅÷ATR'):X.columns.get_loc('ATR%') + 1]); print('特徵數', len(F)); rng = np.random.default_rng(1)
def grp(v): a, b = np.quantile(v, [.25, .75]); return np.where(v >= b, 2, np.where(v <= a, 0, 1))
for D in (X, Z): D['g'] = grp(D.r); D['gy'] = D.groupby('y').x.transform(lambda s: grp(s) if len(s) >= 8 else 1)
def auc(a, b): r = pd.Series(np.r_[a, b]).rank().to_numpy(); return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
if __name__ == '__main__':
    print('\n一、三組基本數字'); 
    for nm, D in (('X1', X), ('對照（貼高、波動相近、營收沒創高）', Z)):
        print(nm, len(D), '筆｜門檻 前25% ≥', f'{D.r.quantile(.75):.1%}', '後25% ≤', f'{D.r.quantile(.25):.1%}'); print((D.groupby('g').agg(筆=('r', 'size'), 平均60日=('r', 'mean'), 中位=('r', 'median'), 大盤=('大盤', 'mean'), 股池=('股池', 'mean'), 營收池=('營收池', 'mean'), ATR中位=('atr', 'median'))).round(3).to_string())
    top = X[X.g == 2]; print('前25% 占全部正報酬合計', f'{top.r.sum() / X.r[X.r > 0].sum():.0%}', '｜占全部淨合計', f'{top.r.sum() / X.r.sum():.0%}'); yy = X.groupby('y').g.agg([('前25%占比', lambda s: (s == 2).mean()), ('後25%占比', lambda s: (s == 0).mean()), ('筆', 'size')]).round(2); print(yy.T.to_string())
    for a, b, c in (('大盤60日漲>5%', X.大盤 > .05, 0), ('大盤−5～5%', X.大盤.abs() <= .05, 0), ('大盤跌>5%', X.大盤 < -.05, 0)): print(f'  {a}：{b.sum()} 筆、前25% {(X.g[b] == 2).mean():.0%}、後25% {(X.g[b] == 0).mean():.0%}')
    print('  歸因（前25% 平均）：大盤', f'{top.大盤.mean():.1%}', '＋股池比大盤多', f'{(top.股池 - top.大盤).mean():+.1%}', '＋營收池比股池多', f'{(top.營收池 - top.股池).mean():+.1%}', '＋個股自己', f'{(top.r - top.營收池).mean():+.1%}', '＝', f'{top.r.mean():.1%}')
    bt = X[X.g == 0]; print('  後25% 平均：大盤', f'{bt.大盤.mean():.1%}', '股池−大盤', f'{(bt.股池 - bt.大盤).mean():+.1%}', '營收池−股池', f'{(bt.營收池 - bt.股池).mean():+.1%}', '個股', f'{(bt.r - bt.營收池).mean():+.1%}'); lr = np.log1p(X.r); print('  60日報酬的變異：同一訊號日共同部分（扣自由度）', f'{1 - ((lr - lr.groupby(X.t).transform("mean")) ** 2).sum() / (len(X) - X.t.nunique()) / lr.var():.0%}'); print('  和「實際持有一期」的前25% 重疊', f'{(X.持有一期[X.g == 2] >= X.持有一期.quantile(.75)).mean():.0%}')
    ys = np.arange(2005, 2025); W = np.array([np.bincount(rng.integers(0, 20, 20), minlength=20) for _ in range(1000)])
    def ci(col, a, b):                                                # 年區塊：以加權 AUC 近似＝每年對抽樣
        v = X[col].to_numpy(float); yi = X.y.to_numpy() - 2005; ia, ib = np.nonzero(a)[0], np.nonzero(b)[0]; M = np.zeros((20, 20)); 
        S = (v[ia][:, None] > v[ib][None]) + .5 * (v[ia][:, None] == v[ib][None]); Ya, Yb = np.eye(20)[yi[ia]], np.eye(20)[yi[ib]]; M = Ya.T @ S @ Yb; na, nb = Ya.sum(0), Yb.sum(0); num = np.einsum('ki,ij,kj->k', W, M, W); den = (W @ na) * (W @ nb); z = num / den; return M.sum() / (na.sum() * nb.sum()), *np.quantile(z, [.025, .975])
    vt = np.ceil(X['ATR%'].rank(pct=True) * 3).to_numpy(); e = (X.y <= 2015).to_numpy(); g, gy = X.g.to_numpy(), X.gy.to_numpy(); rows = []; pc = X.groupby('y')[F].rank(pct=True)
    for f in F:
        v = X[f].to_numpy(float); A, lo, hi = ci(f, g == 2, g == 0); s = lambda m, h=v, gg=g: auc(h[m & (gg == 2)], h[m & (gg == 0)]); al = np.ones(len(X), bool); A2 = s(al, pc[f].to_numpy(), gy); V = [s(vt == k) for k in (1, 2, 3)]; p1, p2 = s(e), s(~e); B_ = auc(v[g != 1], v[g == 1]); zz = auc(Z[f][Z.g == 2].to_numpy(), Z[f][Z.g == 0].to_numpy()); sg = np.sign(A - .5)
        rows.append({'特徵': f, '後25%中位': np.median(v[g == 0]), '中間中位': np.median(v[g == 1]), '前25%中位': np.median(v[g == 2]), '方向AUC': A, '下': lo, '上': hi, '05–15': p1, '16–24': p2, '同年超額': A2, '低波': V[0], '中波': V[1], '高波': V[2], '幅度AUC': B_, '對照方向': zz, '過': '✓' if abs(A - .5) >= .05 and (lo - .5) * (hi - .5) > 0 and (p1 - .5) * (p2 - .5) > 0 and (A2 - .5) * sg >= .03 and all((k - .5) * sg > 0 for k in V) else ''})
    T = pd.DataFrame(rows).sort_values('方向AUC', key=lambda s: -(s - .5).abs()); print('\n二、訊號前 60 日的結構特徵（AUC：0.5＝分不出）'); print(T.round(3).to_string(index=False)); print('過標準', (T.過 == '✓').sum(), '｜95% 不含 0.5', (((T.下 - .5) * (T.上 - .5)) > 0).sum(), '｜幅度 AUC 偏離 ≥0.05', ((T.幅度AUC - .5).abs() >= .05).sum()); T.to_pickle(LAB / 'cache/x1_kbar_auc.pkl')
    from sklearn.linear_model import LogisticRegression; from sklearn.ensemble import HistGradientBoostingClassifier; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
    xx = np.clip(np.nan_to_num(X[F].to_numpy(float)), *np.nanquantile(X[F].to_numpy(float), [.01, .99], axis=0)); mk = {'邏輯迴歸': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.05, max_iter=2000)), '梯度提升樹': lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=.05, max_iter=120, min_samples_leaf=30)}; print('\n三、32 個特徵一起用，一次留一年當考題')
    for nm, mf in mk.items():
        for lab_, m, yv in (('前25% vs 後25%', g != 1, g == 2), ('前25% vs 其餘', np.ones(len(X), bool), g == 2), ('兩端 vs 中間', np.ones(len(X), bool), g != 1)):
            pr = np.full(len(X), np.nan)
            for y in ys: te = (X.y == y).to_numpy(); tr = ~te & m; pr[te] = mf().fit(xx[tr], yv[tr]).predict_proba(xx[te])[:, 1]
            pr_ = pd.Series(pr).groupby(X.y.to_numpy()).rank(pct=True).to_numpy(); print(f'  {nm}｜{lab_}：跨年 AUC {auc(pr[m & yv], pr[m & ~yv]):.3f}（年內排名 {auc(pr_[m & yv], pr_[m & ~yv]):.3f}）', end=''); q = pr_ > .75; print(f'｜預測最高 1/4 的實際 60 日 {X.r[q].mean():+.1%}、前25% 占 {(g[q] == 2).mean():.0%}、後25% 占 {(g[q] == 0).mean():.0%}（全部平均 {X.r.mean():+.1%}）')
    # 四、分群
    pts = np.arange(5, 60, 5); a_ = lambda P, D: np.clip(P[:, pts] / D.atr.to_numpy()[:, None], -30, 30); A1, A0 = a_(PX, X), a_(PZ, Z)
    def km(A, K):
        best = None; r = np.random.default_rng(0)
        for _ in range(20):
            c = A[r.choice(len(A), K, replace=False)]
            for _ in range(100):
                l = ((A[:, None] - c[None]) ** 2).sum(2).argmin(1); n = np.array([A[l == k].mean(0) if (l == k).any() else c[k] for k in range(K)])
                if np.allclose(n, c): break
                c = n
            s = ((A - c[l]) ** 2).sum()
            if best is None or s < best[0]: best = (s, c)
        return best[1]
    c = km(A1[e], 5); c = c[np.argsort(c[:, 0])]; l1, l0 = (((A[:, None] - c[None]) ** 2).sum(2).argmin(1) for A in (A1, A0)); print('\n四、訊號前 60 日走勢分 5 型（÷ATR；數字＝訊號前 55／40／20／10 日相對訊號日）'); perm = np.array([[np.mean(rng.permutation(g)[:(l1 == k).sum()] == 2) for k in range(5)] for _ in range(2000)])
    for k in range(5):
        m = l1 == k; r_ = X.x[m]; yb = lambda q: f'{q.mean():+.1%}'; w_ = (W @ np.bincount(X.y[m] - 2005, r_, 20)) / np.maximum(W @ np.bincount(X.y[m] - 2005, minlength=20), 1); print(f'  型{k + 1}（{"／".join(f"{c[k][i]:+.1f}" for i in (0, 3, 7, 9))}）占 {m.mean():.0%}｜前25% {(g[m] == 2).mean():.0%}（運氣 {np.quantile(perm[:, k], .025):.0%}～{np.quantile(perm[:, k], .975):.0%}）後25% {(g[m] == 0).mean():.0%}｜60日 {X.r[m].mean():+.1%} 超額 {yb(r_)}（{np.quantile(w_, .025):+.1%}～{np.quantile(w_, .975):+.1%}；{yb(r_[e[m]])}／{yb(r_[~e[m]])}）ATR {X.atr[m].median():.1%}｜對照同型 超額 {yb(Z.x[l0 == k])}')
    pickle.dump(dict(l=l1, c=c), open(LAB / 'cache/x1_kbar_types.pkl', 'wb'))
    # 五、贏家後段
    print('\n五、訊號後 60 日怎麼漲（前25%）'); B = {'X1 前25%': top, '對照 前25%': Z[Z.g == 2], 'X1 全部': X, 'X1 後25%': bt}; o = {}
    def typ(D): m = D.maec <= -.08; h = ~m & (D.dd >= .15) & (D.pkr >= 1.5 * D.r.clip(lower=0)); s = ~m & ~h & (D.r20 >= D.r / 3); return np.select([m, h, s], ['先跌再漲', '衝高回落', '直接上漲'], '先盤後漲')
    for n, D in B.items(): t_ = pd.Series(typ(D)).value_counts(normalize=True); o[n] = {'筆': len(D), '60日平均%': D.r.mean() * 100, '最高收盤平均%': D.pkr.mean() * 100, '最高點在第幾日（中位）': D.pk.median(), '買後盤中最低 中位%': D.mae.median() * 100, '曾跌≥5%占比': (D.mae <= -.05).mean() * 100, '曾跌≥10%占比': (D.mae <= -.1).mean() * 100, '途中最大回檔 中位%': D.dd.median() * 100, '第5日漲幅平均%': D.r5.mean() * 100, '第20日漲幅平均%': D.r20.mean() * 100, '第5日還在賠占比': (D.r5 < 0).mean() * 100, '第20日還在賠占比': (D.r20 < 0).mean() * 100, '最好3天合計÷總漲幅（中位）%': (D.top3 / D.lr).median() * 100 if n != 'X1 後25%' else np.nan, '有漲停占比': (D.lu > 0).mean() * 100, '漲停次數平均': D.lu.mean(), '隔夜占漲幅%': D.on.sum() / D.lr.sum() * 100, '月初1～11日占漲幅%': D.月初報酬.sum() / D.lr.sum() * 100, '月初天數占比%': D.月初天數.mean() * 100, '第1／2／3個20日占漲幅%': '／'.join(f'{v:.0f}' for v in np.array([np.log1p(D.r20).sum(), (np.log1p(D.r40) - np.log1p(D.r20)).sum(), (D.lr - np.log1p(D.r40)).sum()]) / D.lr.sum() * 100), '下次仍在名單%': D.續1.mean() * 100 if '續1' in D else np.nan, **{k: t_.get(k, 0) * 100 for k in ('直接上漲', '先盤後漲', '先跌再漲', '衝高回落')}}
    print(pd.DataFrame(o).map(lambda v: round(v, 1) if isinstance(v, (float, int, np.floating)) else v).to_string())
    print('\n六、早期表現 → 最後落在前25%／後25% 的機率，以及「之後」還剩多少')
    for k in (5, 20):
        s = X[f'r{k}']; rest = (1 + X.r) / (1 + s) - 1; zr = Z[f'r{k}']; restz = (1 + Z.r) / (1 + zr) - 1
        for a, b, n in ((-9, -.05, '跌>5%'), (-.05, 0, '跌0～5%'), (0, .1, '漲0～10%'), (.1, 9, '漲>10%')): m = (s > a) & (s <= b); mz = (zr > a) & (zr <= b); print(f'  第{k}日 {n}：{m.sum()} 筆、前25% {(X.g[m] == 2).mean():.0%}、後25% {(X.g[m] == 0).mean():.0%}｜之後到第60日 平均 {rest[m].mean():+.1%} 中位 {rest[m].median():+.1%}（對照 {restz[mz].mean():+.1%}）')
