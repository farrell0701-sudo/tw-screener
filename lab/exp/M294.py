# M-294：主候選（x_dh5）完整回測報告 2005-01～2026-11-13。描述性，不做判定、不計 DSR。
# 輸出：lab/results/M294/summary.md（入庫，只有策略數字與指數的彙總數字）；
#       lab/cache/M294/report.json（含指數日序列，供報告頁與盲分析使用；不入庫）。
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E

START, END = '2005-01-01', '2026-11-13'
SEEDS = (1000, 2000, 3000); NP = 100
SEGS = {'全期 2005–2026.11': (START, END), '2005–15': ('2005-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'),
        '2021–24': ('2021-01-01', '2024-12-31'), '2025–2026.11（保留集）': ('2025-01-01', END)}
OUT = LAB / 'cache' / 'M294'


def stats(r, b=None):
    r = pd.Series(r).dropna(); e = (1 + r).cumprod(); y = len(r) / 252
    cg = e.iloc[-1] ** (1 / y) - 1; dd = e / e.cummax() - 1; md = dd.min(); sd = r.std() * np.sqrt(252)
    down = r[r < 0].std() * np.sqrt(252)
    # 最長回撤期（交易日）：從高點到回到高點
    uw = (dd < 0).astype(int); g = (uw.diff() != 0).cumsum(); longest = int(uw.groupby(g).sum().max()) if uw.any() else 0
    m = (1 + r).groupby(r.index.to_period('M')).prod() - 1
    o = dict(年化=cg, 波動=sd, Sharpe=r.mean() * 252 / sd if sd > 0 else np.nan, Sortino=r.mean() * 252 / down if down > 0 else np.nan,
             最大回撤=md, Calmar=cg / -md if md < 0 else np.nan, 最長回撤期日=longest, Ulcer=float(np.sqrt((dd ** 2).mean())),
             偏態=float(r.skew()), 峰態=float(r.kurt()), VaR95=float(r.quantile(0.05)), CVaR95=float(r[r <= r.quantile(0.05)].mean()),
             月勝率=float((m > 0).mean()), 最佳月=float(m.max()), 最差月=float(m.min()))
    if b is not None:
        b = pd.Series(b).reindex(r.index).fillna(0); c = np.cov(r, b); beta = c[0, 1] / c[1, 1]
        eb = (1 + b).cumprod(); cb = eb.iloc[-1] ** (1 / y) - 1
        a = (r - beta * b).mean() * 252; act = r - b; te = act.std() * np.sqrt(252)
        mb = (1 + b).groupby(b.index.to_period('M')).prod() - 1
        up = mb > 0; dn = mb < 0
        o.update(指數年化=cb, beta=beta, alpha=a, 相關=float(np.corrcoef(r, b)[0, 1]), 資訊比率=act.mean() * 252 / te if te > 0 else np.nan,
                 上漲捕獲=float(m[up].mean() / mb[up].mean()), 下跌捕獲=float(m[dn].mean() / mb[dn].mean()))
    return o


def det_path(sim, start=START, end=END):
    """確定路徑（不略過、不錯開）：逐日記錄現金比例與持股檔數。"""
    d = sim.dates; i0 = int(d.searchsorted(pd.Timestamp(start))); T = int(d.searchsorted(pd.Timestamp(end), side='right'))
    A = full.Account(sim, 1.0, 0.0, np.random.default_rng(0)); ret = np.zeros(T); cash = np.zeros(T); nh = np.zeros(T); val = np.zeros(T)
    for i in range(i0, T):
        ret[i] = A.step(i, i0); cash[i] = A.cash / A.eqp if A.eqp > 0 else 1; nh[i] = int((A.sh > 0).sum()); val[i] = A.eqp
    ix = d[i0:T]
    return pd.Series(ret[i0:T], ix), pd.Series(cash[i0:T], ix), pd.Series(nh[i0:T], ix), A


def drawdowns(r, k=8):
    e = (1 + r).cumprod(); peak = e.cummax(); dd = e / peak - 1; out = []; i = 0; idx = e.index
    while i < len(e):
        if dd.iloc[i] < 0:
            s = i - 1 if i > 0 else 0; j = i
            while j < len(e) and dd.iloc[j] < 0: j += 1
            seg = dd.iloc[i:j]; t = seg.idxmin()
            out.append(dict(高點=str(idx[s].date()), 谷底=str(t.date()), 回復=(str(idx[j].date()) if j < len(e) else '未回復'), 深度=float(seg.min()),
                            下跌日=int(idx.get_loc(t) - s), 總長日=int(j - s)))
            i = j
        else: i += 1
    return sorted(out, key=lambda x: x['深度'])[:k]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    B = Base(); d = pd.DatetimeIndex(B.dates); trp = pd.Series(np.asarray(B.get('TAIEX_TR_RET'), np.float64), index=d)
    taip = pd.Series(np.asarray(B.get('TAIEX_P'), np.float64), index=d)
    S = engine.load_spec('x_dh5'); sim = full.FullSim(S, B)
    # 1) 300 條路徑
    P = []
    for sb in SEEDS:
        for p in range(NP): P.append(sim.path(p, sb, start=START, end=END)[0])
    R = pd.concat(P, axis=1).fillna(0); bm = trp.loc[R.index]
    seg_rows = {}
    for nm, (lo, hi) in SEGS.items():
        M = pd.DataFrame([stats(R.iloc[:, k].loc[lo:hi], bm.loc[lo:hi]) for k in range(R.shape[1])])
        seg_rows[nm] = M.median(numeric_only=True).to_dict()
        seg_rows[nm]['種子方向'] = None
    full_m = pd.DataFrame([stats(R.iloc[:, k], bm) for k in range(R.shape[1])])
    disp = {c: [float(full_m[c].quantile(q)) for q in (0.05, 0.5, 0.95)] for c in ('年化', '最大回撤', 'Calmar', 'Sharpe')}
    seedmed = {sb: pd.DataFrame([stats(R.iloc[:, k]) for k in range(i * NP, (i + 1) * NP)]).median(numeric_only=True)[['年化', '最大回撤', 'Calmar']].to_dict()
               for i, sb in enumerate(SEEDS)}
    cum = (1 + R).cumprod(); band = cum.quantile([0.05, 0.5, 0.95], axis=1).T
    order = full_m['年化'].rank().sub(len(full_m) / 2).abs().idxmin(); medpath = R.iloc[:, order]
    # 2) 確定路徑
    rd, cashr, nh, A = det_path(sim)
    det = stats(rd, bm)
    yr = pd.DataFrame({'策略（確定路徑）': (1 + rd).groupby(rd.index.year).prod() - 1, '策略（中位數路徑）': (1 + medpath).groupby(medpath.index.year).prod() - 1,
                       '指數（TAIEX 含息）': (1 + bm).groupby(bm.index.year).prod() - 1})
    yr['超額（確定路徑）'] = yr.iloc[:, 0] - yr.iloc[:, 2]
    mon = (1 + rd).groupby([rd.index.year, rd.index.month]).prod() - 1
    # 交易統計
    sid = B.sid; name = B.P['meta']['name'].astype(str).to_numpy() if 'name' in B.P['meta'] else sid
    real = pd.DataFrame(A.real, columns=['日期', 'j', 'got', 'c', 'why']); real['pnl'] = real.got - real.c; real['ret'] = real.pnl / real.c
    buys = pd.DataFrame([x for x in A.log if x[1] == '買'], columns=['日期', '買賣', 'j', 'q', 'px', 'why'])
    sells = pd.DataFrame([x for x in A.log if x[1] == '賣'], columns=['日期', '買賣', 'j', 'q', 'px', 'why'])
    # 持有期：每檔從第一次買進到全部賣出
    hold_days = []; open_ = {}
    for (dt, side, j, q, px, why) in A.log:
        if side == '買' and j not in open_: open_[j] = dt
        if side == '賣' and j in open_ and why != '減碼': hold_days.append((dt - open_.pop(j)).days)
    hold_days = [x for x in hold_days if x > 0]
    rep = real.groupby('j').pnl.sum().sort_values(ascending=False); tot = rep.sum()
    win = real[real.why != '減碼']
    yrs = len(rd) / 252
    turn = (buys.q * buys.px).sum() / yrs  # 以期初 1 元計的買進金額不可比，改用權益比例
    eqv = (1 + rd).cumprod()
    bval = buys.assign(eq=lambda x: eqv.reindex(pd.DatetimeIndex(x.日期)).to_numpy()); turnover = float((bval.q * bval.px / bval.eq).sum() / yrs)
    trades = dict(買進筆數=len(buys), 賣出筆數=len(sells), 每年換股次數=round(len(set(buys.日期)) / yrs, 1), 平均持有天數=float(np.mean(hold_days)) if hold_days else None,
                  持有天數中位數=float(np.median(hold_days)) if hold_days else None, 出場勝率=float((win.pnl > 0).mean()),
                  平均獲利報酬=float(win.ret[win.pnl > 0].mean()), 平均虧損報酬=float(win.ret[win.pnl <= 0].mean()),
                  獲利因子=float(win.pnl[win.pnl > 0].sum() / -win.pnl[win.pnl <= 0].sum()), 前10檔貢獻占比=float(rep.head(10).sum() / tot),
                  前10檔=[f'{sid[j]} {name[j]}' for j in rep.head(10).index], 最差5檔=[f'{sid[j]} {name[j]}' for j in rep.tail(5).index],
                  平均持股檔數=float(nh[nh.index >= '2005-02-15'].mean()), 平均現金比例=float(cashr.mean()), 空手日比例=float((nh == 0).mean()),
                  年換手倍數_買進金額除權益=turnover, 不同股票數=int(real.j.nunique()))
    # 大盤 200 日線（前一日）
    ma = taip.rolling(200).mean(); above = (taip > ma).shift(1).reindex(rd.index).fillna(False).astype(bool)
    regime = {k: dict(天數比例=float(m.mean()), 策略年化=float((1 + rd[m]).prod() ** (252 / m.sum()) - 1), 指數年化=float((1 + bm[m]).prod() ** (252 / m.sum()) - 1))
              for k, m in (('大盤在 200 日線上', above), ('大盤在 200 日線下', ~above))}
    # 滾動 12 個月
    me = (1 + rd).groupby(rd.index.to_period('M')).prod(); mb = (1 + bm).groupby(bm.index.to_period('M')).prod()
    r12 = me.rolling(12).apply(np.prod, raw=True) - 1; b12 = mb.rolling(12).apply(np.prod, raw=True) - 1
    roll = dict(勝過指數比例=float((r12 > b12).dropna().mean()), 最差12個月=float(r12.min()), 最佳12個月=float(r12.max()), 負報酬比例=float((r12 < 0).dropna().mean()))
    # 滑價敏感度
    sens = {}
    for sl in (0.0015, 0.003, 0.005):
        s2 = full.FullSim(dict(S, costs=dict(S['costs'], slip=sl)), B)
        Q = [s2.path(p, 1000, start=START, end=END)[0] for p in range(NP)]
        mm = pd.DataFrame([stats(q) for q in Q]).median(numeric_only=True); sens[f'{sl:.2%}'] = dict(年化=mm['年化'], 最大回撤=mm['最大回撤'], Calmar=mm['Calmar'])
    # PSR／DSR（路徑平均日報酬）
    mean_r = R.mean(axis=1)
    try:
        psr = float(E.psr(mean_r)); dsr = float(E.dsr(mean_r, 802, 0.25 / 252))   # 假設試驗間年化 Sharpe 標準差 0.5
    except Exception: psr = dsr = None
    dds = drawdowns(rd)
    rep_ = dict(期間=[START, END], 設定=S, 分段=seg_rows, 路徑分布=disp, 各種子中位數={str(k): v for k, v in seedmed.items()}, 確定路徑=det, 逐年=yr.reset_index().rename(columns={'index': '年'}).to_dict('records'),
                逐月={f'{y}-{m:02d}': float(v) for (y, m), v in mon.items()}, 前8大回撤=dds, 交易統計=trades, 大盤狀態=regime, 滾動12月=roll, 滑價敏感度=sens, PSR=psr, DSR_N802=dsr)
    curves = dict(日期=[str(x.date()) for x in R.index], 中位數路徑=[float(x) for x in (1 + medpath).cumprod()], P5=[float(x) for x in band[0.05]], P50=[float(x) for x in band[0.5]],
                  P95=[float(x) for x in band[0.95]], 確定路徑=[float(x) for x in (1 + rd).cumprod()], 指數=[float(x) for x in (1 + bm).cumprod()],
                  確定路徑回撤=[float(x) for x in ((1 + rd).cumprod() / (1 + rd).cumprod().cummax() - 1)], 現金比例=[float(x) for x in cashr], 持股檔數=[int(x) for x in nh])
    (OUT / 'report.json').write_text(json.dumps(dict(rep_, 曲線=curves), ensure_ascii=False, default=float), encoding='utf-8')
    # 摘要
    f = lambda x: f'{x:+.1%}'; g = lambda x: f'{x:.2f}'
    L = ['# M-294：主候選（X ∩ 距 52 週高 ≤ 5%）完整回測報告 2005-01～2026-11-13\n',
         '設定：E1b、滑價 0.30%、手續費 0.085%、稅 0.3%、skip 0.2；3 組種子 × 100 路徑中位數。描述性，不做判定。\n',
         '| 區段 | 年化 | 指數年化 | 波動 | Sharpe | Sortino | 最大回撤 | Calmar | 最長回撤期（日） | beta | alpha | 月勝率 |', '|' + '---|' * 12]
    for nm, m in seg_rows.items():
        L.append(f"| {nm} | {f(m['年化'])} | {f(m['指數年化'])} | {m['波動']:.1%} | {g(m['Sharpe'])} | {g(m['Sortino'])} | {m['最大回撤']:.1%} | {g(m['Calmar'])} | {m['最長回撤期日']:.0f} | {g(m['beta'])} | {f(m['alpha'])} | {m['月勝率']:.0%} |")
    L.append(f"\n- 路徑分布（全期 5／50／95 百分位）：年化 {'／'.join(f(x) for x in disp['年化'])}；回撤 {'／'.join(f'{x:.1%}' for x in disp['最大回撤'])}；Calmar {'／'.join(g(x) for x in disp['Calmar'])}。")
    L.append('- 各種子中位數（年化／回撤／Calmar）：' + '；'.join(f"{k}：{f(v['年化'])}／{v['最大回撤']:.1%}／{g(v['Calmar'])}" for k, v in seedmed.items()))
    L.append(f"- 確定路徑（全候選不略過）：年化 {f(det['年化'])}、回撤 {det['最大回撤']:.1%}、Calmar {g(det['Calmar'])}、Sharpe {g(det['Sharpe'])}、偏態 {det['偏態']:.2f}、峰態 {det['峰態']:.1f}、日 VaR95 {det['VaR95']:.2%}、CVaR95 {det['CVaR95']:.2%}、上漲捕獲 {det['上漲捕獲']:.2f}、下跌捕獲 {det['下跌捕獲']:.2f}、資訊比率 {g(det['資訊比率'])}。")
    L.append('- 滑價敏感度（種子 1000）：' + '；'.join(f"{k}：{f(v['年化'])}／{v['最大回撤']:.1%}／{g(v['Calmar'])}" for k, v in sens.items()))
    L.append(f"- 大盤狀態（前一日 200 日線）：" + '；'.join(f"{k}（{v['天數比例']:.0%} 天）策略 {f(v['策略年化'])}、指數 {f(v['指數年化'])}" for k, v in regime.items()))
    L.append(f"- 滾動 12 個月：勝過指數 {roll['勝過指數比例']:.0%}、負報酬 {roll['負報酬比例']:.0%}、最差 {f(roll['最差12個月'])}、最佳 {f(roll['最佳12個月'])}。")
    L.append(f"- PSR {psr if psr is None else f"{psr:.3f}"}、DSR（N=802，假設試驗間年化 Sharpe 標準差 0.5）{dsr if dsr is None else f'{dsr:.3f}'}（路徑平均日報酬）。")
    t = trades
    L.append(f"- 交易：買進 {t['買進筆數']} 筆、每年換股 {t['每年換股次數']} 次、持有天數平均 {t['平均持有天數']:.0f}／中位數 {t['持有天數中位數']:.0f}、出場勝率 {t['出場勝率']:.0%}、平均賺 {f(t['平均獲利報酬'])}／平均賠 {f(t['平均虧損報酬'])}、獲利因子 {t['獲利因子']:.2f}、前 10 檔貢獻 {t['前10檔貢獻占比']:.0%}、平均持股 {t['平均持股檔數']:.1f} 檔、平均現金 {t['平均現金比例']:.0%}、空手日 {t['空手日比例']:.0%}、年換手 {t['年換手倍數_買進金額除權益']:.1f} 倍、不同股票 {t['不同股票數']} 檔。")
    L.append('\n## 前 8 大回撤（確定路徑）\n| 高點 | 谷底 | 回復 | 深度 | 下跌日 | 總長日 |\n|---|---|---|---|---|---|')
    for x in dds: L.append(f"| {x['高點']} | {x['谷底']} | {x['回復']} | {x['深度']:.1%} | {x['下跌日']} | {x['總長日']} |")
    L.append('\n## 逐年（確定路徑／中位數路徑／指數／超額）\n| 年 | 確定 | 中位數 | 指數 | 超額 |\n|---|---|---|---|---|')
    for y, r_ in yr.iterrows(): L.append(f"| {y} | {f(r_.iloc[0])} | {f(r_.iloc[1])} | {f(r_.iloc[2])} | {f(r_.iloc[3])} |")
    fm = seg_rows['全期 2005–2026.11']
    head = f"全期年化 {f(fm['年化'])}、回撤 {fm['最大回撤']:.1%}、Calmar {g(fm['Calmar'])}（指數 {f(fm['指數年化'])}）；描述性"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0, series={'x_dh5_det': rd})


if __name__ == '__main__':
    print(main()['summary'])
