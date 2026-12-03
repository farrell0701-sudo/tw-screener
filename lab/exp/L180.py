# L-180：X 驗收前檢查——剔除最大貢獻股、滑價壓力、小資金執行。不計 DSR。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import L171, M266
from L177 import XVar, run
from L165 import END, SEGS, seg

FEE = 0.00085


class XBan(XVar):
    ban = np.zeros(0, int)
    def cands(self, t, ver):
        c = super().cands(t, ver)
        return c if ver == 'P0' or len(self.ban) == 0 else c[~np.isin(c, self.ban)]


def fmt(t): return ' | '.join(f"{t.loc[s,'年化']:+.1%}／{t.loc[s,'回撤']:.1%}／{t.loc[s,'Calmar']:.2f}" for s in SEGS)


def main():
    B = Base(); S = XBan(B); d = pd.DatetimeIndex(B.dates); trp = pd.Series(B.get('TAIEX_TR_RET'), index=d).loc[:END]
    trs = {s: (1 + trp.loc[a:b]).prod() ** (252 / len(trp.loc[a:b])) - 1 for s, (a, b) in SEGS.items()}
    O = np.asarray(B.P['O'], float); AMT = np.asarray(B.P['AMT'], float); keys = np.asarray(B.keys)
    # 貢獻估計（固定名單）
    CO = M266.cohorts(S); contrib = np.zeros(B.N); yrs = {}
    for k, (t, c, i0, i1) in enumerate(CO):
        if len(c) == 0: continue
        w = 1 / max(len(c), 10); p0 = S.OA[i0, c]
        p1 = np.where(S.V[i1, c] & (S.OA[i1, c] > 0), S.OA[i1, c], S.Cf[min(i1, S.TEND - 1) - 1, c])
        with np.errstate(all='ignore'): r = np.nan_to_num(p1 / p0 - 1)
        np.add.at(contrib, c, w * r)
        for j, rr in zip(c, r): yrs.setdefault(j, []).append((d[t].year, w * rr))
    order = np.argsort(-contrib); tot_pos = contrib[contrib > 0].sum(); tot = contrib.sum()
    L = ['# L-180：X 驗收前檢查（3 組種子 × 100 路徑中位數；到 2024-12-31）\n']
    res = {}
    # 一、剔除
    S.ban = np.zeros(0, int); XP = run(S, ('all', 10, 1.0)); tx = seg(XP, trp)
    T1 = {'X 原版': tx}
    for K in (5, 10, 20):
        S.ban = order[:K]; T1[f'剔除前 {K} 名'] = seg(run(S, ('all', 10, 1.0)), trp)
    S.ban = order[:10]; t79b = seg(run(S, ('pool', 10, 1.0, 'top10')), trp)
    S.ban = np.zeros(0, int)
    t10 = T1['剔除前 10 名']
    ok1 = all(t10.loc[s, 'Calmar'] >= 0.8 and t10.loc[s, '年化'] - trs[s] >= 0.10 for s in ('2005–15', '2016–20', '2021–24'))
    L.append(f"\n## 一、剔除最大貢獻股：{'通過（不依賴少數股票）' if ok1 else '不通過'}\n")
    L.append('| 版本 | ' + ' | '.join(SEGS) + ' |'); L.append('|' + '---|' * (len(SEGS) + 1))
    for k, t in T1.items(): L.append(f'| {k} | {fmt(t)} |')
    L.append('| 加權報酬指數 年化 | ' + ' | '.join(f'{trs[s]:+.1%}' for s in SEGS) + ' |')
    L.append(f'\n- 前 5／10／20 名占全部淨貢獻 {contrib[order[:5]].sum()/tot:.0%}／{contrib[order[:10]].sum()/tot:.0%}／{contrib[order[:20]].sum()/tot:.0%}（占正貢獻 {contrib[order[:20]].sum()/tot_pos:.0%}）；有貢獻紀錄的股票 {int((contrib != 0).sum())} 檔。')
    L.append('- 前 10 名（代碼：貢獻最大年份）：' + '、'.join(f"{keys[j]}（{max(yrs[j], key=lambda x: x[1])[0]}）" for j in order[:10]))
    L.append(f"- 參考 L-179 趨勢股前 10 檔剔除同一批前 10 名：{fmt(t79b)}")
    # 二、滑價
    T2 = {'滑價 0.15%（現行）': tx}
    for sl in (0.003, 0.005):
        L171.SLIP = sl; T2[f'滑價 {sl:.2%}'] = seg(run(S, ('all', 10, 1.0)), trp)
    L171.SLIP = 0.003; t79s = seg(run(S, ('pool', 10, 1.0, 'top10')), trp); L171.SLIP = 0.0015
    t3 = T2['滑價 0.30%']; ok2 = all(t3.loc[s, 'Calmar'] >= 0.8 * tx.loc[s, 'Calmar'] for s in ('2005–15', '2016–20', '2021–24'))
    L.append(f"\n## 二、滑價壓力（每邊）：{'通過（成本穩健）' if ok2 else '不通過'}\n")
    L.append('| 版本 | ' + ' | '.join(SEGS) + ' |'); L.append('|' + '---|' * (len(SEGS) + 1))
    for k, t in T2.items(): L.append(f'| {k} | {fmt(t)} |')
    L.append(f"| 參考 L-179 滑價 0.30% | {fmt(t79s)} |")
    # 週轉率
    turn = []
    prev = set()
    for (t, c, i0, i1) in CO:
        cur = set(c.tolist()); w = 1 / max(len(c), 10)
        turn.append(len(cur ^ prev) * w if prev or cur else 0); prev = cur
    L.append(f'\n- 固定名單月週轉率（買＋賣的權重合計）平均 {np.mean(turn):.0%}；每年約 {np.mean(turn)*12:.1f} 倍資金換手。')
    # 三、小資金
    L.append('\n## 三、小資金執行（固定名單、帳戶淨值固定）\n')
    L.append('| 帳戶 | 部位金額中位數 | 買不到 1 股 | 取整權重誤差平均 | 需零股（< 1,000 股） | 手續費 < 20 元 | 每月下單筆數 | 部位／當日成交金額 中位數 | 99 百分位 |'); L.append('|---|---|---|---|---|---|---|---|---|')
    rows = []
    for (t, c, i0, i1) in CO:
        if len(c) == 0: continue
        w = 1 / max(len(c), 10); px = O[i0, c]; am = AMT[t, c]
        for j, p_, a_ in zip(c, px, am):
            if p_ > 0: rows.append((t, w, p_, a_))
    R = pd.DataFrame(rows, columns=['t', 'w', 'px', 'amt'])
    nmon = R.t.nunique(); okA = None
    for A in (1e6, 3e6, 1e7, 3e7):
        tgt = R.w * A; sh = np.floor(tgt / R.px); act = sh * R.px; err = (tgt - act).abs() / tgt
        orders = len(R) * 2 * np.mean(turn) / max(np.mean([1 for _ in [0]]), 1) / nmon if False else np.mean(turn) / R.w.mean()
        cap = tgt / R.amt.replace(0, np.nan)
        L.append(f"| {A/1e4:,.0f} 萬 | {tgt.median():,.0f} 元 | {(sh == 0).mean():.1%} | {err.mean():.1%} | {(sh < 1000).mean():.0%} | {(tgt * FEE < 20).mean():.0%} | {orders:.0f} | {cap.median():.3%} | {cap.quantile(.99):.2%} |")
        if A == 1e6: okA = err.mean() < 0.05 and (sh == 0).mean() < 0.02
    L.append(f"\n判定（100 萬）：{'可執行' if okA else '有困難'}。註：部位金額以固定淨值計（實際淨值成長後誤差更小）；2020-10-26 前零股只能盤後交易，開盤成交假設對零股不成立。")
    head = f"剔除前 10 名：{'通過' if ok1 else '不通過'}（Calmar {t10.loc['2005–15','Calmar']:.2f}／{t10.loc['2016–20','Calmar']:.2f}／{t10.loc['2021–24','Calmar']:.2f}）；滑價 0.30%：{'通過' if ok2 else '不通過'}（{t3.loc['2005–15','Calmar']:.2f}／{t3.loc['2016–20','Calmar']:.2f}／{t3.loc['2021–24','Calmar']:.2f}）；100 萬：{'可執行' if okA else '有困難'}"
    L.insert(1, f'**結論：{head}**（X 原版 {tx.loc["2005–15","Calmar"]:.2f}／{tx.loc["2016–20","Calmar"]:.2f}／{tx.loc["2021–24","Calmar"]:.2f}）\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
