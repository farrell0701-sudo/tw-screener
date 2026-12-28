"""O-204：高勝率能不能用出場換來？（使用者：目標高勝率、較低報酬、鐘形獲利結構；現策略常被雙巴）只看 2017-05-15～2020-12-31
【看結果前寫定】進場＝O-202 主規則的訊號（收盤價）。用 1 分鐘 K 判斷先碰停利或停損；同一分鐘兩邊都碰算停損；最長抱 95 根（約 5 日）；抱著時不理新訊號。
 A 順勢：停利/停損（%）＝0.3/0.6、0.5/0.5、0.5/1.0、1.0/1.0、1.0/0.5（5 格）
 B 反過來做（賭雙巴）：同樣 5 格
 C 原規則整個反向（賺賠互換）1 格
 對照：同樣多空筆數、隨機時間進場 200 次 → 勝率與每筆淨損益的運氣範圍。
 共 11 格，不挑最好的。成本同 O-202。
事前預期：A、B 勝率由停利停損比例決定（約 停損÷(停利+停損)），每筆淨損益多為負；B 的勝率高但 X1＋SP 大跌週會賠。"""
import io, contextlib, warnings
warnings.filterwarnings('ignore'); s_ = open('txf_h60ma.py', encoding='utf-8').read()
with contextlib.redirect_stdout(io.StringIO()): exec(s_.replace('Path(__file__)', "Path('txf_h60ma.py')"))
u = u.reset_index(drop=True); f_ = u.f.to_numpy(float); mo, mh, ml, mc = (u[k].to_numpy(float) * f_ for k in ('open', 'high', 'low', 'close')); mt = u.ts.to_numpy(); mtd = u.trade_date.to_numpy(); be = np.searchsorted(mt, K.te.to_numpy()); assert np.allclose(mc[be], c)
sd_ = np.array([z[2] for z in T]); en = np.array([z[0] for z in T]); N = len(c); mroll = np.zeros(len(u), int); mroll[1:] = [(a != b) and (a in roll) for a, b in zip(mtd[1:], mtd[:-1])]; cr = np.cumsum(mroll)
def run(E, Sd, tp, sl, daily=False):
    o = []; nxt = -1; dv = np.zeros(len(u)) if daily else None
    for a, s in zip(E, Sd):
        if a <= nxt or a >= N - 2: continue
        i0 = be[a]; i1 = be[min(a + 95, N - 1)]; p = mc[i0]; up, dn = (mh[i0 + 1:i1 + 1], ml[i0 + 1:i1 + 1]) if s > 0 else (-ml[i0 + 1:i1 + 1], -mh[i0 + 1:i1 + 1]); P0 = s * p
        h1, h2 = up >= P0 + p * tp, dn <= P0 - p * sl; k1 = int(h1.argmax()) if h1.any() else 10**9; k2 = int(h2.argmax()) if h2.any() else 10**9; op = s * mo[i0 + 1:i1 + 1]
        if min(k1, k2) == 10**9: k = i1 - i0 - 1; g = s * (mc[i1] / p - 1)
        elif k2 <= k1: k = k2; g = min(-sl, (op[k] - P0) / p)      # 跳空穿過停損用開盤價
        else: k = k1; g = max(tp, (op[k] - P0) / p)
        x1 = i0 + 1 + k; cst = 2 * side[a] * (1 + cr[x1] - cr[i0]); o.append((s, g - cst)); nxt = int(np.searchsorted(be, x1))
        if daily: path = np.r_[0, s * (mc[i0 + 1:x1] / p - 1), g]; dv[i0:x1 + 1] += np.diff(np.r_[0, path]); dv[x1] -= cst
    r = np.array([z[1] for z in o]) * 100; return r, (pd.Series(dv).groupby(mtd).sum().reindex(D).fillna(0).to_numpy() if daily else None)
from scipy.stats import skew
rng = np.random.default_rng(204); lo = int(np.argmax(td >= np.datetime64(start))) + 61; rows = []
for nm, m in (('A 順勢', 1), ('B 反做', -1)):
    for tp, sl in ((.003, .006), (.005, .005), (.005, .01), (.01, .01), (.01, .005)):
        r, v = run(en, sd_ * m, tp, sl, True); R0 = [run(np.sort(rng.integers(lo, N - 100, len(en))), rng.permutation(sd_ * m), tp, sl)[0] for _ in range(200)]; mu = np.array([z.mean() for z in R0]); wr = np.array([(z > 0).mean() for z in R0]) * 100
        rows.append(dict(格=f'{nm} 利{tp * 100:g}/損{sl * 100:g}', 筆=len(r), 勝率=(r > 0).mean() * 100, 隨機勝率=wr.mean(), 每筆淨=r.mean(), 隨機淨95=f'{np.quantile(mu, .025):+.3f}～{np.quantile(mu, .975):+.3f}', 勝過隨機=(mu < r.mean()).mean() * 100, 淨夏普=sh(v), 年化=ann(v) * 100, 回撤=mdd(v) * 100, 偏態=skew(r), 最差週=np.expm1(w(v)[worst]).mean() * 100, 相關=np.corrcoef(v, B)[0, 1]))
G, Nn, _, _ = main; rv = -G - (G - Nn); q = np.array([-z[3] - 2 * side[z[0]] for z in T]) * 100; rows.append(dict(格='C 原規則反向', 筆=len(q), 勝率=(q > 0).mean() * 100, 每筆淨=q.mean(), 淨夏普=sh(rv), 年化=ann(rv) * 100, 回撤=mdd(rv) * 100, 偏態=skew(q), 最差週=np.expm1(w(rv)[worst]).mean() * 100, 相關=np.corrcoef(rv, B)[0, 1]))
q = np.array([z[3] - 2 * side[z[0]] for z in T]) * 100; rows.append(dict(格='（原規則）', 筆=len(q), 勝率=(q > 0).mean() * 100, 每筆淨=q.mean(), 淨夏普=sh(Nn), 年化=ann(Nn) * 100, 回撤=mdd(Nn) * 100, 偏態=skew(q), 最差週=np.expm1(w(Nn)[worst]).mean() * 100, 相關=np.corrcoef(Nn, B)[0, 1]))
pd.set_option('display.width', 250); pd.set_option('display.unicode.east_asian_width', True); print(pd.DataFrame(rows).round(3).to_string(index=False))
