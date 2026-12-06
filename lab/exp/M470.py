# M-470：X1 選股中，貼近 5 年（或 52 週）高點時的週量能放大與後續表現（奇偶分列）。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M416 import setup, xsel
from M403 import nw
from M469 import adj_ohlc


def main():
    B, d, fs = setup(); T = len(d); sid = np.asarray(B.sid).astype(str); U, OA = fs.U, fs.OA
    O, H, L, C, tr, atr, V = adj_ohlc(B); CA = np.asarray(B.get('CAff'), np.float64)
    LUL = np.asarray(B.P['LUL'], bool)
    vol = np.where(V, np.asarray(B.P['V'], np.float64), 0.0)
    wk = pd.DatetimeIndex(d).to_period('W-FRI'); wkeys = np.unique(wk); widx = np.searchsorted(wkeys, wk)
    Wv = np.zeros((len(wkeys), C.shape[1]))
    np.add.at(Wv, widx, vol)
    Wavg = pd.DataFrame(Wv).shift(1).rolling(20, min_periods=20).mean().to_numpy()
    with np.errstate(all='ignore'): WR = Wv / Wavg
    Hf = pd.DataFrame(np.where(np.isfinite(H), H, np.nan))
    HI = {'5 年（1,250 日）': Hf.rolling(1250, min_periods=1250).max().to_numpy(), '52 週（250 日）': Hf.rolling(250, min_periods=250).max().to_numpy()}
    START = {'5 年（1,250 日）': '2009-02-01', '52 週（250 日）': '2005-02-01'}
    Cf = pd.DataFrame(C).ffill().to_numpy()
    L_ = ['# M-470：X1 選股中貼近長期高點時的週放量（超額＝減同日 U 平均；隔日開盤進、漲停鎖死剔除）\n']
    verdict = {}
    for hn, HH in HI.items():
        L_.append(f'\n## 長期高點＝{hn}（{START[hn][:7]}～2024-12）\n| 代碼 | 組 | 筆數 | 占 X1 | 20 日 | 60 日 | 60 日左尾 | 60 日右尾 |\n|---|---|---|---|---|---|---|---|')
        oks = []
        for par in (1, 0):
            pm = np.array([s[-1].isdigit() and int(s[-1]) % 2 == par for s in sid])
            rec = {g: {'x20': [], 'x60': [], 'lo': [], 'hi': [], 'n': 0} for g in ('貼高＋放量', '貼高未放量', '未貼高')}; mon = []; tot = 0
            for i in sorted(fs.rd):
                if not (pd.Timestamp(START[hn]) <= d[i] <= pd.Timestamp('2024-12-31')) or i + 61 >= T: continue
                t = i - 1; w = widx[t] - 1                             # 上一個完整週
                js = np.nonzero(xsel(B, fs, i) & pm & (OA[i + 1] > 0) & ~LUL[i + 1])[0]
                if not len(js): continue
                tot += len(js)
                with np.errstate(invalid='ignore'):
                    near = Cf[t, js] >= 0.95 * HH[t, js]; vx = WR[w, js] >= 1.5
                grp = {'貼高＋放量': near & vx, '貼高未放量': near & ~vx, '未貼高': ~near}
                X = {}
                for h in (20, 60):
                    o = OA[i + 1 + h].copy(); bad = ~(o > 0); o[bad] = CA[i + 1 + h][bad]
                    with np.errstate(all='ignore'): r = o / OA[i + 1] - 1
                    ok = U[i] & (OA[i + 1] > 0) & np.isfinite(r); X[h] = r - r[ok].mean()
                    if h == 60: p10, p90 = np.percentile(X[60][ok], [10, 90])
                m = {}
                for g, s in grp.items():
                    sel = js[s]; rec[g]['n'] += len(sel)
                    v20, v60 = X[20][sel], X[60][sel]; v20 = v20[np.isfinite(v20)]; v60 = v60[np.isfinite(v60)]
                    rec[g]['x20'] += list(v20); rec[g]['x60'] += list(v60); rec[g]['lo'] += list(v60 < p10); rec[g]['hi'] += list(v60 > p90)
                    m[g] = v60.mean() if len(v60) else np.nan
                mon.append(m['貼高＋放量'] - m['貼高未放量'])
            for g, r_ in rec.items():
                L_.append(f'| {"奇數" if par else "偶數"} | {g} | {r_["n"]:,} | {r_["n"] / max(tot, 1):.0%} | {np.mean(r_["x20"]):+.2%} | {np.mean(r_["x60"]):+.2%} | {np.mean(r_["lo"]):.1%} | {np.mean(r_["hi"]):.1%} |')
            dm, dt = nw([x for x in mon if np.isfinite(x)])
            dl = np.mean(rec['貼高＋放量']['lo']) - np.mean(rec['貼高未放量']['lo'])
            ok = dm >= 0.015 and dt >= 2 and dl <= 0.01; oks.append(ok)
            L_.append(f'| {"奇數" if par else "偶數"} | **放量 − 未放量（同月配對，60 日）** | | | | {dm:+.2%}（t {dt:.1f}） | 左尾差 {dl:+.1%} | |')
        verdict[hn] = all(oks)
        L_.append(f'\n→ {hn}：量能是另一重確認 **{"成立" if verdict[hn] else "不成立"}**')
    head = '；'.join(f'{k}：{"成立" if v else "不成立"}' for k, v in verdict.items())
    L_.insert(1, f'**{head}**\n')
    return dict(summary='\n'.join(L_) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
