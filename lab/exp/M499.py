# M-499：合約負債年增（O-196 主定義）偶數確認，只測一次；定義見 registry_M.md
# 作法：原封不動執行 O-196 的兩支腳本，只把「奇數」換成「偶數」（避免重寫時改到定義）
# 測試用：M499_ODD=1 時只跑奇數（登記前除錯，不碰偶數）
import os, io, contextlib
from pathlib import Path
ND = Path(__file__).resolve().parents[1] / 'workbench' / 'notes'


def go(par):
    A = [("np.asarray(d.parity) == 1", f"np.asarray(d.parity) == {par}"), ("wb.universe(min_amt_q=.2)", f"wb.universe(min_amt_q=.2, parity={par})")]
    s = (ND / 'contract_liab.py').read_text(encoding='utf-8')
    for a, b in A: assert s.count(a) == 1, a; s = s.replace(a, b)
    c = (ND / 'contract_liab_check.py').read_text(encoding='utf-8'); k = "open('contract_liab.py', encoding='utf-8').read()"; assert c.count(k) == 1; c = c.replace(k, 'SRC')
    G = {'__name__': '__main__', '__file__': str(ND / 'contract_liab.py')}; H = {'__name__': 'chk', '__file__': str(ND / 'contract_liab_check.py'), 'SRC': s}; o = []; cwd = os.getcwd(); os.chdir(ND)
    try:
        for src, g in ((s, G), (c, H)):
            f = io.StringIO()
            with contextlib.redirect_stdout(f): exec(compile(src, '<O-196>', 'exec'), g)
            o.append('\n'.join(l for l in f.getvalue().splitlines() if '⚠⚠' not in l))
    finally: os.chdir(cwd)
    assert set((G['d'].parity[G['J']]).tolist()) == {par} and set((H['d'].parity[H['J']]).tolist()) == {par}
    A_ = H['A']; z = H['summ'](H['ser'](A_)); L = next(l for l in o[0].split('[甲 主配對]')[1].splitlines() if '左尾差' in l); left = float(L.split('差 ')[1].split('（')[0])
    J = [z['lo'] > 0, z['a'] > 0 and z['b'] > 0, z['pos'] >= 16, z['m'] >= 1.5, left <= 1]; return dict(z=z, left=left, J=[bool(x) for x in J], fm=H['fm'](z), txt=o)


def main():
    if os.environ.get('M499_ODD'): R = {'奇數（探索，重現用）': go(1)}
    else: R = {'偶數（確認）': go(0), '奇數（探索，重現用）': go(1)}
    k0 = next(iter(R)); r = R[k0]; J = r['J']; ok = all(J); ck = lambda x: '✓' if x else '✗'; v = '通過' if ok else ('不通過（有資訊但太小）' if all(J[:3]) else '不通過')
    out = ['# M-499：合約負債年增——偶數確認\n', f'**{v}**\n'] + [f'- 判準 {i} {n}：{ck(x)}' for i, (n, x) in enumerate(zip(('95% 下界 >0', '兩期皆 >0', '≥16／18 起點 >0', '差 ≥ +1.5 點', '左尾不多 1 點以上'), J), 1)]
    for k, x in R.items(): out += [f'\n## {k}\n', f'主配對 50 日差 {x["fm"]}；左尾差 {x["left"]:+.2f}', '\n### 主結果\n```', x['txt'][0].strip(), '```\n\n### 反駁檢查（必報，不列判準）\n```', x['txt'][1].strip(), '```']
    return dict(summary='\n'.join(out) + '\n', n_variants=0, headline=f'合約負債年增偶數確認 {v} {"".join(map(ck, J))}：主配對 50 日差 {r["fm"]}')


if __name__ == '__main__': print(main()['summary'])
