# O-184：SP 50＋定版 50（使用者 2026-12-28 指定）；口徑、標準、路徑全同 O-183（對照＝乙 X1 50＋定版 50），只加「戊」一種
from pathlib import Path
F = Path(__file__).resolve().parent; T_ = (F / 'mix_three_books_b.py').read_text(encoding='utf-8')
T_ = T_.replace("'X1': (1, 0, 0, 0), 'SP'", "'戊 SP 50＋定版 50': (0, .5, .3, .2), 'X1': (1, 0, 0, 0), 'SP'").replace("for n in ('丙 各 1/3', '丁 X1 50＋定版 25＋SP 25', '甲 X1 50＋SP 50'):", "for n in ('戊 SP 50＋定版 50', '丙 各 1/3', '甲 X1 50＋SP 50'):").replace("Path(__file__).resolve().parent / 'mix_three_books.py'", "F / 'mix_three_books.py'"); assert T_.count('戊') == 2
exec(T_)
print('\n八、戊的回撤（平均路徑，最深 5 段）'); e = np.cumprod(1 + g['戊 SP 50＋定版 50']); mk = np.zeros(len(e), bool)
for _ in range(5):
    ee = np.where(mk, np.nan, e); pk = pd.Series(ee).cummax().to_numpy(); dd = ee / pk - 1; b = int(np.nanargmin(dd)); a = int(np.nanargmax(ee[:b + 1])); en = next((q for q in range(b, len(e)) if e[q] >= e[a]), len(e) - 1); mk[a:en + 1] = True; print(f'    {ds[a].date()}→{ds[b].date()}（{en - b} 日回前高）：' + '、'.join(f'{n[:3].strip()} {np.prod(1 + v[a + 1:b + 1]) - 1:+.1%}' for n, v in g.items()))
