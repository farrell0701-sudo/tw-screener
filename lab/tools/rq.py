# 研究記憶查詢（rq＝research query）：把登記簿（registry_M.md、registry_L.md）整理成可查詢的表。
#
# 用法（在 tw-screener 資料夾執行；登記簿有更新會自動重建索引）：
#   python lab/tools/rq.py 轉折                  關鍵字搜尋（標題＋內文），列出編號、日期、結論、標題
#   python lab/tools/rq.py 轉折 反彈 --all       多個關鍵字＝全部都要出現；--all 列出全部（預設最多 40 筆）
#   python lab/tools/rq.py --id M-474            看一筆登記的全文
#   python lab/tools/rq.py --related M-462       哪些登記提到 M-462
#   python lab/tools/rq.py --series O          觀察紀錄（lab/OBSERVATIONS.md，觀察期）
#   python lab/tools/rq.py --dirs                各研究方向：筆數、最後一筆、最後結論
#   python lab/tools/rq.py 營收 --verdict 結案    只看某種結論（通過／結案／未定）
#   python lab/tools/rq.py 營收 --series L --since 2026-12-01
#   python lab/tools/rq.py --sql "select verdict, count(*) from r group by 1"   （需 pip install duckdb；表名 r）
#
# 結論分類（從「結果」那一行自動判斷，可能有誤，以原文為準）：
#   結案＝不通過／否決／不成立／不提名／結案／無明確效果；描述＝描述性分析（無通過與否）；通過＝通過／提名／成立／採用；
#   未定＝沒有結果行或判斷不出。
# 索引存在 lab/cache/registry_index.pkl（不入庫）。
import argparse, re, sys
from pathlib import Path
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
REG = [LAB / 'registry' / 'registry_M.md', LAB / 'registry' / 'registry_L.md', LAB / 'OBSERVATIONS.md']
IDX = LAB / 'cache' / 'registry_index.pkl'
HEAD = re.compile(r'^## (?P<id>[MLO]-\d+[A-Z]?)(?P<rest>.*)$')
NEG = ('不通過', '否決', '不成立', '不提名', '未提名', '提名：無', '結案', '無明確效果', '不採用', '失敗', '都不', '皆不', '無一')
POS = ('通過', '提名', '成立', '採用')
RES = re.compile(r'^\s*-\s*\**\s*([ML]-\d+[A-Z]?\s*)?(修正版|保留集驗收|驗收|複核)?\s*結果')


def head_title(h):
    """「（…）：標題」：找第一個全形括號的配對右括號，取其後的標題。"""
    i = h.find('（')
    if i < 0: return h.strip(' ：')
    dep = 0
    for k in range(i, len(h)):
        if h[k] == '（': dep += 1
        elif h[k] == '）':
            dep -= 1
            if dep == 0: return h[k + 1:].lstrip('：: ').strip() or h.strip()
    return h.strip()
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass


def verdict(line, head=''):
    if not line: return '未定'
    if any(k in line for k in NEG): return '結案'
    if '描述' in head: return '描述'
    if any(k in line for k in POS): return '通過'
    return '描述' if '描述' in line else '未定'


def build():
    rows = []
    for p in REG:
        lines = p.read_text(encoding='utf-8').splitlines(); cur = None
        def flush():
            if cur is None: return
            body = '\n'.join(cur['lines']); res = [l for l in cur['lines'] if RES.match(l)]
            head = cur['rest']; d = re.search(r'(20\d\d-\d\d-\d\d)', head)
            title = head_title(head)
            dr = re.search(r'[新小]方向「([^」]+)」', head + '\n' + body)
            rid = cur['id']; refs = sorted(set(re.findall(r'[MLO]-\d{3}[A-Z]?', body + head)) - {rid})
            if rid.startswith('O-'):
                jd = re.search(r'- 判斷：\s*(值得測|雜訊|待重看)', body); v = jd.group(1) if jd else '未定'
                rows.append(dict(id=rid, series='O', num=int(rid[2:]), date=d.group(1) if d else '', title=title[:200], direction='觀察', verdict=v,
                                 result=(re.search(r'- 數字：(.*)', body).group(1) if re.search(r'- 數字：(.*)', body) else '')[:400], has_results=False,
                                 refs=' '.join(refs), file=p.name, line=cur['ln'], text=head + '\n' + body)); return
            rows.append(dict(id=rid, series=rid[0], num=int(re.sub(r'\D', '', rid[2:])), date=d.group(1) if d else '', title=title[:200],
                             direction=dr.group(1) if dr else '', verdict=verdict(res[-1] if res else '', head), result=(res[-1].strip(' -*') if res else '')[:400],
                             has_results=(LAB / 'results' / rid.replace('-', '')).exists(), refs=' '.join(refs), file=p.name, line=cur['ln'], text=head + '\n' + body))
        for i, l in enumerate(lines, 1):
            m = HEAD.match(l)
            if m:
                flush(); cur = dict(id=m['id'], rest=m['rest'], ln=i, lines=[])
            elif l.startswith('## '):
                flush(); cur = None
            elif cur is not None: cur['lines'].append(l)
        flush()
    df = pd.DataFrame(rows)
    # 結果行有時寫在下一筆登記底下（兩筆一起登記時）：依結果行開頭寫明的編號重新歸位
    byid = {}
    for p in REG:
        for l in p.read_text(encoding='utf-8').splitlines():
            m = re.match(r'^\s*-\s*\**\s*([ML]-\d+[A-Z]?)\s*(修正版|保留集驗收|驗收|複核)?\s*結果', l)
            if m: byid[m.group(1)] = l
    for i, r in df.iterrows():
        if r.id in byid:
            l = byid[r.id]; df.at[i, 'result'] = l.strip(' -*')[:400]; df.at[i, 'verdict'] = verdict(l, r.text.split('\n', 1)[0])
    # 方向：沿用同一條血緣——後續登記若寫了「本項 M 第 n 筆」但沒寫方向，就不填；只保留有寫明的
    IDX.parent.mkdir(parents=True, exist_ok=True); df.to_pickle(IDX); return df


def load():
    if not IDX.exists() or any(p.stat().st_mtime > IDX.stat().st_mtime for p in REG): return build()
    return pd.read_pickle(IDX)


def show(df, n):
    if df.empty: print('（沒有符合的登記）'); return
    for _, r in df.head(n).iterrows():
        print(f"{r.id:<7} {r.date:<10} [{r.verdict}] {r.title[:70]}")
        if r.result: print(f"         └ {r.result[:150]}")
    if len(df) > n: print(f'…共 {len(df)} 筆，只列 {n} 筆（加 --all 看全部）')
    else: print(f'共 {len(df)} 筆')


def main():
    ap = argparse.ArgumentParser(description='登記簿查詢')
    ap.add_argument('kw', nargs='*'); ap.add_argument('--id'); ap.add_argument('--related'); ap.add_argument('--dirs', action='store_true')
    ap.add_argument('--verdict'); ap.add_argument('--series'); ap.add_argument('--since'); ap.add_argument('--sql'); ap.add_argument('--all', action='store_true')
    ap.add_argument('--rebuild', action='store_true')
    a = ap.parse_args(); df = build() if a.rebuild else load()
    if a.sql:
        import duckdb; r = df.drop(columns=['text']); print(duckdb.sql(a.sql).df().to_string(index=False)); return
    if a.id:
        x = df[df.id == a.id.upper()]
        if x.empty: print('找不到'); return
        r = x.iloc[0]; print(f'{r.file} 第 {r.line} 行\n'); print(r.text); return
    if a.related:
        rid = a.related.upper(); show(df[df.refs.str.split().apply(lambda s: rid in s)].sort_values('num'), 10 ** 6 if a.all else 40); return
    if a.dirs:
        d = df[df.direction != ''].sort_values(['date', 'num'])
        g = d.groupby('direction').agg(M=('series', lambda s: (s == 'M').sum()), L=('series', lambda s: (s == 'L').sum()), 開始=('date', 'min'), 最後=('id', 'last'), 最後結論=('verdict', 'last'))
        print(g.sort_values('開始').to_string()); print('\n（只列登記中寫明「新方向／小方向「…」」的；較早的方向沒有標記，請用關鍵字搜尋）'); return
    x = df
    for k in a.kw: x = x[x.text.str.contains(k, case=False, regex=False)]
    if a.verdict: x = x[x.verdict == a.verdict]
    if a.series: x = x[x.series == a.series.upper()]
    if a.since: x = x[x.date >= a.since]
    show(x.sort_values(['date', 'num'], ascending=False), 10 ** 6 if a.all else 40)


if __name__ == '__main__':
    try: main()
    except BrokenPipeError: pass
