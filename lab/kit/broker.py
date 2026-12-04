# 讀券商匯出的「成交明細」（目前支援元大格式：交易帳號、成交日期、種類、代號、商品名稱、數量、成交價、成交價金、手續費、交易稅…）。
# 只取比對需要的欄位；**交易帳號一律丟掉，不寫入任何檔案**。
# 用法：read_broker(路徑或位元組, 檔名) → DataFrame[日期, 代碼, 名稱, 買賣, 股數, 成交價, 成交價金, 手續費, 交易稅, 種類]
import io
import pandas as pd

COLS = ['日期', '代碼', '名稱', '買賣', '股數', '成交價', '成交價金', '手續費', '交易稅', '種類']
ALIAS = {'日期': ['成交日期', '交易日期', '日期'], '代碼': ['代號', '股票代號', '商品代號', '證券代號'], '名稱': ['商品名稱', '股票名稱', '名稱'],
         '種類': ['種類', '交易類別', '買賣別', '買賣'], '股數': ['數量', '成交股數', '股數'], '成交價': ['成交價', '成交單價', '價格'],
         '成交價金': ['成交價金', '成交金額'], '手續費': ['手續費'], '交易稅': ['交易稅', '證交稅']}


def _find_header(raw):
    for r in range(min(len(raw), 30)):
        vals = [str(x).strip() for x in raw.iloc[r].tolist()]
        if any(v in vals for v in ALIAS['代碼']) and any(v in vals for v in ALIAS['成交價']): return r
    raise ValueError('看不懂這個檔案：找不到「代號」與「成交價」欄位。請用券商的「成交明細」匯出檔（Excel 或 CSV）。')


def _num(x):
    try: return float(str(x).replace(',', '').strip())
    except ValueError: return float('nan')


def read_broker(src, filename='x.xlsx'):
    data = src if isinstance(src, (bytes, bytearray)) else open(src, 'rb').read()
    if filename.lower().endswith(('.xlsx', '.xlsm', '.xls')): raw = pd.read_excel(io.BytesIO(data), header=None, dtype=object)
    else:
        for enc in ('utf-8-sig', 'cp950', 'big5'):
            try: raw = pd.read_csv(io.BytesIO(data), header=None, dtype=object, encoding=enc); break
            except UnicodeDecodeError: continue
        else: raise ValueError('CSV 編碼無法辨識')
    h = _find_header(raw); df = raw.iloc[h + 1:].copy(); df.columns = [str(x).strip() for x in raw.iloc[h]]
    pick = {}
    for k, names in ALIAS.items():
        for n in names:
            if n in df.columns: pick[k] = n; break
    for k in ('日期', '代碼', '種類', '股數', '成交價'):
        if k not in pick: raise ValueError(f'找不到「{ALIAS[k][0]}」欄')
    out = pd.DataFrame({k: df[v].to_numpy() for k, v in pick.items()})        # 交易帳號等其他欄位不保留
    out['代碼'] = out['代碼'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
    out = out[out['代碼'].str.fullmatch(r'[0-9A-Z]{4,6}')]                     # 去掉「台幣小計」等列
    out['日期'] = pd.to_datetime(out['日期'], errors='coerce').dt.strftime('%Y-%m-%d'); out = out[out['日期'].notna()]
    k = out['種類'].astype(str)
    out['買賣'] = k.map(lambda s: '買' if '買' in s else ('賣' if '賣' in s else ''))
    out = out[out['買賣'] != '']
    for c in ('股數', '成交價', '成交價金', '手續費', '交易稅'):
        out[c] = out[c].map(_num) if c in out else float('nan')
    if '名稱' not in out: out['名稱'] = ''
    return out[COLS].reset_index(drop=True)


def merge(old, new):
    """合併新舊成交，完全相同的列只留一筆（重複匯入同一個檔不會重複計算）。"""
    df = pd.concat([old, new], ignore_index=True) if old is not None and len(old) else new
    return df.drop_duplicates().sort_values(['日期', '代碼', '買賣']).reset_index(drop=True)
