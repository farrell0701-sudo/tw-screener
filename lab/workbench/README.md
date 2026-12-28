# 研發工作台（Jupyter）

在自己電腦上自由觀察因子與訊號：因子參數可調、期間可調、看分位數報酬曲線、條件事件分布、換出場方式比較。

## 第一次使用

1. 打開命令提示字元，進到 tw-screener 資料夾，執行 `git pull origin research/lab`。
2. 在檔案總管雙擊 `lab\workbench\open_workbench.bat`。
   - 第一次會自動安裝 jupyterlab、matplotlib、tabulate（約 1～3 分鐘）。
   - 若還沒有研究面板（`lab\cache\panel`），會先自動建立（約 1 分鐘）。
   - 瀏覽器會打開 Jupyter，會自動開啟 `my_workbench.ipynb`（你的私人工作本，第一次開時從範本 `workbench.ipynb` 複製；不入庫，輸出不會推到公開 repo。要回到乾淨範本就刪掉它再開）。
3. 從上往下，每一格選取後按 `Shift + Enter` 執行。

資料位置：沿用 `lab/config.toml` 的 tw-data 標籤（`../tw-data-v1.1.1`）。若 tw-data 放在別處，開之前先在命令提示字元 `set TWDATA=D:\你的\tw-data`，再從同一個視窗執行 `lab\workbench\open_workbench.bat`。

記憶體：第一次建立籌碼資料時最多約 5 GB，之後因子都存成硬碟快取（`lab/cache/wb/`），日常約 2 GB。

## 之後每次

雙擊 `open_workbench.bat` → 執行第一格 `wb.init()` → 跳到想用的格子改參數執行。

## 主要功能

| 指令 | 用途 |
|---|---|
| `wb.factors()` | 因子清單（價格技術、營收、籌碼、大盤）與參數預設值 |
| `wb.f('名稱', 參數=值)` | 取得因子；可加減乘除、比較、`&`／`|`／`~` 組合；`.rank()` 每天百分位 |
| `wb.universe(...)` | 股池（成交額分位、最低價、上市／上櫃、奇偶代碼） |
| `wb.quantiles(因子, h=..., q=10, ...)` | 分位數報酬曲線：各組平均、中位數、勝率、左右尾率；頂組 − 底組；分時期、分奇偶 |
| `wb.events(條件, exit=wb.Exit(...), entry='open', ...)` | 條件事件：隔日開盤進場（`entry='close'`＝訊號日收盤進場，收漲停者視為買不到而剔除），依出場規則出場；每筆淨報酬分布、隨機對照、逐年、分奇偶、出場原因、MAE |
| `wb.Exit(hold, stop, stop_atr, take, trail, trail_atr, when, fill)` | 出場規則（任一成立就出場） |
| `wb.ic(...)`、`wb.corr(...)`、`wb.coverage(...)`、`wb.snapshot(...)` | 排序相關（IC）、因子間相關、資料覆蓋年份、某日名單 |
| `wb.history()` | 所有查詢紀錄（含是否用到保留集） |
| `wb.for_claude(n=3)` | 最近 n 次結果合成一份，複製到剪貼簿，貼給 Claude |

## 連續性與驚喜 K 棒（2026-12-11 新增）

| 因子 | 意思 |
|---|---|
| `up_days(n=10)` | 近 n 根收漲的根數（連續性） |
| `trend_r2(n=20)` | 近 n 根的直線度 R²（+1＝完美直線上漲） |
| `pullback(n=20, k=10)` | 近 n 根內最深回檔（0＝幾乎沒回檔） |
| `ret_z(n=20)` | 驚喜度＝當日漲幅 ÷ ATR% |
| `bb_pos(n=20, k=2)` | 布林位置（1＝上軌、0＝中線） |

結構要看「前一天以前」，記得加 `.shift(1)`，例如 `wb.f('trend_r2', n=20).shift(1) >= 0.8`。

## 觀察期（2026-12-11 起）

- **股池預設只用奇數代碼**（`wb.universe()` 的 `parity=1`）。要看全部代碼要寫 `parity='all'`，會跳出警告，紀錄裡也會標「用到確認集」。
- 看到值得記的（或確定沒東西的），用 `wb.observe(...)` 記一筆到 `lab/OBSERVATIONS.md`：

```python
wb.observe('強勢股第一次回檔有超額嗎', '待重看',            # 判斷：值得測／雜訊／待重看
           數字='+1.48%（t 4.7）', 定義='前一日距高≤5%、當日落入 5%～15%',
           試了幾種=4, 角度='M-473')                          # 來源自動填最近一次查詢
```

- 記完要提交：請 Claude 幫你提交，或在命令提示字元執行 `git add lab/OBSERVATIONS.md` 再 `git commit -m "觀察 O-xxx"`、`git push`。
- 查以前的觀察與實驗：`python lab/tools/rq.py --series O`、`python lab/tools/rq.py 關鍵字`。

## 和 Claude 一起看結果

- **貼上**：執行 `wb.for_claude()`，到對話裡按貼上。圖片在 `lab\workbench\runs\<那次的資料夾>\圖1.png`，可以直接拖進對話。
- **讓 Claude 直接讀**：在 Claude 桌面程式開對話，從 ＋ 選單「加入資料夾」選 tw-screener。之後 Claude 可以直接讀 `lab/workbench/runs/`，也能自己執行 `wb` 的分析。

## 規則提醒

- 口徑：t 日收盤後的資料 → t+1 開盤進場；隔日漲停鎖死剔除；還原價；興櫃日不算；營收 10 日後才用上個月；集保資料在資料日後第 2 個交易日才用；成本來回 0.77%。
- 每次分析都存在 `lab/workbench/runs/`（已列入 .gitignore，不會上傳）。期間用到 2024-11-25 以後會標「⚠ 用到保留集」，2026-11-14 以後標「前瞻保留集」。
- 工作台裡的查詢都是**未登記的觀察**：看到有趣的現象，記下來，再登記成 M 系列正式測試，才算數。
- `tld` 是近似版 T_ld（ATR 下限用收盤 × 0.5%），和定版策略用的正式 T_ld 可能略有差異。

## 台指期看圖工具（2026-12-29 新增，`lab/workbench/kview/`）

單一 HTML 檔，雙擊就能開、不需網路。多週期同時看（1 分～月）、畫線、指標、重播（遮住後面的K棒）、筆記一鍵複製給 Claude。

- 重新產生：`python lab/workbench/kview/build.py`（需要私人 repo tw-data 的 `staged/TaiwanFuturesTX1min`）→ `lab/cache/kview/台指期看圖.html`。
- **輸出檔含價格資料，只能留在本機，不可放進公開 repo 或公開連結**；repo 只放 `build.py` 與 `template.html`。
- 只放探索段：日盤 2011～2016（日K另附 2007 年起）、全日盤 2017-05-15～2020-12-31。2021 年起不放，`build.py` 的 `LAST` 不可改晚。
- 打開過「全日盤 2017/5～2020」的人，日盤新點子的確認段只剩 2021～2024-11-24。複製出來的筆記第一行會寫有沒有打開過。
- 看圖得到的點子＝觀察，要先登記再測；筆記會標明是「重播中寫的」還是「看得到後面走勢時寫的」，後者較容易是後見之明。
