# lab/kit：積木式回測引擎與模擬交易執行程式

**一套引擎、一份因子庫、每個策略一份設定檔。** 回測、描述分析、模擬交易都讀同一份設定檔，避免回測和實盤不一致。

| 檔案 | 用途 |
|---|---|
| `data.py` | 因子庫：`FACTORS` 裡每個因子只算一次，快取在 `$LAB_CACHE/kit/`。新因子＝加一個計算函數。 |
| `engine.py` | 通用組合模擬：讀設定檔 → 每期名單 → 補空位 → 移動停損／持有上限 → 大盤縮放。未支援的設定欄位會報錯。 |
| `live.py` | 模擬交易執行程式：每天收盤後跑，產生明天的單、每日報告、帳本、選股監控。 |
| `test_kit.py` | 驗收：`slow_info.json` 逐筆重現 L-158（最大差 0）。 |
| `test_live.py` | 驗收：`live.py` 逐日重播＝引擎結果（最大差 0），並輸出選股監控的歷史基準。 |
| `daily.sh`／`daily.bat` | 每日執行包裝（Mac／Linux、Windows）。 |

策略設定檔放在 `lab/strategies/`（目前：`slow_info.json`）。改策略＝改設定檔；加因子＝在 `data.py` 加一個函數。

## 驗收紀錄

- 2026-11-29：`test_kit.py` 通過（L-158 N10 主 A 與 m1.0，100 路徑平均日報酬最大差 0）；`test_live.py` 通過（4,131 日逐日重播最大差 0）。
- 修正 L-158 原程式「第 120 日停牌不出場」錯誤（`maxhold_rule`，見 registry_L.md L-158 補充）。

## 模擬交易：使用者電腦上的步驟

需要：tw-screener（本 repo）、每天更新的 tw-data 資料夾、Python（與研究相同的套件）。

**第一次**

1. 打開終端機（Windows：命令提示字元），進到 tw-screener 資料夾，`git pull origin research/lab`。
2. 確認 tw-data 已更新到最新交易日。若 tw-data 不在 tw-screener 旁邊的 `tw-data` 資料夾，先設定路徑：
   - Windows：`set TWDATA=D:\你的\tw-data`
   - Mac／Linux：`export TWDATA=/你的/tw-data`
3. 選一個**不在 tw-screener 裡**的帳本資料夾（例如 `C:\tw-sim\slow_info`），用開始日期執行：
   - Windows：`lab\kit\daily.bat C:\tw-sim\slow_info 2026-12-01`
   - Mac／Linux：`bash lab/kit/daily.sh ~/tw-sim/slow_info 2026-12-01`
   - 第一次建面板約需數分鐘。

**之後每個交易日（收盤、tw-data 更新後）**

- Windows：`lab\kit\daily.bat C:\tw-sim\slow_info`
- Mac／Linux：`bash lab/kit/daily.sh ~/tw-sim/slow_info`

**帳本資料夾裡會有**

| 檔案 | 內容 |
|---|---|
| `reports/日期.md` | 每日報告：大盤狀態與多空點、持股與停損價、明天要賣的、明天補空位的候選（依序） |
| `ledger.csv` | 所有模擬成交（日期、買賣、代碼、股數、價格、原因） |
| `daily_return.csv` | 每日報酬 |
| `monitor.csv` | 選股監控：每期名單組、對照組、只用營收、只用散戶減少的報酬與差距 |
| `lists/年-月.csv` | 排序日的完整排序表（全部候選的分數與是否入選） |
| `fills_override.csv`（自己建立，選用） | 實際成交價：欄位 `日期,代碼,買賣,成交價`（買賣填「買」或「賣」）；有填的成交改用實際價，沒填的用開盤價＋滑價模擬 |

**注意**

- 程式每次從開始日重播到最新一天，結果是確定的：同樣的資料跑兩次，答案一樣。
- 股數是模擬值（可有小數，等同零股）；實際下單時取整數或用零股。
- 價格是還原價，以最新一天為基準，所以和當天實際股價一致；舊日期的價格在除權息後會被調整。
- 實盤快取在 `lab/cache/live/`，和研究用的 `lab/cache/` 分開；研究一律仍用 tw-data 標籤。
