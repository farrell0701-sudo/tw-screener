# lab/kit：積木式回測引擎與模擬交易執行程式

**一套引擎、一份因子庫、每個策略一份設定檔。** 回測、描述分析、模擬交易都讀同一份設定檔，避免回測和實盤不一致。

| 檔案 | 用途 |
|---|---|
| `data.py` | 因子庫：`FACTORS` 裡每個因子只算一次，快取在 `$LAB_CACHE/kit/`。新因子＝加一個計算函數。 |
| `engine.py` | 通用組合模擬（月排序型，`kind` 省略或 `monthly`）：讀設定檔 → 每期名單 → 補空位 → 移動停損／持有上限 → 大盤縮放。未支援的設定欄位會報錯。`make_sim(設定檔)` 依 `kind` 自動選模擬器。 |
| `full.py` | 每月全部換股型（`kind: monthly_full`，X 線）：每月換股日收盤決定名單、隔天開盤調整到 1／max(n,10)，執行＝L-171 E1。回測與模擬交易共用同一個 `Account.step`。 |
| `rank.py` | 每日排名補空位型（`kind: daily_rank`，X1、V4.1）與合併型（`kind: mix`，每月再平衡）。出場規則依 `exits` 列出順序檢查，種類見檔頭說明。 |
| `live.py` | 模擬交易執行程式：每天收盤後跑，產生明天的單、每日報告、帳本、選股監控。 |
| `test_kit.py` | 驗收：`slow_info.json` 逐筆重現 L-158（最大差 0）。 |
| `test_kit_l113.py` | 第二階段驗收：`x1.json`、`v41.json`、`small_combo.json` 逐筆重現 L-113 新基準（含下市 B）。`--quick` 只跑 10 條路徑。 |
| `test_kit_rules.py` | 第三階段驗收：選股條件由設定檔 `signals.rules` 控制，與原程式逐筆一致（含五個規則變體）。 |
| `test_kit_full.py` | 驗收：`x.json`、`x_dh5.json` 逐筆等於研究程式 `L171.XFix`／`L184.XD`（樣本內與保留集設定，最大差 0）。 |
| `test_live_full.py` | 驗收：X 線模擬交易逐日重播＝回測（最大差 0），並與研究程式不略過版本一致。 |
| `test_live.py` | 驗收：`live.py` 逐日重播＝引擎結果（最大差 0），並輸出選股監控的歷史基準。 |
| `daily.sh`／`daily.bat` | 每日執行包裝（Mac／Linux、Windows）。 |

策略設定檔放在 `lab/strategies/`（目前：`slow_info.json`、`x1.json`、`v41.json`、`small_combo.json`、`x.json`（X 原版）、`x_dh5.json`（X ∩ 距 52 週高 ≤ 5%，L-182 主候選））。改策略＝改設定檔；加因子＝在 `data.py` 加一個函數。

## 驗收紀錄

- 2026-12-04：`test_kit_full.py` 通過（X、X ∩ 距高 5%：樣本內與保留集設定，前 5 條路徑日報酬最大差 0）；`test_live_full.py` 通過（逐日重播 5,374 日最大差 0）；用設定檔重跑 L-182 保留集 300 路徑，中位數與 L-182 完全相同（X 45.8%／−28.6%／1.58；主候選 55.5%／−28.6%／1.94）。

- 2026-11-29：`test_kit.py` 通過（L-158 N10 主 A 與 m1.0，100 路徑平均日報酬最大差 0）；`test_live.py` 通過（4,131 日逐日重播最大差 0）。
- 2026-11-29：`test_kit_l113.py` 通過（X1 51,915 筆、V4.1 92,306 筆逐筆相同，平均日報酬最大差 0；對 L-113 結果檔差 < 2e-9；新基準表相同；下市 B 三種折扣也一致）。
- 2026-11-29：`test_kit_rules.py` 通過（第三階段：選股條件在設定檔；預設與五個變體都逐筆一致）。
- 修正 L-158 原程式「第 120 日停牌不出場」錯誤（`maxhold_rule`，見 registry_L.md L-158 補充）。

## 用設定檔跑回測

```python
import sys; sys.path.insert(0, 'lab/kit')
import engine
sim = engine.make_sim('small_combo')   # 或 'x1'、'v41'、'slow_info'
out = sim.run(100)                      # out['paths']：每條路徑日報酬；out['mean']：平均
```

每日排名型的選股條件寫在設定檔 `signals.rules`（開關名稱與 `lab/core/signals.py` 的 RULES 相同，沒寫的用預設，寫錯會報錯）。引擎依規則雜湊建訊號快取（`lab/cache/sig/kit_*`），排名、ATR%、大盤旗標都取自同一份。只支援修正模式（fix）。

常用開關（定版值）：

| 開關 | 意思 | 定版 |
|---|---|---|
| `amt_q` | 可交易池：20 日平均成交額 ≥ 全市場此分位 | 0.20 |
| `pool_q` | 強勢池：T_ld 池內前 10% | 0.90 |
| `x_hot`／`hot_q` | X1 剔過熱（20 日漲幅池內前 20%） | true／0.80 |
| `x_steep`／`steep_up`／`steep_q` | X1 剔最陡（60 日斜率 ≥ 5% 者中前 20%） | true／0.05／0.80 |
| `x_rank` | X1 排序：both＝½T_ld＋½ΔT_ld10 | both |
| `v_ind` | V4.1 產業過濾（產業 T_ld 中位數前 50%） | true |
| `v_ev1`／`v_ev2` | V4.1 事件：布林收斂突破／整理突破 20 日高 | true／true |
| `v_vol`、`v_thrust`、`v_iakf` | V4.1 波動條件、廣度爆發免除、IAKF 風控 | true |
| `v_deep`／`deep_thr` | V4.1 剔深回撤 | true／0.236 |
| `ma` | 大盤均線（X1 閘門、V4.1 空頭模式） | 200 |

下市處理 `delist`：`mode` A（主版本）或 B（跌停鎖死凍結至下市日）、`discount`、`overrides`（主檔缺下市日時暫補的公開日期檔，例 `lab/data/delist_overrides.json`，L-162）。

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

## X 線模擬交易（`x.json`／`x_dh5.json`）

步驟同上，只是多設定一個環境變數 `SPEC`：

- Windows：`set SPEC=x_dh5`，再執行 `lab\kit\daily.bat C:\tw-sim\x_dh5 2026-12-11`（第一次加開始日期）。
- Mac／Linux：`SPEC=x_dh5 bash lab/kit/daily.sh ~/tw-sim/x_dh5 2026-12-11`。
- 第一次的資金用 `--capital`（預設 100 萬）；之後每個交易日不加日期再跑一次。
- 一個帳本只能用一個策略；X 原版與主候選要分開兩個帳本資料夾。

每日報告：
- **換股日**（每月 10 日後第一個交易日收盤後）：列出明天開盤的新名單、每檔目標金額、約股數（以當天收盤估；實際下單請取整數股，可用零股）、要賣出與調整的股票。
- **其他日子**：列出明天要重試的單（前一天買不到的一字漲停、停牌，或賣不掉的一字跌停）與下次換股日。
- **`模擬交易.xlsx`**（每次執行重寫，Excel 開著時無法更新，關掉再跑一次）：
  - 「持股」：代碼、名稱、股數、均價、現價、成本、市值、損益、獲利率、占權益，以及現金、權益合計、總報酬率。
  - 「每日權益」：每天的權益、日報酬、累計報酬、回撤，附累計報酬與回撤折線圖。
  - 「月報酬」：每月報酬與累計報酬，附長條圖。
  - 「交易紀錄」：每筆買賣的日期、股數、成交價、金額；賣出列附已實現損益與報酬率（平均成本法）。
  - 「說明」：各欄計算方式。股數與成交價為未還原的實際數字；市值用還原價計算（除權息後股數會略增，等同股利再投入），所以均價會和券商帳上不同。
- 帳本裡的股數是小數（模擬用）；實際成交若與模擬不同，把實際成交價填進 `fills_override.csv`（欄位：日期、代碼、買賣、成交價）。
