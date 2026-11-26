# MDHAN 台股選股 — 每日自動紙上交易

每個交易日晚上 18:23（台灣時間）GitHub 會自動：

1. 下載上市櫃成交金額前 150 大股票、加權指數、0050 的最新資料
2. 每 7 天重新訓練一次 MDHAN，並在**模型沒看過的最近一年**做回測
3. 選出 Top-5，記錄到 `paper_trading/picks.csv`（不會真的下單）
4. 持有期（5 個交易日）結束後，自動算出實際報酬，和 0050、股票池等權重比較
5. 把結果 commit 回這個 repo

**👉 每天看 [`reports/latest.md`](reports/latest.md) 就好。**

| 檔案 | 內容 |
|---|---|
| `reports/latest.md` | 今日選股 + 紙上交易累積績效 |
| `reports/backtest.md` | 最近一次訓練的測試期回測 |
| `reports/latest_ranking.csv` | 全部股票的分數排名 |
| `paper_trading/picks.csv` | 每天的選股紀錄（`active=True` 才是實際「換股」的那天） |
| `paper_trading/performance.csv` | 每一期的實際報酬 |

## 設定步驟（第一次，約 10 分鐘）

1. 登入 GitHub → 右上角 **+** → **New repository** → 名稱例如 `mdhan-tw` → 選 **Public**（公開 repo 的 Actions 免費無限制；Private 每月有 2000 分鐘免費額度，大約也夠用）→ **Create repository**
2. 在新 repo 頁面點 **uploading an existing file**，把這個資料夾裡的所有檔案拖進去（包括 `.github` 資料夾）→ **Commit changes**
   - ⚠️ 網頁上傳有時會漏掉以 `.` 開頭的資料夾。上傳後確認 repo 裡有 `.github/workflows/daily.yml`；沒有的話，點 **Add file → Create new file**，檔名打 `.github/workflows/daily.yml`，把內容貼上
3. **Settings → Actions → General** → 最下面 **Workflow permissions** 選 **Read and write permissions** → Save
4. **Actions** 分頁 → 左邊選 **MDHAN daily** → **Run workflow**（勾選「強制重新訓練」）→ 第一次跑約 30–60 分鐘
5. 跑完後打開 `reports/latest.md` 看結果。之後每個交易日會自動執行

## 調參數

改 `config.py` 後 commit 即可，例如：

- `HOLD_DAYS`：持有天數
- `TOP_K`：每次選幾檔
- `FEE_DISCOUNT`：你的手續費折數
- `UNIVERSE_SIZE`：股票池大小（越大越慢）

改了模型相關參數後，建議手動 Run workflow 並勾選「強制重新訓練」。

## 怎麼判斷有沒有用

- `backtest.md` 的**測試 IC t 值 > 2**，而且**模型（扣成本）贏過「等權重」和 0050**
- 更重要的是 `latest.md` 的**紙上交易績效**——這是模型上線後才發生的真實資料，不可能作弊。建議至少累積 3 個月（約 12 期）再下結論

## 常見問題

- **假日沒有資料**：會照常執行，但選股不會重複記錄
- **GitHub 寄信說排程被停用**：公開 repo 若 60 天沒有活動，排程會被暫停，到 Actions 頁面按 Enable 即可
- **執行失敗**：Actions 頁面點進紅色 ✗ 的那次，看 log 的錯誤訊息

> 本專案僅供學習研究，不構成投資建議。
