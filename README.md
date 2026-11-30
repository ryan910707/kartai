# kartai：KartSim 卡丁車 AI 訓練

在 [KartSim](../KartSim) 網頁版的物理引擎上，用強化學習（PPO）訓練 AI 跑賽道，並在遊戲畫面裡回放 AI 的跑法和按鍵。

所有成績都是**網頁版模擬成績**，不是真實客戶端成績。預設車子是 **1587 疾影 迅**（`--kart-id` 可以換）。

## 快速開始

```sh
# 控制面板（選圖、開訓練、看曲線、下載回放）
cd kartai
poetry run python dashboard/server.py        # 打開 http://127.0.0.1:8790

# 看回放需要 KartSim 網頁版（Docker）
cd ../KartSim && ./docker-start.sh           # 打開 http://localhost:8780
```

第一次使用前：

```sh
cd KartSim && git lfs pull                   # 遊戲資源，約 3.5 GB
cd client && npm ci                          # KartSim 的 Node 套件（tsx 等）
cd ../../kartai && poetry install            # Python 套件
```

## 資料夾

| 路徑 | 內容 |
|---|---|
| `sim/` | Node + TypeScript。無畫面的訓練環境，直接載入 KartSim 的物理和賽道程式碼 |
| `sim/env.ts` | 環境本體：倒數、起步加速、觀測值、獎勵、結束條件、軌跡紀錄 |
| `sim/worker.ts` | 一個 Node 行程跑多個環境，透過 stdin/stdout 和 Python 溝通 |
| `sim/ksv.ts` | 把一局轉成 KartSim 的 `.ksv` 影子檔，按鍵紀錄寫在檔頭的 description |
| `train/` | Python。`train.py` 訓練、`evaluate.py` 正式計時、`kart_env.py` 連接 Node |
| `dashboard/` | 控制面板（FastAPI + 單一 HTML 頁面） |
| `runs/<任務名>/` | 每個訓練任務的設定、指標、模型、回放 |
| `patches/kartai-overlay.patch` | KartSim 客戶端的修改（AI 按鍵顯示、真實回放、和訓練共用的步進程式 `client/src/kartai/replay-core.ts`），也在 KartSim 的 `kartai-overlay` 分支上 |

## 常用指令（都在 `kartai/` 執行）

```sh
npm test                                     # Node 測試（環境、回放）
poetry run pytest -s                         # Python 測試（橋接、決定性、吞吐量）
npm run scripted                             # 規則型司機跑一場
npm run ksv -- --scripted                    # 規則型司機的一場存成 .ksv
npm run replay-check -- ../../kartai/runs/<任務名>/replays/best.ksv   # 重跑回放，檢查和訓練一模一樣

poetry run python train/train.py --name canal-s1 --hours 1.5
poetry run python train/train.py --name canal-s2 --hours 3 --init-from runs/canal-s1/best.zip
poetry run python train/evaluate.py runs/canal-s1/best.zip --ksv best.ksv
```

技巧學習的參數（說明見 `DECISIONS.md` 第 24–33 條）。**集氣獎勵 30、即時集氣、氮氣獎勵 2、彎道甩尾獎勵 5 和下表標「預設」的都開著**，其他預設關閉：

| 參數 | 作用 |
|---|---|
| `--nitro-reward 2` | 噴射中每秒加 2 公尺（預設；0 關閉） |
| `--gauge-reward 30` + `--gauge-live` | 集滿一管 30 公尺，甩尾當下就給（預設；`--no-gauge-live` 改回結算才給） |
| `--corner-drift-reward 5` | 每個彎第一次甩尾加 5 公尺（預設；0 關閉） |
| `--shaping-anneal 0.5 0.9` | 技巧獎勵最早從訓練時間 50% 開始降，花 40% 的時間降到 0；預設要先通過技巧門檻（連續 5 輪：完賽、第一管後氮氣覆蓋 ≥ 95%、彎道甩尾 ≥ 90%、每彎甩尾 ≤ 2、起步 12 秒不退步），退步會暫停。`--no-anneal-gate` 改回純看時間 |
| `--corner-start 0.5` | 中途起步裡一半從彎前 60 m 起步 |
| `--practice-nitros 2` / `--practice-speed 120` | 中途起步時手上有 2 格氮氣、起步車速 120 km/h |
| `--ent 0.03 --ent-final 0.01` | 探索力度從 0.03 降到 0.01 |
| `--charger` | 打開充能器（預設關閉） |
| `--wall-end 15` | 訓練局撞牆一步掉速 ≥ 15 km/h 就結束（預設；0 關閉，正式計時永遠跑完） |
| `--nitro-cancel-penalty 5` | 噴射中放開 ↑ 每次扣 5 m（預設） |
| `--drift-start-cost 0.2` / `--drift-repress-cost 1` | 每次開始甩尾扣 0.2 m、甩尾中同方向重按甩尾鍵扣 1 m（預設；反方向按算反胎不扣） |
| `--drift-width-reward 5` | 彎道內甩尾每秒加 5 × 胎痕寬度（預設） |
| `--straight-rule-both-slots` | 直線「有存氣」指兩格都滿，一格時直線斷位照給（預設開） |
| `--start-drill 0.2` | 20% 的訓練局是起步訓練場：從起點跑到 GO 後 12 秒（預設） |
| `--first-gauge-reward 20` / `--first-nitro-reward 20` | 第一管、第一次噴氮的獎勵，越早越多，GO 後 12 秒為 0（預設） |
| `--scripted-start` | 倒數由程式操作、每次都有起步加速，AI 從 GO 接手（預設開） |
| `--endgame-no-gauge` | 手上的氮氣夠開到終點時不再給集氣獎勵（預設開） |
| `--corner-lead-in 50` | 彎道從曲率開始前 50 m 就算（預設） |

`npm run corners` 會印出自動標出的彎道，並用規則型司機檢查左右方向。

要停止訓練：在控制面板按「停止」，或在任務資料夾裡建立一個名為 `STOP` 的檔案。

## 每個任務的輸出（`runs/<任務名>/`）

| 檔案 | 內容 |
|---|---|
| `config.json` | 所有設定，包括從哪個模型接著練 |
| `status.json` | 執行狀態：starting / running / finished / stopped / failed |
| `metrics.jsonl` | 每一輪一行：正式計時、最佳、近 10 場中位數、完賽率、撞牆、小噴、起步加速 |
| `best.zip`、`last.zip` | 最快完賽的模型、最新的模型 |
| `replays/best.ksv` | 最佳那一場的影子檔，可以匯入 KartSim |
| `replays/best.json` | 同一場的逐拍軌跡（32 ms 一格） |
| `log.txt` | 訓練輸出（從控制面板啟動時才有） |

## 在遊戲裡看回放

1. 打開 http://localhost:8780 ，登入後進入「單人遊戲 → 計時賽」。
2. 匯入：Mac 沒有觸控，SIM 按鈕預設不顯示。用 Chrome 開發者工具的裝置模擬（`Cmd+Shift+M`）後重新載入，點 **SIM → 影子記錄 → 导入影子(.ksv)**。
3. 「回放」分頁 → 我的回放 → 點卡片。kartai 的回放會先問：
   - **真實回放**：用 AI 的按鍵在遊戲裡重跑，畫面和實際遊玩一樣（儀表板、氮氣格、甩尾特效、鏡頭）。上方可以暫停、調速度，並顯示和訓練是否同步。
   - **影子回放**：原本的 OB 觀看。
   兩種都會在畫面左側顯示 AI 的按鍵與事件（起步加速、小噴、氮氣、甩尾、撞牆）。

需要 KartSim 跑的是 `kartai-overlay` 分支建出來的映像（`./docker-start.sh` 會從目前的原始碼建置）。
