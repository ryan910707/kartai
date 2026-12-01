# kartai：給 Claude Code 的交接說明

這個專案用強化學習（PPO）訓練 KartRider AI，在 KartSim 網頁版的物理引擎上跑（無畫面、加速）。所有成績都是**網頁版模擬成績**，不是真實客戶端成績。預設車子是 **1587 疾影 迅**，第一張地圖是城鎮運河 `village_I04`。

詳細的設計決定和歷史在 `DECISIONS.md`（按編號，最新的在後面），使用方式在 `README.md`。

## 使用者的規則（一定要遵守）

- **開訓練之前要先問**。準備工作可以先做，做完回報，等使用者說「開始」才跑。
- **跑任何重的東西（安裝、長時間計算）前先說明用途**。
- **只在使用者要求時 commit / push**。
- Python 一律用 **Poetry**（`poetry run …`、`poetry install`），不要直接用 pip 或 venv。
- 使用者是 KartRider 老玩家。他說的遊戲技巧是事實，不要另外寫程式去「驗證」：
  - 最佳跑法：除了起跑到第一管之前，全程氮氣覆蓋；有氣就開，↑ 幾乎不放（放開 ↑ 會取消噴射）。
  - 每個彎都甩尾，噴射中也一樣；兩格滿了過彎還是要甩，所以沒有「浪費集氣」懲罰。
  - 直線：兩格都滿就不甩、直接衝；沒滿就斷位存氣（「多甩一顆」，下一個彎用大拖飄）。
  - 好的甩尾是一個彎按一次甩尾、左右鍵調角度、反方向鍵收尾（最佳化）或反方向再按甩尾（反胎）。胎痕越寬越快。
  - 理想起步：起步加速 → 斷位加小噴 → 斷位加小噴 → 第一管直接噴。起步加速現在由程式自動按（`--scripted-start`），AI 從 GO 接手。
  - 手上的氮氣夠開到終點就不用再集氣（`--endgame-no-gauge`）。
  - 二段加速是自動的；充能器先不訓練（環境預設關閉）。
- 暫時不做示範預訓練（BC），使用者想看純 RL 能跑到哪。

## 架構

| 位置 | 內容 |
|---|---|
| `../KartSim/` | 遊戲本體（上游 `kbl13350/KartSim`）。我們的修改在分支 **`kartai-overlay`**，推到使用者的 fork `git@github.com:ryan910707/KartSim.git`（remote `mine`） |
| `../KartSim/client/src/kartai/replay-core.ts` | **步進程式**（按鍵 → 物理幀 → 氮氣 → 變形槽），訓練和遊戲裡的「真實回放」共用。**改步進一定要改這裡**，否則真實回放會跟訓練對不上 |
| `../KartSim/client/src/kartai/true-replay.ts` | 真實回放：在遊戲裡用 AI 按鍵重跑，畫面和遊玩一樣 |
| `sim/` | Node + TypeScript 無畫面環境（`env.ts` 是獎勵、觀測、結束條件），`worker.ts` 一個行程跑多個環境 |
| `train/` | Python：`train.py` PPO 訓練、`evaluate.py`、`kart_env.py`（Python ↔ Node 通訊） |
| `dashboard/` | 控制面板，FastAPI，port 8790 |
| `runs/` | 訓練輸出（不在 git 裡）：`config.json`、`metrics.jsonl`、`best.zip`、`replays/best.ksv` |

重要事實：
- 一個動作 32 ms = 兩個 16 ms 物理幀（2026-11-30 起；舊的回放是 32 ms 一幀）。
- 碰撞箱用規格表的 `footprintExtent0/1`（1587：半寬 0.721、半長 0.969 m）。
- 觀測值 63 維；換觀測值舊模型就不能接著練。
- `npm run replay-check -- <檔案.ksv>` 在 Node 重跑回放、比對訓練時的檢查點，**必須是偏差 0**。
- KartSim 的 `body.right` 指向車子的**左邊**。路線狀態從最後一段、第 0 圈開始，`lap > laps` 才算完賽。
- 正式比賽有 7 秒倒數，GO 在影子時間軸的 7000 ms，GO ±100 ms 內按下或放開 ↑ 會觸發起步加速。

## 常用指令（在 `kartai/` 執行）

```sh
npm test                                   # Node 測試（83 個）
poetry run pytest -q                       # Python 測試
poetry run python dashboard/server.py      # 控制面板 http://127.0.0.1:8790
poetry run python train/train.py --name F3 --hours 0.5 --init-from runs/<上一組>/best.zip --official-start 1 --shaping-anneal 0.5 0.9
npm run replay-check -- ../../kartai/runs/<任務>/replays/best.ksv
```

看回放要 KartSim 的 Docker：`cd ../KartSim && ./docker-start.sh`，打開 http://localhost:8780。最後一行「unbound variable」是腳本印訊息的 bug，容器其實正常。

## 目前進度（2026-12-01）

| 任務 | 設定 | 結果 |
|---|---|---|
| E0 | 舊環境 40 分鐘 | 74.66 s（換新物理後重跑同一模型 72.86 s） |
| F1 | 從 E0 接著練 30 分鐘：撞牆結束、甩尾成本 0.5、胎痕獎勵 2、起步訓練場 20% | **69.61 s**；甩尾亂按和放 ↑ 修好了，但約 23% 的彎不甩、起步加速 0 次 |
| F2 | 從 F1 接著練 30 分鐘：拔掉中途起步、甩尾成本 0.2、胎痕獎勵 5、倒數提早按 ↑ 扣分、小噴 10、直線規則看兩格 | 最佳 69.82 s，**近 30 輪中位數 71.48 s（F1 73.33 s）**；第一管後氮氣覆蓋 89%（F1 81%）、甩尾中重按 1.7 次（F1 6.9）、撞牆 0.4 次；但彎道甩尾率 68%（更低），起步加速仍 0 次：倒數中從 −1.4 秒就按住 ↑ 不放，0.2 m/步的扣分不夠 |
| F5–F6 | 小甩尾懲罰 8、有氣沒噴懲罰、起步訓練場 5 秒、**F6 起預設裝飛行寵物神龍鬥士**（`dragon`，起步加速 +1300）；寵物之後的成績不能和之前比 | F6 最佳 67.06 s，後段中位數 68.70 s |
| F7 | F6 設定 77 分鐘 | 最佳 66.94 s（第 1 輪），之後退步到中位數 70.4 s：刷直線小噴（每場 22 → 55 次）、留著氮氣不噴 |
| F8 | 技巧獎勵全部 0 | 12 分鐘就退步（斷位、集氣消失），**還不能只看前進距離** |
| **F9** | 胎痕寬度獎勵 0、手上有氣不給小噴（`--mini-boost-no-stock-only`）、兩格滿的直線按秒扣胎痕（`--straight-mark-penalty 10`） | **最佳 66.94 s、後段中位數 68.79 s，目前最好**；刷小噴停了，但 90% 的時間仍有胎痕 |
| F10 | F9 ＋沒滿兩格的直線每秒扣 3 m（`--straight-empty-mark-penalty 3`） | 沒效果（胎痕 93%、中位數 69.6 s） |
| F11 / F11b | F9 ＋時速超過 280 每秒 +10 m（`--straight-speed-reward 10`，任何地方都算） | **最佳 66.82 s（目前紀錄）**，學會拖飄過彎超過 280；但越練越差（中位數 68.7 → 70.9 s）：放開 ↑ 中斷氮氣去做小噴（每場 0.8 → 21 次），小噴 +10 − 取消 5 = 淨賺 |
| F12c | F11b ＋小噴 10 → 1、噴氮氣中（或中斷後 0.64 秒內）的小噴不給（`--mini-boost-no-nitro`）、取消氮氣扣 5 → 15 | 最佳 65.94 s；中斷氮氣 0、有胎痕 93% → 64%、直線噴氮氣不甩 49%、超過 280 每場 11 s；但段位都拿去直線衝刺，拖飄變少 |
| F13 | F12c ＋高速拖飄（`--drag-drift-reward 20`：彎道內有胎痕、時速 > 275 連續 0.5 秒後每秒 +20） | 中位數 68.6–68.8 s（F12c 69.3）、斷位 8 → 12；但 275 幾乎碰不到（每場 0.13 s） |
| F14 | F13 ＋拖飄門檻 265；移除直線小甩尾、兩格滿直線胎痕、兩格滿直線開始甩尾、甩尾中同方向重按（有些彎要同方向壓兩次） | 第 15 輪 **65.40 s**；使用者：過彎甩尾變好，但沒氣時不收尾把氣放出來 |
| F15（待跑） | F14 ＋氣卡在甩尾懲罰（`--held-gauge-penalty 10`：沒噴、沒存氣、這顆甩尾已集滿一管時每秒 −10，也不給拖飄獎勵） | 現在的預設就是這組 |

重要發現（2026-12-01）：
- AI 幾乎全程甩尾（胎痕 90%+），噴氮氣時連續不甩最多 0.4 秒，所以從沒開到 280 以上（每場約 1 秒）。使用者實測直線噴氮氣不甩、拖飄過彎都能超過 280。
- 集到的氣（pendingGauge）要等甩尾收尾才會變成 committedGauge、進氮氣格（`drift-gauge.ts` `commitDriftCharge`）。
- 觀測值裡的下一個彎只看到 100 m（時速 280 約 1.3 秒），大彎前提早斷位存氣可能看不到；之後可以改成 300 m 或加下下個彎（後者要從頭練）。
- 網頁版物理的 bug：甩尾後的小噴窗口裡重複按 ↑ 能連續觸發好幾次小噴（真實遊戲一次）。還沒修（步進程式訓練和回放共用），所以小噴獎勵只留 1。
- 氮氣只在 physicsState 0 或 18 時能開；大角度甩尾後有 0.5 秒（狀態 2）按不出來；氮氣是按下那一刻觸發，按住沒用。
- 訓練速度：一輪 53% 收集、37% 更新、9% 正式計時；更新用 4 執行緒（`--update-threads`）；8×8 worker 比 16×4 快；Mac 長時間跑會從約 8,700 步/秒掉到約 6,500。

下一步的想法：
- **（使用者 2026-12-01 提出，之後加）單一甩尾的集氣效率獎勵**：量每段胎痕的集氣量 ÷ 時間（或 ÷ 掉速），效率越好加分越多。量法可沿用 env 的 slide 追蹤（`trackSlide`）和 `sim/scratch/slide.ts`。
- 起步加速完全沒學會（訓練局也是 0%），代表探索不到：倒數時「按住 ↑」的機率接近 100%。需要更強的做法（例如起步訓練場裡隨機在 GO 前後才把 ↑ 交給 AI，讓它體驗到窗口內按下的獎勵）。
- 彎道甩尾率偏低（68–77%）：有些彎用一般轉向過，要找原因（甩尾成本？胎痕獎勵只在甩尾中給？）。
- 技巧獎勵遞減有門檻（連續 5 輪：完賽、第一管後氮氣覆蓋 ≥ 95%、彎道甩尾 ≥ 90%、每彎甩尾 ≤ 2、起步 12 秒不退步）。到目前為止還沒有達標過。
- 可能要做：從 AI 自己跑過的狀態中途起步（還原速度、甩尾、氮氣）。

## Windows 安裝（9700X）

1. 安裝 Git、Git LFS、Node **22.15 以上**（用到 `module.registerHooks`）、Python 3.12、Poetry；看回放才需要 Docker Desktop。
2. 取得程式碼（遊戲資源從上游下載，fork 沒有 LFS 檔案）：
   ```sh
   mkdir kartrider_ai && cd kartrider_ai
   git clone https://github.com/kbl13350/KartSim.git
   cd KartSim && git lfs pull
   git remote add mine git@github.com:ryan910707/KartSim.git
   git fetch mine kartai-overlay && git checkout -b kartai-overlay mine/kartai-overlay
   cd client && npm ci && cd ../..
   git clone git@github.com:ryan910707/kartai.git
   cd kartai && poetry install && npm test && poetry run pytest -q
   ```
   `KartSim` 和 `kartai` 必須在同一層資料夾。
3. 要接著練的模型（例如 `runs/<任務>/best.zip` 和它的 `config.json`）從 Mac 另外複製過來，放在同樣的 `runs/<任務>/` 底下。
4. 9700X 是 8 核 16 執行緒、32 GB，可以用 `--workers 12` 到 `14`。
5. 電源計畫設成不睡眠。`train.py` 在 Windows 上也會要求系統訓練中不要閒置睡眠。
