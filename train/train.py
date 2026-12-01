"""Train a KartSim driver with PPO (Stable-Baselines3).

Each "round" is a few PPO updates followed by one timed official race with
the deterministic policy. A model is saved as best.zip only when that race
finishes every lap faster than any earlier round, and its replay trace is
saved next to it. Times are web-sim times, not real-client times.

Examples (from kartai/):
    # Step 1: learn from scratch
    poetry run python train/train.py --name canal-s1 --hours 1
    # Step 2: continue from the best model of step 1
    poetry run python train/train.py --name canal-s2 --hours 4 --init-from runs/canal-s1/best.zip

Write a file named STOP into the run folder to end training cleanly.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from evaluate import run_official_race
from kart_env import KARTAI_DIR, KartGymEnv, KartVecEnv

RUNS_DIR = KARTAI_DIR / "runs"


def awake_clock() -> float:
    """Seconds of time the computer was awake. On macOS time.monotonic() stops while
    the machine sleeps (for example with the lid closed), so `--hours` counts real
    training time, and a run paused by sleep simply continues after waking."""
    return time.monotonic()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="用 PPO 訓練 KartSim 的 AI 司機")
    p.add_argument("--track", default="village_I04")
    p.add_argument("--name", default=None, help="任務名稱（資料夾名）；預設用時間")
    p.add_argument("--hours", type=float, default=1.0, help="訓練多久（小時）")
    p.add_argument("--timesteps", type=int, default=None, help="最多幾步（不填就只看時間）")
    p.add_argument("--init-from", type=Path, default=None, help="從這個模型 .zip 接著練")
    p.add_argument("--kart-id", type=int, default=1587, help="車子編號（預設 1587 疾影 迅）")
    p.add_argument("--note", default="")
    # Reward and episode settings (passed to the Node environment)
    p.add_argument("--wall-penalty", type=float, default=0.4)
    p.add_argument("--gauge-reward", type=float, default=30.0,
                   help="集滿一管算幾公尺（0 = 關；2026-11-30 起 100 → 30；F4 試過 5，氮氣覆蓋掉到 75%，F5 改回 30）")
    p.add_argument("--mini-boost-reward", type=float, default=1.0,
                   help="每次小噴加幾公尺（F12 起 10 → 1：甩尾後的窗口裡重複按 ↑ 能連續觸發小噴，AI 拿來刷分；保留一點點）")
    p.add_argument("--mini-boost-first-gauge-only", action=argparse.BooleanOptionalAction, default=False,
                   help="小噴獎勵只在第一管之前給（F5 起預設全程都給，獎勵斷位 + 小噴；兩格滿的直線和終盤不給）")
    p.add_argument("--mini-boost-no-stock-only", action=argparse.BooleanOptionalAction, default=True,
                   help="小噴獎勵只在手上沒有氮氣時給：有氣就該噴，不該留著換小噴（F9 起；F7 留氣刷小噴）")
    p.add_argument("--straight-mark-penalty", type=float, default=0.0,
                   help="兩格都滿（或終盤）的直線上，每秒有胎痕扣幾公尺（0 = 關；F9–F13 用 10，F14 起 0）")
    p.add_argument("--straight-empty-mark-penalty", type=float, default=0.0,
                   help="沒滿兩格的直線上，每秒有胎痕扣幾公尺（0 = 關）：集氣好的斷位抵得過，拖很久集不到氣的不划算")
    p.add_argument("--straight-speed-reward", type=float, default=10.0,
                   help="時速超過 --straight-fast-kmh 時每秒加幾公尺，彎道也算（拖飄過彎也會超過）（0 = 關；F11 起 10）")
    p.add_argument("--straight-fast-kmh", type=float, default=280.0, help="直線高速獎勵的門檻時速")
    p.add_argument("--mini-boost-no-nitro", action=argparse.BooleanOptionalAction, default=True,
                   help="噴氮氣中、或剛取消氮氣後 0.64 秒內的小噴不給獎勵（F12 起；F11b 每場放 ↑ 中斷氮氣 21 次去做小噴）")
    p.add_argument("--drag-drift-reward", type=float, default=20.0,
                   help="拖飄：彎道內有胎痕、時速超過 --drag-drift-kmh 連續 --drag-drift-min-s 秒之後，每秒加幾公尺（0 = 關；F13 起 20）")
    p.add_argument("--drag-drift-kmh", type=float, default=265.0, help="高速拖飄的門檻時速（F13 用 275 幾乎碰不到，F14 起 265）")
    p.add_argument("--drag-drift-min-s", type=float, default=0.5)
    p.add_argument("--drag-drift-one-press", action=argparse.BooleanOptionalAction, default=True,
                   help="拖飄途中再按甩尾鍵就重新計時：拖飄要用方向鍵延長，重按甩尾只會變慢（F18 起）")
    p.add_argument("--slide-press-limit", type=int, default=2,
                   help="一段胎痕（開始到結束，不分彎道直線）最多按幾次甩尾鍵：入彎＋反胎出彎（雙甩＋反胎只有 U 彎才有，F18 起）")
    p.add_argument("--slide-extra-press-penalty", type=float, default=5.0,
                   help="一段胎痕超過 --slide-press-limit 之後，每多按一次甩尾扣幾公尺（0 = 關；F18 起 5）")
    p.add_argument("--held-gauge-penalty", type=float, default=10.0,
                   help="沒在噴、手上沒氣，這顆甩尾卻已經集滿一管（要收尾才會變成氮氣），每秒扣幾公尺，這段時間也不給拖飄獎勵（F15 起）")
    p.add_argument("--small-drift-penalty", type=float, default=0.0,
                   help="直線上一段胎痕結束時集氣不到 0.15 管（小甩尾），扣幾公尺（0 = 關；F6–F13 用 8，F14 起 0）")
    p.add_argument("--idle-nitro-penalty", type=float, default=10.0,
                   help="手上有氮氣、沒在噴、而且當下按得出來（不在大甩尾後 0.5 秒的鎖定窗口），每秒扣幾公尺（F6 起）")
    p.add_argument("--flying-pet", default="dragon",
                   help="飛寵資料夾名稱（預設 dragon：起步加速最強一級 1300/1300、沒有其他能力）；空字串 = 不帶飛寵")
    p.add_argument("--straight-drift-cost", type=float, default=0.0,
                   help="在沒滿兩格的直線上每開始一次甩尾扣幾公尺：甩尾要集到夠多的氣才划算（集氣 30 時至少 0.1 管），"
                        "擦一下的小甩尾就虧（0 = 關）")
    p.add_argument("--wall-end", type=float, default=15.0,
                   help="訓練局撞牆一步掉速 ≥ 幾 km/h 就結束這一局（0 = 關；正式計時永遠跑完）")
    p.add_argument("--nitro-cancel-penalty", type=float, default=15.0,
                   help="噴射中放開 ↑ 取消噴射，每次扣幾公尺（F12 起 5 → 15）")
    # Drift quality
    p.add_argument("--drift-start-cost", type=float, default=0.0, help="每開始一次甩尾扣幾公尺（0.5 → 0.2，F6 起 0：小甩尾改由 --small-drift-penalty 處理）")
    p.add_argument("--drift-repress-cost", type=float, default=0.0,
                   help="甩尾中同方向重按甩尾鍵，每次扣幾公尺（F14 起 1 → 0：有些彎要同方向壓兩次甩尾，使用者 2026-12-01）")
    p.add_argument("--drift-width-reward", type=float, default=0.0,
                   help="彎道內甩尾每秒加幾公尺 × 胎痕寬度（cos 側滑角）；F9 起 5 → 0：按甩尾秒數給分，F7 因此 93% 的時間都在甩")
    # Start drill and start rewards
    p.add_argument("--start-drill", type=float, default=0.2, help="訓練局裡起步訓練場的比例")
    p.add_argument("--start-drill-seconds", type=float, default=5.0, help="起步訓練場在 GO 後幾秒結束，也是「起步 N 秒」距離指標的秒數（F6 起 12 → 5）")
    p.add_argument("--first-gauge-reward", type=float, default=40.0,
                   help="第一管集滿加幾公尺，越早越多，GO 後 --first-gauge-horizon 秒才集滿就是 0（F4 起 20 → 40）")
    p.add_argument("--first-nitro-reward", type=float, default=20.0,
                   help="第一次噴出氮氣加幾公尺，越早越多，GO 後 --first-gauge-horizon 秒才噴就是 0")
    p.add_argument("--first-gauge-horizon", type=float, default=6.0,
                   help="第一管、第一次噴氮氣的獎勵在 GO 後幾秒降到 0（F4 起 12 → 6，鼓勵起步加速期間就甩尾存氣）")
    p.add_argument("--corner-lead-in", type=float, default=50.0,
                   help="彎道從曲率開始前幾公尺就算（甩尾率、彎道獎勵、直線規則；2026-12-01 起 10 → 50）")
    p.add_argument("--corner-lead-out", type=float, default=50.0,
                   help="出彎緩衝：曲率結束後幾公尺內獎勵仍算彎道（拖飄、小甩尾、兩格滿集氣）；統計指標不用（F17 起 0 → 50）")
    p.add_argument("--official-start", type=float, default=0.25, help="從正式起點出發的比例")
    # Skill shaping (M3.6). R1, R2, R5 are on by default (the user's choice, 2026-11-30).
    p.add_argument("--nitro-reward", type=float, default=2.0, help="R1：噴射中每秒加幾公尺（0 = 關）")
    p.add_argument("--gauge-live", action=argparse.BooleanOptionalAction, default=True,
                   help="R2：集氣獎勵連甩尾中未結算的集氣一起算（--no-gauge-live 關閉）")
    p.add_argument("--corner-drift-reward", type=float, default=0.0,
                   help="R5：每個彎第一次甩尾加幾公尺（0 = 關；F6 起 5 → 0，避免進彎前先點一個小甩尾領分）")
    p.add_argument("--gauge-context", action=argparse.BooleanOptionalAction, default=True,
                   help="直線上手上有存氣時甩尾不給集氣獎勵；彎道和沒存氣的直線（斷位，噴射中也算）照給（--no-gauge-context 關閉）")
    p.add_argument("--straight-drift-penalty", type=float, default=0.0,
                   help="直線上手上有存氣時每開始一次甩尾扣幾公尺（0 = 關；F13 以前用 1，F14 起 0）")
    p.add_argument("--straight-rule-both-slots", action=argparse.BooleanOptionalAction, default=True,
                   help="直線規則的「有存氣」指兩格都滿；只有一格時直線斷位照給（多甩一顆）。--no-straight-rule-both-slots 改回一格就算")
    p.add_argument("--scripted-start", action=argparse.BooleanOptionalAction, default=True,
                   help="倒數由程式操作：GO 前 72 ms 按下 ↑，每次都有起步加速，AI 從 GO 接手（--no-scripted-start 讓 AI 自己按）")
    p.add_argument("--endgame-no-gauge", action=argparse.BooleanOptionalAction, default=True,
                   help="手上的氮氣已經夠開到終點時，不再給集氣獎勵，直線甩尾照「兩格滿」扣分")
    p.add_argument("--charger", action="store_true", help="開啟充能器（預設關閉）")
    # Practice starts (the 1 - official-start share)
    p.add_argument("--corner-start", type=float, default=0.0, help="練習局從彎前起步的比例")
    p.add_argument("--corner-lead", type=float, default=60.0, help="彎前幾公尺起步")
    p.add_argument("--practice-nitros", type=int, default=0, help="練習局開局有幾格氮氣（0–2）")
    p.add_argument("--practice-speed", type=float, default=0.0, help="練習局起步速度 km/h（0 = 靜止）")
    p.add_argument("--shaping-anneal", type=float, nargs=2, default=None, metavar=("START", "END"),
                   help="技巧獎勵最早從訓練時間的 START 比例開始降，花 END − START 的時間降到 0，例如 0.5 0.9；"
                        "不填就不降。預設要先通過技巧門檻（--anneal-gate）才開始降")
    p.add_argument("--anneal-gate", action=argparse.BooleanOptionalAction, default=True,
                   help="技巧都達標（連續 --gate-rounds 輪）才開始遞減，遞減中技巧退步就暫停（--no-anneal-gate 純看時間）")
    p.add_argument("--gate-rounds", type=int, default=5, help="連續幾輪達標才開始遞減")
    p.add_argument("--gate-nitro", type=float, default=0.95, help="門檻：第一管後氮氣覆蓋率")
    p.add_argument("--gate-corner", type=float, default=0.9, help="門檻：彎道甩尾率")
    p.add_argument("--gate-drifts-per-corner", type=float, default=2.0, help="門檻：每彎甩尾次數最多幾次")
    p.add_argument("--gate-start-progress", type=float, default=0.95,
                   help="門檻：起步 N 秒（--start-drill-seconds）距離至少是目前最好的幾倍")
    p.add_argument("--gate-start-boost", action="store_true", help="門檻也要求按出起步加速（預設不要求）")
    # PPO
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent", type=float, default=0.01, help="探索力度（entropy 係數）")
    p.add_argument("--ent-final", type=float, default=None, help="entropy 係數隨訓練時間線性降到這個值（不填就固定）")
    p.add_argument("--gamma", type=float, default=0.995, help="未來獎勵的折扣（約看 6 秒；F4 試過 0.997）")
    p.add_argument("--gae-lambda", type=float, default=0.95, help="GAE λ（越大越看實際結果、越少靠價值網路猜；F4 試過 0.98）")
    p.add_argument("--n-steps", type=int, default=256, help="每個環境每次收集幾步")
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--update-threads", type=int, default=4,
                   help="PPO 更新時 PyTorch 用幾個執行緒（更新時 worker 都在等，可以多用；收集資料時固定 2 個）")
    p.add_argument("--seed", type=int, default=1)
    # Parallelism
    p.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 2)))
    p.add_argument("--envs-per-worker", type=int, default=8)
    p.add_argument("--updates-per-round", type=int, default=4, help="每幾次 PPO 更新做一次正式計時")
    return p.parse_args(argv)


def env_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "wallPenalty": args.wall_penalty,
        "gaugeReward": args.gauge_reward,
        "miniBoostReward": args.mini_boost_reward,
        "officialStartProbability": args.official_start,
        "nitroReward": args.nitro_reward,
        "gaugeRewardLive": args.gauge_live,
        "cornerDriftReward": args.corner_drift_reward,
        "gaugeRewardContext": args.gauge_context,
        "straightDriftPenalty": args.straight_drift_penalty,
        "straightRuleBothSlots": args.straight_rule_both_slots,
        "scriptedStart": args.scripted_start,
        "endgameNoGauge": args.endgame_no_gauge,
        "charger": args.charger,
        "cornerStartProbability": args.corner_start,
        "cornerLeadMeters": args.corner_lead,
        "practiceNitros": args.practice_nitros,
        "practiceSpeedKmh": args.practice_speed,
        "miniBoostFirstGaugeOnly": args.mini_boost_first_gauge_only,
        "miniBoostNoStockOnly": args.mini_boost_no_stock_only,
        "miniBoostNoNitro": args.mini_boost_no_nitro,
        "straightMarkPenalty": args.straight_mark_penalty,
        "straightEmptyMarkPenalty": args.straight_empty_mark_penalty,
        "straightSpeedReward": args.straight_speed_reward,
        "straightFastKmh": args.straight_fast_kmh,
        "dragDriftReward": args.drag_drift_reward,
        "dragDriftKmh": args.drag_drift_kmh,
        "dragDriftMinS": args.drag_drift_min_s,
        "dragDriftOnePress": args.drag_drift_one_press,
        "slidePressLimit": args.slide_press_limit,
        "slideExtraPressPenalty": args.slide_extra_press_penalty,
        "straightDriftStartCost": args.straight_drift_cost,
        "smallSlidePenalty": args.small_drift_penalty,
        "idleNitroPenalty": args.idle_nitro_penalty,
        "heldGaugePenalty": args.held_gauge_penalty,
        "flyingPet": args.flying_pet,
        "wallEndSpeedLossKmh": args.wall_end,
        "nitroCancelPenalty": args.nitro_cancel_penalty,
        "driftStartCost": args.drift_start_cost,
        "driftRepressCost": args.drift_repress_cost,
        "driftWidthReward": args.drift_width_reward,
        "startDrillProbability": args.start_drill,
        "startDrillSeconds": args.start_drill_seconds,
        "firstGaugeReward": args.first_gauge_reward,
        "firstGaugeHorizonS": args.first_gauge_horizon,
        "firstNitroReward": args.first_nitro_reward,
        "cornerLeadInMeters": args.corner_lead_in,
        "cornerLeadOutMeters": args.corner_lead_out,
    }


def eval_config(config: dict[str, Any]) -> dict[str, Any]:
    """The timed race always runs the whole race: no wall ending, no start drills."""
    return {**config, "wallEndSpeedLossKmh": 0, "startDrillProbability": 0}


# Reward terms that only guide learning; --shaping-anneal scales them down to 0.
# PyTorch threads while the workers step (the update uses --update-threads).
ROLLOUT_THREADS = 2

SHAPING_KEYS = ("gaugeReward", "miniBoostReward", "nitroReward", "cornerDriftReward",
                "nitroCancelPenalty", "driftStartCost", "driftRepressCost", "driftWidthReward",
                "firstGaugeReward", "firstNitroReward", "straightDriftStartCost", "smallSlidePenalty",
                "idleNitroPenalty", "straightMarkPenalty", "straightEmptyMarkPenalty",
                "straightSpeedReward", "dragDriftReward", "heldGaugePenalty", "slideExtraPressPenalty")


def shaping_scale(anneal: list[float] | None, fraction: float) -> float:
    """1 before START, 0 after END, linear in between (fraction = share of the run's time used)."""
    if not anneal:
        return 1.0
    start, end = anneal
    if fraction <= start:
        return 1.0
    if fraction >= end or end <= start:
        return 0.0
    return (end - fraction) / (end - start)


class AnnealGate:
    """Decides when the skill rewards may be lowered: only once the timed race
    shows the skills for `rounds` rounds in a row. While lowering, a round that
    falls clearly below the thresholds pauses it (the scale stays put)."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.state = "waiting"           # waiting → annealing (⇄ paused) → done
        self.streak = 0
        self.progress = 0.0              # share of the lowering done, 0..1
        self.best_start_progress: float | None = None
        self.checks: dict[str, bool] = {}

    def check(self, result: dict[str, Any], skill: dict[str, Any] | None, slack: float = 0.0) -> dict[str, bool]:
        a = self.args
        skill = skill or {}
        start = result.get("startProgress", -1)
        start_ok = start >= 0 and (self.best_start_progress is None or
                                   start >= (a.gate_start_progress - slack) * self.best_start_progress)
        checks = {
            "finished": bool(result.get("finished")),
            "nitro": (skill.get("nitroUptimeAfterFirstFill") or 0) >= a.gate_nitro - slack,
            "corner": (skill.get("cornerDriftRate") or 0) >= a.gate_corner - slack,
            "driftsPerCorner": (skill.get("driftsPerCorner") if skill.get("driftsPerCorner") is not None
                                else 99) <= a.gate_drifts_per_corner + slack * 10,
            "start": start_ok,
        }
        if a.gate_start_boost:
            checks["startBoost"] = bool(result.get("startBoost"))
        return checks

    def update(self, result: dict[str, Any], skill: dict[str, Any] | None, fraction: float, step: float) -> float:
        """One round: `fraction` = share of run time used, `step` = share used since the last round."""
        a = self.args
        start = result.get("startProgress", -1)
        self.checks = self.check(result, skill)
        if start >= 0:
            self.best_start_progress = max(self.best_start_progress or 0.0, start)
        if self.state == "waiting":
            self.streak = self.streak + 1 if all(self.checks.values()) else 0
            if self.streak >= a.gate_rounds and fraction >= a.shaping_anneal[0]:
                self.state = "annealing"
        elif self.state in ("annealing", "paused"):
            # Pause on a clear drop (5 points of slack), resume when back.
            healthy = all(self.check(result, skill, slack=0.05).values())
            self.state = "annealing" if healthy else "paused"
            if healthy:
                length = max(1e-6, a.shaping_anneal[1] - a.shaping_anneal[0])
                self.progress = min(1.0, self.progress + step / length)
                if self.progress >= 1.0:
                    self.state = "done"
        return 1.0 - self.progress

    def summary(self) -> dict[str, Any]:
        return {"state": self.state, "streak": self.streak, "progress": round(self.progress, 3),
                "checks": self.checks}


def skill_summary(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Skill metrics pooled over episodes (ratios of sums, so long episodes weigh more)."""
    def total(key: str) -> float:
        return sum(e.get(key, 0) for e in episodes)

    def ratio(a: float, b: float) -> float | None:
        return round(a / b, 4) if b > 0 else None

    n = len(episodes)
    from_start = [e for e in episodes if e["official"] or e.get("drill")]
    fills = [e["firstFillMs"] for e in from_start if e.get("firstFillMs", -1) >= 0]
    nitros = [e["firstNitroMs"] for e in from_start if e.get("firstNitroMs", -1) >= 0]
    start_progress = [e["startProgress"] for e in from_start if e.get("startProgress", -1) >= 0]
    median = lambda values, scale=1.0: round(statistics.median(values) / scale, 2) if values else None
    return {
        "nitroUptime": ratio(total("nitroTicks"), total("raceTicks")),
        "nitroUptimeAfterFirstFill": ratio(total("nitroTicksAfterFirstFill"), total("ticksAfterFirstFill")),
        "firstFillSec": round(statistics.median(fills) / 1000, 2) if fills else None,
        "cornerDriftRate": ratio(total("cornersDrifted"), total("cornersPassed")),
        "miniBoostsPerDrift": ratio(total("miniBoosts"), total("driftStarts")),
        "wastedFillsPerEpisode": round(total("wastedFills") / n, 3) if n else None,
        "nitroCancelsPerEpisode": round(total("nitroCancels") / n, 3) if n else None,
        "rejectedBoostPressesPerEpisode": round(total("rejectedBoostPresses") / n, 3) if n else None,
        "cornerDriftStartsPerEpisode": round(total("cornerDriftStarts") / n, 2) if n else None,
        "straightNitroDriftStartsPerEpisode": round(total("straightNitroDriftStarts") / n, 2) if n else None,
        "straightEmptyDriftStartsPerEpisode": round(total("straightEmptyDriftStarts") / n, 2) if n else None,
        # Drift quality
        "markWidth": ratio(total("driftWidthSum"), total("driftTicks")),
        "driftsPerCorner": ratio(total("cornerDriftStarts"), total("cornersPassed")),
        "driftSec": ratio(total("driftTicks") * 0.032, total("slides")),
        "driftRepressesPerEpisode": round(total("driftRepresses") / n, 2) if n else None,
        "slidesPerEpisode": round(total("slides") / n, 2) if n else None,
        "smallSlidesPerEpisode": round(total("smallSlides") / n, 2) if n else None,
        "straightSmallSlidesPerEpisode": round(total("straightSmallSlides") / n, 2) if n else None,
        "bigStraightSlidesPerEpisode": round(total("bigStraightSlides") / n, 2) if n else None,
        "straightSlideGaugePerEpisode": round(total("straightSlideGauge") / n, 2) if n else None,
        "straightMiniBoostsPerEpisode": round(total("straightMiniBoosts") / n, 2) if n else None,
        "markShare": ratio(total("driftTicks"), total("raceTicks")),
        "straightMarkSecPerEpisode": round(total("straightMarkTicks") * 0.032 / n, 2) if n else None,
        "straightNitroMarkSecPerEpisode": round(total("straightNitroMarkTicks") * 0.032 / n, 2) if n else None,
        "straightCleanBoostShare": ratio(total("straightCleanBoostTicks"), total("straightNitroBoostTicks")),
        "straightFastSecPerEpisode": round(total("straightFastTicks") * 0.032 / n, 2) if n else None,
        "heldGaugeSecPerEpisode": round(total("heldGaugeTicks") * 0.032 / n, 2) if n else None,
        "dragDriftSecPerEpisode": round(total("dragDriftTicks") * 0.032 / n, 2) if n else None,
        "dragDriftsPerEpisode": round(total("dragDrifts") / n, 2) if n else None,
        "slideExtraPressesPerEpisode": round(total("slideExtraPresses") / n, 2) if n else None,
        "straightCleanBoostKmh": ratio(total("straightCleanBoostSpeedSum"), total("straightCleanBoostTicks")),
        "idleNitroSecPerEpisode": round(total("idleNitroTicks") * 0.032 / n, 2) if n else None,
        "idleNitroFireableSecPerEpisode": round(total("idleNitroFireableTicks") * 0.032 / n, 2) if n else None,
        "finishStock": median([e["finishStock"] for e in episodes if e.get("finishStock", -1) >= 0]),
        "last500Sec": median([e["last500Ms"] for e in episodes if e.get("last500Ms", -1) >= 0], 1000),
        "driftEnds": {k: round(total(f"driftEnd{v}") / n, 2) if n else None
                      for k, v in (("counterSteer", "CounterSteer"), ("counterDrift", "CounterDrift"),
                                   ("release", "Release"), ("wall", "Wall"))},
        "cornerSpeedKept": ratio(total("cornerSpeedKeptSum"), total("cornersPassed")),
        # The start
        "startBoostRate": ratio(sum(e.get("startBoost", 0) for e in from_start), len(from_start)),
        "firstNitroSec": median(nitros, 1000),
        "startProgressM": median(start_progress),
    }


class RoundCallback(BaseCallback):
    """Collects episode stats, runs the timed race each round, keeps the best model."""

    def __init__(self, args: argparse.Namespace, run_dir: Path, eval_env: KartGymEnv,
                 best_ms: float | None):
        super().__init__()
        self.args = args
        self.run_dir = run_dir
        self.eval_env = eval_env
        self.started = awake_clock()
        self.deadline = self.started + args.hours * 3600
        self.best_ms = best_ms
        self.recent_eval_ms: deque[float] = deque(maxlen=10)
        self.round = 0
        self.updates = 0
        self.episodes: list[dict[str, Any]] = []
        self.steps_at_round = 0
        self.time_at_round = self.started
        self.metrics = (run_dir / "metrics.jsonl").open("a", encoding="utf-8")
        (run_dir / "replays").mkdir(exist_ok=True)
        self.base_config = env_config(args)
        self.shaping = 1.0
        self.gate = AnnealGate(args) if args.shaping_anneal and args.anneal_gate else None
        self.last_fraction = 0.0
        # Wall-clock split of each round (awake seconds): collecting steps, PPO updates, the timed race.
        self.timing = {"rolloutSec": 0.0, "updateSec": 0.0}
        self.mark: tuple[str, float] | None = None

    def _lap(self, phase: str | None) -> None:
        """Close the running phase (if any) and start `phase` (None = none, e.g. the timed race)."""
        now = awake_clock()
        if self.mark is not None:
            self.timing[self.mark[0]] += now - self.mark[1]
        self.mark = (phase, now) if phase else None

    def apply_schedules(self, fraction: float, result: dict[str, Any] | None = None,
                        skill: dict[str, Any] | None = None) -> None:
        """Anneal the shaping rewards (by the skill gate, or by time) and the entropy coefficient."""
        step = max(0.0, fraction - self.last_fraction)
        self.last_fraction = fraction
        if self.gate is not None:
            scale = self.gate.update(result, skill, fraction, step) if result is not None else self.shaping
        else:
            scale = shaping_scale(self.args.shaping_anneal, fraction)
        if scale != self.shaping:
            self.shaping = scale
            changes = {k: self.base_config[k] * scale for k in SHAPING_KEYS}
            env = self.training_env
            while not hasattr(env, "set_config") and hasattr(env, "venv"):
                env = env.venv          # unwrap SB3 VecEnv wrappers, if any
            env.set_config(changes)
        if self.args.ent_final is not None:
            f = min(1.0, max(0.0, fraction))
            self.model.ent_coef = self.args.ent + (self.args.ent_final - self.args.ent) * f

    def _on_training_start(self) -> None:
        # A continued model keeps its step count; measure speed from here.
        self.steps_at_round = self.num_timesteps
        self.time_at_round = awake_clock()

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode" in info:
                self.episodes.append(info["episode"])
        return not self._should_stop()

    def _should_stop(self) -> bool:
        return awake_clock() >= self.deadline or (self.run_dir / "STOP").exists()

    def _on_rollout_end(self) -> None:
        self.updates += 1
        self._lap("updateSec")
        # The workers wait during the update: let PyTorch use more cores (speed only, same algorithm).
        torch.set_num_threads(self.args.update_threads)

    def _on_rollout_start(self) -> None:
        # The first call happens before any update; evaluate after every N updates.
        if not (self.updates == 0 or self.updates % self.args.updates_per_round != 0):
            self._lap(None)
            self.run_round()
        self._lap("rolloutSec")
        torch.set_num_threads(ROLLOUT_THREADS)

    def _on_training_end(self) -> None:
        self.run_round()
        self.metrics.close()

    def run_round(self) -> None:
        self.round += 1
        now = awake_clock()
        steps = self.num_timesteps - self.steps_at_round
        sim_speed = steps / max(1e-6, now - self.time_at_round)

        eval_started = awake_clock()
        result = run_official_race(self.model, self.eval_env, record_trace=True)
        eval_skill = skill_summary([result]) if "raceTicks" in result else None
        self.apply_schedules((now - self.started) / max(1e-6, self.deadline - self.started), result, eval_skill)
        trace = result.pop("trace", None)
        finished = result["finished"]
        time_ms = result["finishTimeMs"] if finished else None
        improved = finished and (self.best_ms is None or time_ms < self.best_ms)
        if finished:
            self.recent_eval_ms.append(time_ms)
        if improved:
            self.best_ms = time_ms
            self.model.save(self.run_dir / "best.zip")
            replay = {"track": self.args.track, "round": self.round, "timesteps": self.num_timesteps,
                      "result": result, "frames": trace}
            (self.run_dir / "replays" / "best.json").write_text(json.dumps(replay))
            (self.run_dir / "replays" / f"best-{time_ms}.json").write_text(json.dumps(replay))
            # The same race as a ghost file KartSim can import and replay.
            ksv = self.eval_env.client.ksv(time_ms, player_name=f"AI {self.run_dir.name}")
            (self.run_dir / "replays" / "best.ksv").write_bytes(ksv)
            (self.run_dir / "replays" / f"best-{time_ms}.ksv").write_bytes(ksv)
        self.model.save(self.run_dir / "last.zip")

        official = [e for e in self.episodes if e["official"]]
        record = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "elapsedSec": round(now - self.started, 1),
            "round": self.round,
            "timesteps": self.num_timesteps,
            "simStepsPerSec": round(sim_speed),
            "simSpeedX": round(sim_speed * 0.032, 1),
            "timing": {**{k: round(v, 2) for k, v in self.timing.items()},
                       "evalSec": round(awake_clock() - eval_started, 2)},
            "eval": result,
            "improved": improved,
            "bestMs": self.best_ms,
            "median10Ms": statistics.median(self.recent_eval_ms) if self.recent_eval_ms else None,
            "train": {
                "episodes": len(self.episodes),
                "meanReturn": statistics.fmean(e["r"] for e in self.episodes) if self.episodes else None,
                "meanProgress": statistics.fmean(e["progress"] for e in self.episodes) if self.episodes else None,
                "officialEpisodes": len(official),
                "officialFinishRate": (sum(e["endReason"] == "finished" for e in official) / len(official))
                if official else None,
                "endReasons": {r: sum(e["endReason"] == r for e in self.episodes)
                               for r in sorted({e["endReason"] for e in self.episodes})},
                "wallHitsPerEpisode": statistics.fmean(e["wallHits"] for e in self.episodes) if self.episodes else None,
                "miniBoostsPerEpisode": statistics.fmean(e["miniBoosts"] for e in self.episodes) if self.episodes else None,
                "driftsPerEpisode": statistics.fmean(e["driftStarts"] for e in self.episodes) if self.episodes else None,
                "gaugeFillsPerEpisode": statistics.fmean(e["gaugeFills"] for e in self.episodes) if self.episodes else None,
                "nitrosPerEpisode": statistics.fmean(e["boostUses"] for e in self.episodes) if self.episodes else None,
                **skill_summary(self.episodes),
            },
            "evalSkill": eval_skill,
            "shapingScale": round(self.shaping, 3),
            "annealGate": self.gate.summary() if self.gate else None,
            "entCoef": round(float(self.model.ent_coef), 5),
        }
        self.metrics.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.timing = {k: 0.0 for k in self.timing}
        self.metrics.flush()

        verdict = f"完賽 {time_ms / 1000:.2f}s" if finished else f"未完賽（{result['endReason']}，{result['progress']:.0f} m）"
        best = f"{self.best_ms / 1000:.2f}s" if self.best_ms else "—"
        print(f"[第 {self.round} 輪] {record['elapsedSec'] / 60:5.1f} 分  {self.num_timesteps:>10,} 步  "
              f"{sim_speed:,.0f} 步/秒  正式計時：{verdict}{'  ★ 新紀錄' if improved else ''}  最佳 {best}  "
              f"訓練局數 {len(self.episodes)}{skill_line(record['evalSkill'], self.args.start_drill_seconds)}{gate_line(self.gate, self.shaping)}",
              flush=True)
        self.episodes.clear()
        self.steps_at_round = self.num_timesteps
        self.time_at_round = awake_clock()


def skill_line(skill: dict[str, Any] | None, start_seconds: float = 5.0) -> str:
    if not skill:
        return ""
    pct = lambda v: f"{v * 100:.0f}%" if v is not None else "—"
    return (f"  氮氣覆蓋 {pct(skill['nitroUptime'])}（第一管後 {pct(skill['nitroUptimeAfterFirstFill'])}）"
            f"  彎道甩尾 {pct(skill['cornerDriftRate'])}"
            f"  直線有氣甩尾 {skill.get('straightNitroDriftStartsPerEpisode', '—')} 次"
            f"  胎痕寬度 {pct(skill.get('markWidth'))}  每彎甩尾 {skill.get('driftsPerCorner', '—')}"
            f"  小甩尾 {skill.get('smallSlidesPerEpisode', '—')}/{skill.get('slidesPerEpisode', '—')}"
            f"（直線 {skill.get('straightSmallSlidesPerEpisode', '—')}）"
            f"  斷位 {skill.get('bigStraightSlidesPerEpisode', '—')}"
            f"  有氣沒噴 {skill.get('idleNitroSecPerEpisode', '—')} s（可噴 {skill.get('idleNitroFireableSecPerEpisode', '—')} s）"
            f"  斷位小噴 {skill.get('straightMiniBoostsPerEpisode', '—')}"
            f"  有胎痕 {pct(skill.get('markShare'))}  直線胎痕 {skill.get('straightMarkSecPerEpisode', '—')} s"
            f"（兩格滿 {skill.get('straightNitroMarkSecPerEpisode', '—')} s）"
            f"  直線噴射不甩 {pct(skill.get('straightCleanBoostShare'))}"
            f"  超過 280 {skill.get('straightFastSecPerEpisode', '—')} s"
            f"  高速拖飄 {skill.get('dragDriftsPerEpisode', '—')} 段 {skill.get('dragDriftSecPerEpisode', '—')} s"
            f"  氣卡在甩尾 {skill.get('heldGaugeSecPerEpisode', '—')} s"
            f"  一段胎痕多按甩尾 {skill.get('slideExtraPressesPerEpisode', '—')}"
            f"  起步 {start_seconds:g} 秒 {skill.get('startProgressM', '—')} m")


GATE_TEXT = {"waiting": "技巧未達標，遞減未開始", "annealing": "遞減中", "paused": "技巧退步，遞減暫停",
             "done": "遞減完成"}
CHECK_TEXT = {"finished": "完賽", "nitro": "氮氣覆蓋", "corner": "彎道甩尾", "driftsPerCorner": "每彎甩尾",
              "start": "起步距離", "startBoost": "起步加速"}


def gate_line(gate: AnnealGate | None, scale: float) -> str:
    if gate is None:
        return ""
    missing = [CHECK_TEXT[k] for k, ok in gate.checks.items() if not ok]
    detail = f"（未達：{'、'.join(missing)}）" if missing and gate.state != "done" else ""
    streak = f"，連續 {gate.streak} 輪達標" if gate.state == "waiting" and gate.streak else ""
    return f"  技巧獎勵 {scale * 100:.0f}%：{GATE_TEXT[gate.state]}{streak}{detail}"


def write_status(run_dir: Path, state: str, **extra: Any) -> None:
    """runs/<name>/status.json, read by the dashboard: starting / running / finished / stopped / failed."""
    path = run_dir / "status.json"
    status = json.loads(path.read_text()) if path.exists() else {}
    status.update(state=state, updated=datetime.now().isoformat(timespec="seconds"), pid=os.getpid(), **extra)
    path.write_text(json.dumps(status, ensure_ascii=False))


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    name = args.name or datetime.now().strftime(f"{args.track}-%Y%m%d-%H%M%S")
    run_dir = RUNS_DIR / name
    if (run_dir / "config.json").exists():
        sys.exit(f"{run_dir} 已經有訓練紀錄。請換一個任務名稱，避免覆蓋舊的模型和紀錄。")
    run_dir.mkdir(parents=True, exist_ok=True)
    write_status(run_dir, "starting", started=datetime.now().isoformat(timespec="seconds"))
    try:
        best = train(args, name, run_dir)
    except BaseException as error:
        write_status(run_dir, "failed", error=f"{type(error).__name__}: {error}",
                     ended=datetime.now().isoformat(timespec="seconds"))
        raise
    state = "stopped" if (run_dir / "STOP").exists() else "finished"
    write_status(run_dir, state, bestMs=best, ended=datetime.now().isoformat(timespec="seconds"))


def keep_awake() -> None:
    """Windows: keep the PC from idle-sleeping while this process trains (the Mac uses caffeinate)."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def train(args: argparse.Namespace, name: str, run_dir: Path) -> float | None:
    keep_awake()

    torch.set_num_threads(ROLLOUT_THREADS)   # leave the cores to the Node workers
    config = env_config(args)
    print(f"啟動 {args.workers} 個 worker × {args.envs_per_worker} 個環境 …", flush=True)
    vec_env = KartVecEnv(args.track, args.workers, args.envs_per_worker, args.seed, config, args.kart_id)
    eval_env = KartGymEnv(args.track, seed=args.seed, official=True, config=eval_config(config), kart_id=args.kart_id)

    parent: dict[str, Any] | None = None
    best_ms = None
    try:
        ppo_kwargs = dict(
            learning_rate=args.lr, ent_coef=args.ent, gamma=args.gamma, gae_lambda=args.gae_lambda,
            n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs,
            seed=args.seed, device="cpu", verbose=0,
        )
        if args.init_from:
            model = PPO.load(args.init_from, env=vec_env, device="cpu",
                             custom_objects={k: v for k, v in ppo_kwargs.items() if k not in ("seed", "device", "verbose")})
            parent_config = args.init_from.parent / "config.json"
            parent = {"model": str(args.init_from),
                      "config": json.loads(parent_config.read_text()) if parent_config.exists() else None}
        else:
            model = PPO("MlpPolicy", vec_env, policy_kwargs={"net_arch": [256, 256]}, **ppo_kwargs)

        run_config = {
            "name": name, "track": args.track, "trackInfo": vec_env.track_info,
            "kartId": args.kart_id, "kart": vec_env.kart_info,
            "created": datetime.now().isoformat(timespec="seconds"),
            "note": args.note, "parent": parent,
            "env": config, "envResolved": vec_env.env_config,
            "ppo": {k: v for k, v in ppo_kwargs.items() if k not in ("device", "verbose")},
            "hours": args.hours, "timesteps": args.timesteps,
            "workers": args.workers, "envsPerWorker": args.envs_per_worker,
            "updatesPerRound": args.updates_per_round,
            "actionSpace": [3, 3, 2, 2], "obsSize": vec_env.observation_space.shape[0],
        }
        (run_dir / "config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2))
        print(f"任務 {name}：{args.track}，{args.hours} 小時，"
              f"{'接著練 ' + str(args.init_from) if args.init_from else '從零開始'}", flush=True)

        write_status(run_dir, "running")
        callback = RoundCallback(args, run_dir, eval_env, best_ms)
        model.learn(total_timesteps=args.timesteps or 10**12, callback=callback,
                    reset_num_timesteps=args.init_from is None)
        best = callback.best_ms
        print(f"結束。最佳：{best / 1000:.2f}s（網頁版成績）" if best else "結束。還沒有完賽紀錄。", flush=True)
        return best
    finally:
        vec_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
