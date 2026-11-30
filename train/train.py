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
    p.add_argument("--gauge-reward", type=float, default=100.0, help="集滿一管算幾公尺（0 = 關）")
    p.add_argument("--mini-boost-reward", type=float, default=0.0)
    p.add_argument("--official-start", type=float, default=0.25, help="從正式起點出發的比例")
    # Skill shaping (M3.6). R1, R2, R5 are on by default (the user's choice, 2026-11-30).
    p.add_argument("--nitro-reward", type=float, default=2.0, help="R1：噴射中每秒加幾公尺（0 = 關）")
    p.add_argument("--gauge-live", action=argparse.BooleanOptionalAction, default=True,
                   help="R2：集氣獎勵連甩尾中未結算的集氣一起算（--no-gauge-live 關閉）")
    p.add_argument("--corner-drift-reward", type=float, default=5.0, help="R5：每個彎第一次甩尾加幾公尺（0 = 關）")
    p.add_argument("--gauge-context", action=argparse.BooleanOptionalAction, default=True,
                   help="直線上手上有存氣時甩尾不給集氣獎勵；彎道和沒存氣的直線（斷位，噴射中也算）照給（--no-gauge-context 關閉）")
    p.add_argument("--straight-drift-penalty", type=float, default=1.0,
                   help="直線上手上有存氣時每開始一次甩尾扣幾公尺（0 = 關）")
    p.add_argument("--charger", action="store_true", help="開啟充能器（預設關閉）")
    # Practice starts (the 1 - official-start share)
    p.add_argument("--corner-start", type=float, default=0.0, help="練習局從彎前起步的比例")
    p.add_argument("--corner-lead", type=float, default=60.0, help="彎前幾公尺起步")
    p.add_argument("--practice-nitros", type=int, default=0, help="練習局開局有幾格氮氣（0–2）")
    p.add_argument("--practice-speed", type=float, default=0.0, help="練習局起步速度 km/h（0 = 靜止）")
    p.add_argument("--shaping-anneal", type=float, nargs=2, default=None, metavar=("START", "END"),
                   help="技巧獎勵（集氣、小噴、氮氣、彎道甩尾）從訓練時間的 START 比例開始線性降到 END 時為 0，"
                        "例如 0.5 0.9；不填就不降")
    # PPO
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent", type=float, default=0.01, help="探索力度（entropy 係數）")
    p.add_argument("--ent-final", type=float, default=None, help="entropy 係數隨訓練時間線性降到這個值（不填就固定）")
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--n-steps", type=int, default=256, help="每個環境每次收集幾步")
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--n-epochs", type=int, default=10)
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
        "charger": args.charger,
        "cornerStartProbability": args.corner_start,
        "cornerLeadMeters": args.corner_lead,
        "practiceNitros": args.practice_nitros,
        "practiceSpeedKmh": args.practice_speed,
    }


# Reward terms that only guide learning; --shaping-anneal scales them down to 0.
SHAPING_KEYS = ("gaugeReward", "miniBoostReward", "nitroReward", "cornerDriftReward")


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


def skill_summary(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Skill metrics pooled over episodes (ratios of sums, so long episodes weigh more)."""
    def total(key: str) -> float:
        return sum(e.get(key, 0) for e in episodes)

    def ratio(a: float, b: float) -> float | None:
        return round(a / b, 4) if b > 0 else None

    n = len(episodes)
    fills = [e["firstFillMs"] for e in episodes if e.get("firstFillMs", -1) >= 0 and e["official"]]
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

    def apply_schedules(self, fraction: float) -> None:
        """Anneal the shaping rewards and the entropy coefficient by the share of run time used."""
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

    def _on_rollout_start(self) -> None:
        # The first call happens before any update; evaluate after every N updates.
        if self.updates == 0 or self.updates % self.args.updates_per_round != 0:
            return
        self.run_round()

    def _on_training_end(self) -> None:
        self.run_round()
        self.metrics.close()

    def run_round(self) -> None:
        self.round += 1
        now = awake_clock()
        steps = self.num_timesteps - self.steps_at_round
        sim_speed = steps / max(1e-6, now - self.time_at_round)

        self.apply_schedules((now - self.started) / max(1e-6, self.deadline - self.started))
        result = run_official_race(self.model, self.eval_env, record_trace=True)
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
            "evalSkill": skill_summary([result]) if "raceTicks" in result else None,
            "shapingScale": round(self.shaping, 3),
            "entCoef": round(float(self.model.ent_coef), 5),
        }
        self.metrics.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.metrics.flush()

        verdict = f"完賽 {time_ms / 1000:.2f}s" if finished else f"未完賽（{result['endReason']}，{result['progress']:.0f} m）"
        best = f"{self.best_ms / 1000:.2f}s" if self.best_ms else "—"
        print(f"[第 {self.round} 輪] {record['elapsedSec'] / 60:5.1f} 分  {self.num_timesteps:>10,} 步  "
              f"{sim_speed:,.0f} 步/秒  正式計時：{verdict}{'  ★ 新紀錄' if improved else ''}  最佳 {best}  "
              f"訓練局數 {len(self.episodes)}{skill_line(record['evalSkill'])}", flush=True)
        self.episodes.clear()
        self.steps_at_round = self.num_timesteps
        self.time_at_round = awake_clock()


def skill_line(skill: dict[str, Any] | None) -> str:
    if not skill:
        return ""
    pct = lambda v: f"{v * 100:.0f}%" if v is not None else "—"
    return (f"  氮氣覆蓋 {pct(skill['nitroUptime'])}（第一管後 {pct(skill['nitroUptimeAfterFirstFill'])}）"
            f"  彎道甩尾 {pct(skill['cornerDriftRate'])}"
            f"  直線有氣甩尾 {skill.get('straightNitroDriftStartsPerEpisode', '—')} 次")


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


def train(args: argparse.Namespace, name: str, run_dir: Path) -> float | None:

    torch.set_num_threads(2)   # leave the cores to the Node workers
    config = env_config(args)
    print(f"啟動 {args.workers} 個 worker × {args.envs_per_worker} 個環境 …", flush=True)
    vec_env = KartVecEnv(args.track, args.workers, args.envs_per_worker, args.seed, config, args.kart_id)
    eval_env = KartGymEnv(args.track, seed=args.seed, official=True, config=config, kart_id=args.kart_id)

    parent: dict[str, Any] | None = None
    best_ms = None
    try:
        ppo_kwargs = dict(
            learning_rate=args.lr, ent_coef=args.ent, gamma=args.gamma, gae_lambda=0.95,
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
