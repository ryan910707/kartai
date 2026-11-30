"""Timed evaluation: one official race with the deterministic policy.

The physics is deterministic and the policy picks its most likely action at
every step, so one model always drives the same race. That run is the
model's official (web-sim) time and the source of its replay.

CLI:
    poetry run python train/evaluate.py runs/<name>/best.zip [--out trace.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from kart_env import KartGymEnv


def run_official_race(model, env: KartGymEnv, record_trace: bool = False) -> dict[str, Any]:
    """Drive one race from the start line. Returns the episode summary (and trace)."""
    env.record_trace = record_trace
    obs, _ = env.reset(options={"official": True})
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    episode = dict(info["episode"])
    episode["finished"] = episode.get("endReason") == "finished"
    if record_trace:
        episode["trace"] = env.client.trace(0, finished=True)
    return episode


def main() -> None:
    from stable_baselines3 import PPO

    parser = argparse.ArgumentParser(description="用決定性策略跑一場正式計時")
    parser.add_argument("model", type=Path)
    parser.add_argument("--track", default=None, help="預設讀模型旁邊的 config.json")
    parser.add_argument("--out", type=Path, default=None, help="把逐拍軌跡存成 JSON")
    parser.add_argument("--ksv", type=Path, default=None, help="把這一場存成 KartSim 可以匯入的 .ksv 影子檔")
    args = parser.parse_args()

    config_path = args.model.parent / "config.json"
    run_config = json.loads(config_path.read_text()) if config_path.exists() else {}
    track = args.track or run_config.get("track", "village_I04")
    # The timed race always runs the whole race: no wall ending, no start drills.
    config = {**run_config.get("env", {}), "wallEndSpeedLossKmh": 0, "startDrillProbability": 0}
    env = KartGymEnv(track, seed=1, official=True, config=config,
                     kart_id=run_config.get("kartId", 373 if run_config else None))
    try:
        model = PPO.load(args.model, device="cpu")
        result = run_official_race(model, env, record_trace=args.out is not None or args.ksv is not None)
        if args.ksv:
            if result["finished"]:
                args.ksv.write_bytes(env.client.ksv(result["finishTimeMs"], player_name=f"AI {args.model.parent.name}"))
                print(f"影子檔已存到 {args.ksv}")
            else:
                print("沒有完賽，不產生 .ksv")
    finally:
        env.close()

    trace = result.pop("trace", None)
    if result["finished"]:
        print(f"完賽：{result['finishTimeMs'] / 1000:.2f} s（網頁版成績）")
    else:
        print(f"未完賽：{result['endReason']}，前進 {result['progress']:.1f} m")
    print(json.dumps(result, ensure_ascii=False))
    if args.out and trace is not None:
        args.out.write_text(json.dumps({"track": track, "result": result, "frames": trace}))
        print(f"軌跡已存到 {args.out}（{len(trace)} 拍）")


if __name__ == "__main__":
    main()
