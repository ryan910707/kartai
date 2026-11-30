"""M2 checks for the Python ↔ Node bridge. Run from kartai/: poetry run pytest -s"""
import time

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from evaluate import run_official_race
from kart_env import KartGymEnv, KartVecEnv

TRACK = "village_I04"


class ConstantPolicy:
    """Stands in for a model: always the same action."""

    def __init__(self, action):
        self.action = np.asarray(action)

    def predict(self, obs, deterministic=True):
        return self.action, None


def test_gym_env_passes_sb3_check_env():
    env = KartGymEnv(TRACK, seed=3)
    try:
        check_env(env, warn=True)
    finally:
        env.close()


def test_vec_env_shapes_and_auto_reset():
    # stuckSeconds is tiny so idle karts finish quickly and exercise auto-reset.
    env = KartVecEnv(TRACK, workers=2, envs_per_worker=3, seed=5, config={"stuckSeconds": 0.5})
    try:
        obs = env.reset()
        assert obs.shape == (6, env.observation_space.shape[0])
        idle = np.zeros((6, 4), dtype=int)
        finished = 0
        for _ in range(60):
            obs, rewards, dones, infos = env.step(idle)
            assert obs.shape[0] == 6 and rewards.shape == (6,) and dones.shape == (6,)
            for done, info in zip(dones, infos):
                if done:
                    finished += 1
                    assert info["terminal_observation"].shape == obs.shape[1:]
                    assert info["episode"]["endReason"] == "stuck"
                    assert info["TimeLimit.truncated"] is False
        assert finished >= 6
    finally:
        env.close()


def test_official_race_is_deterministic():
    env = KartGymEnv(TRACK, seed=1, official=True)
    try:
        throttle = ConstantPolicy([0, 1, 0, 0])
        a = run_official_race(throttle, env, record_trace=True)
        b = run_official_race(throttle, env, record_trace=True)
        assert a["endReason"] == b["endReason"]
        assert a["progress"] == b["progress"] and a["l"] == b["l"]
        assert a["trace"] == b["trace"]
        # The trace starts at the countdown (GO at 7000 ms) and ends on the last step.
        assert a["trace"][0]["timeMs"] == 0 and a["trace"][-1]["timeMs"] == a["raceTimeMs"] + 7000
    finally:
        env.close()


def test_vec_env_throughput():
    env = KartVecEnv(TRACK, workers=4, envs_per_worker=8, seed=7)
    try:
        env.reset()
        rng = np.random.default_rng(0)
        steps = 300
        started = time.perf_counter()
        for _ in range(steps):
            env.step(rng.integers(0, [3, 3, 2, 2], size=(env.num_envs, 4)))
        per_sec = steps * env.num_envs / (time.perf_counter() - started)
        print(f"\n4 workers × 8 envs: {per_sec:,.0f} steps/s ({per_sec * 0.032:,.0f}× realtime)")
        assert per_sec > 1000
    finally:
        env.close()


def test_set_config_changes_reward_weights():
    env = KartVecEnv(TRACK, workers=1, envs_per_worker=2, seed=7, config={"nitroReward": 5})
    try:
        assert env.env_config["nitroReward"] == 5
        assert env.env_config["charger"] is False
        env.set_config({"nitroReward": 0.5})
        config = env.workers[0].set_config({})
        assert config["nitroReward"] == 0.5
        with pytest.raises(Exception):
            env.workers[0].set_config({"noSuchSetting": 1})
    finally:
        env.close()


def test_shaping_schedule_and_skill_summary():
    from train import shaping_scale, skill_summary
    assert shaping_scale(None, 0.9) == 1.0
    assert shaping_scale([0.5, 0.9], 0.3) == 1.0
    assert abs(shaping_scale([0.5, 0.9], 0.7) - 0.5) < 1e-9
    assert shaping_scale([0.5, 0.9], 0.95) == 0.0
    episodes = [
        {"official": True, "raceTicks": 100, "nitroTicks": 60, "ticksAfterFirstFill": 80,
         "nitroTicksAfterFirstFill": 60, "firstFillMs": 4000, "cornersPassed": 5, "cornersDrifted": 4,
         "miniBoosts": 2, "driftStarts": 4, "wastedFills": 1, "nitroCancels": 0, "rejectedBoostPresses": 2},
        {"official": False, "raceTicks": 100, "nitroTicks": 20, "ticksAfterFirstFill": 0,
         "nitroTicksAfterFirstFill": 0, "firstFillMs": -1, "cornersPassed": 5, "cornersDrifted": 1,
         "miniBoosts": 0, "driftStarts": 0, "wastedFills": 0, "nitroCancels": 1, "rejectedBoostPresses": 0},
    ]
    s = skill_summary(episodes)
    assert s["nitroUptime"] == 0.4
    assert s["nitroUptimeAfterFirstFill"] == 0.75
    assert s["firstFillSec"] == 4.0
    assert s["cornerDriftRate"] == 0.5
    assert s["miniBoostsPerDrift"] == 0.5
