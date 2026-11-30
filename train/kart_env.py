"""Python side of the KartSim environment.

The physics runs in Node (kartai/sim/worker.ts). This module starts worker
processes and talks to them over stdin/stdout:

- WorkerClient: one Node process hosting K environments.
- KartVecEnv:   a Stable-Baselines3 VecEnv over W workers x K envs.
- KartGymEnv:   a single gymnasium.Env (for check_env and evaluation).
"""
from __future__ import annotations

import json
import struct
import subprocess
from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

KARTAI_DIR = Path(__file__).resolve().parents[1]
CLIENT_DIR = KARTAI_DIR.parent / "KartSim" / "client"
WORKER_SCRIPT = KARTAI_DIR / "sim" / "worker.ts"


def worker_command() -> list[str]:
    return [
        "node", "--no-warnings",
        "--import", "./src/physics/node-raw-test-hook.mjs",
        "--import", "tsx",
        str(WORKER_SCRIPT),
    ]


class WorkerError(RuntimeError):
    pass


class WorkerClient:
    """One Node worker process hosting `num_envs` environments."""

    def __init__(self, track: str, num_envs: int, seed: int, config: dict[str, Any] | None = None,
                 kart_id: int | None = None):
        self.proc = subprocess.Popen(
            worker_command(), cwd=CLIENT_DIR,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        request = {"cmd": "init", "track": track, "numEnvs": num_envs, "seed": seed, "config": config or {}}
        if kart_id is not None:
            request["kartId"] = kart_id
        meta = self.call(request)
        self.num_envs: int = meta["numEnvs"]
        self.obs_size: int = meta["obsSize"]
        self.action_dims: list[int] = meta["actionDims"]
        self.track_info: dict[str, Any] = meta["track"]
        self.env_config: dict[str, Any] = meta["config"]
        self.kart_info: dict[str, Any] = meta["kart"]

    # Low-level protocol -------------------------------------------------

    def send(self, request: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(request) + "\n").encode())
        self.proc.stdin.flush()

    def receive(self) -> dict[str, Any]:
        assert self.proc.stdout is not None
        header = self.proc.stdout.read(4)
        if len(header) < 4:
            raise WorkerError(f"Node worker 已結束（exit code {self.proc.poll()}），請看上方的錯誤訊息")
        (length,) = struct.unpack("<I", header)
        meta = json.loads(self.proc.stdout.read(length))
        if not meta.get("ok"):
            raise WorkerError(meta.get("error", "unknown worker error"))
        return meta

    def read_floats(self, count: int) -> np.ndarray:
        assert self.proc.stdout is not None
        data = self.proc.stdout.read(count * 4)
        return np.frombuffer(data, dtype=np.float32).copy()

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        self.send(request)
        return self.receive()

    # Commands -----------------------------------------------------------

    def reset(self, official: Sequence[bool | None] | None = None, trace: bool = False) -> np.ndarray:
        self.send({"cmd": "reset", "official": list(official) if official is not None else None,
                   "trace": trace})
        self.receive()
        return self.read_floats(self.num_envs * self.obs_size).reshape(self.num_envs, self.obs_size)

    def step_send(self, actions: np.ndarray) -> None:
        self.send({"cmd": "step", "actions": actions.astype(int).reshape(-1).tolist()})

    def step_receive(self):
        meta = self.receive()
        obs = self.read_floats(self.num_envs * self.obs_size).reshape(self.num_envs, self.obs_size)
        terminal = self.read_floats(meta["terminal"] * self.obs_size).reshape(-1, self.obs_size)
        return obs, meta, terminal

    def trace(self, env: int = 0, finished: bool = True) -> list[dict[str, Any]] | None:
        """Recorded frames of the last finished episode (or the current one)."""
        return self.call({"cmd": "trace", "env": env, "finished": finished})["trace"]

    def ksv(self, elapsed_ms: int, env: int = 0, player_name: str = "AI") -> bytes:
        """The last finished (traced) episode as a .ksv ghost file KartSim can import."""
        meta = self.call({"cmd": "ksv", "env": env, "elapsedMs": elapsed_ms, "playerName": player_name})
        assert self.proc.stdout is not None
        return self.proc.stdout.read(meta["bytes"])

    def set_config(self, changes: dict[str, Any]) -> dict[str, Any]:
        """Change env settings (reward weights etc.) of every env in this worker, at once."""
        return self.call({"cmd": "set_config", "config": changes})["config"]

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.call({"cmd": "close"})
            except (WorkerError, BrokenPipeError, OSError):
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def make_spaces(obs_size: int, action_dims: Sequence[int]):
    observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_size,), dtype=np.float32)
    action_space = gym.spaces.MultiDiscrete(list(action_dims))
    return observation_space, action_space


class KartVecEnv(VecEnv):
    """W Node workers x K envs, stepped in parallel (all workers compute at once)."""

    def __init__(self, track: str, workers: int, envs_per_worker: int, seed: int = 1,
                 config: dict[str, Any] | None = None, kart_id: int | None = None):
        self.workers = [WorkerClient(track, envs_per_worker, seed * 100 + w, config, kart_id)
                        for w in range(workers)]
        first = self.workers[0]
        self.track_info = first.track_info
        self.env_config = first.env_config
        self.kart_info = first.kart_info
        observation_space, action_space = make_spaces(first.obs_size, first.action_dims)
        super().__init__(workers * envs_per_worker, observation_space, action_space)
        self.k = envs_per_worker
        self._actions: np.ndarray | None = None

    def reset(self) -> np.ndarray:
        return np.concatenate([w.reset() for w in self.workers])

    def step_async(self, actions: np.ndarray) -> None:
        self._actions = np.asarray(actions).reshape(self.num_envs, -1)
        for i, w in enumerate(self.workers):
            w.step_send(self._actions[i * self.k:(i + 1) * self.k])

    def step_wait(self):
        all_obs, rewards, dones, infos = [], [], [], []
        for w in self.workers:
            obs, meta, terminal = w.step_receive()
            t = 0
            for info, done in zip(meta["infos"], meta["dones"]):
                if done:
                    info["terminal_observation"] = terminal[t]
                    info["TimeLimit.truncated"] = bool(info.pop("truncated", False))
                    t += 1
                infos.append(info)
            all_obs.append(obs)
            rewards.extend(meta["rewards"])
            dones.extend(meta["dones"])
        return (np.concatenate(all_obs), np.asarray(rewards, dtype=np.float32),
                np.asarray(dones, dtype=bool), infos)

    def set_config(self, changes: dict[str, Any]) -> None:
        for w in self.workers:
            w.set_config(changes)

    def close(self) -> None:
        for w in self.workers:
            w.close()

    # Required by the VecEnv interface; the workers have no Python-side attributes.
    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * len(self._get_indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError("KartVecEnv 不支援 env_method")

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))

    def seed(self, seed=None):
        return [None] * self.num_envs


class KartGymEnv(gym.Env):
    """One environment in its own worker. `official=True` always starts on the start line."""

    metadata = {"render_modes": []}

    def __init__(self, track: str = "village_I04", seed: int = 1, official: bool | None = None,
                 config: dict[str, Any] | None = None, kart_id: int | None = None):
        self.client = WorkerClient(track, 1, seed, config, kart_id)
        self.official = official
        self.observation_space, self.action_space = make_spaces(
            self.client.obs_size, self.client.action_dims)
        self.track_info = self.client.track_info
        self.record_trace = False

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        official = (options or {}).get("official", self.official)
        obs = self.client.reset([official], trace=self.record_trace)
        return obs[0], {}

    def step(self, action):
        self.client.step_send(np.asarray(action).reshape(1, -1))
        obs, meta, terminal = self.client.step_receive()
        info = meta["infos"][0]
        done = meta["dones"][0]
        if done:
            truncated = bool(info.pop("truncated", False))
            return terminal[0], float(meta["rewards"][0]), not truncated, truncated, info
        return obs[0], float(meta["rewards"][0]), False, False, info

    def close(self) -> None:
        self.client.close()
