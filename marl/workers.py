"""Persistent spawned worker pool for parallel libsumo rollouts."""

from __future__ import annotations

import multiprocessing as mp
import traceback
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

from env.config import JUNCTIONS, NUM_PHASES, OBS_DIM, STATE_DIM, TEST_SEEDS

REWARD_TERM_KEYS: tuple[str, ...] = (
    "delay",
    "ambulance_delay",
    "ambulance_progress",
    "box_block",
    "spillback",
    "backlog",
    "starvation",
    "switch_cost",
)


def _pack_obs(obs_dict: dict[str, np.ndarray]) -> np.ndarray:
    return np.stack([obs_dict[j] for j in JUNCTIONS], axis=0).astype(np.float32)


def _pack_mask(mask_dict: dict[str, list[bool]]) -> np.ndarray:
    return np.array([mask_dict[j] for j in JUNCTIONS], dtype=bool)


def _pack_rewards(r_dict: dict[str, float]) -> np.ndarray:
    return np.array([float(r_dict[j]) for j in JUNCTIONS], dtype=np.float32)


def _mean_reward_terms(reward_terms: dict[str, dict[str, float]]) -> dict[str, float]:
    return {k: float(np.mean([reward_terms[j][k] for j in JUNCTIONS])) for k in REWARD_TERM_KEYS}


def _worker_main(conn: Connection, worker_id: int, default_horizon: int, reward_mode: str, beta: float, sublane: bool | str) -> None:
    """Isolated process owning exactly one libsumo TrafficEnv instance."""
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass

    from backend.scenario_director import ScenarioDirector
    from env.traffic_env import TrafficEnv

    env: TrafficEnv | None = None
    director: ScenarioDirector | None = None
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                scenario = payload["scenario"]
                seed = int(payload["seed"])
                if seed in TEST_SEEDS:
                    raise ValueError(f"Training worker {worker_id} refused test seed {seed}!")
                horizon = int(payload.get("horizon", default_horizon))
                if env is None:
                    env = TrafficEnv(
                        scenario=scenario,
                        seed=seed,
                        gui=False,
                        horizon=horizon,
                        split="train",
                        reward_mode=reward_mode,
                        beta=beta,
                        sublane=sublane,
                    )
                else:
                    env.horizon = horizon
                obs_d, info = env.reset(scenario=scenario, seed=seed)
                director = ScenarioDirector(scenario, seed)
                director.reset(scenario, seed, dynamic_mode=(scenario == "spillback_stress"))
                conn.send(
                    (
                        "ok",
                        (
                            _pack_obs(obs_d),
                            env.global_state().astype(np.float32),
                            _pack_mask(info["action_mask"]),
                        ),
                    )
                )

            elif cmd == "step":
                assert env is not None
                actions_arr = payload["actions"]
                next_ep = payload.get("next_ep")
                actions_dict = {j: int(actions_arr[i]) for i, j in enumerate(JUNCTIONS)}
                if director is not None and director.dynamic_mode:
                    spawns, _, _ = director.plan_step(
                        env.sim_time, len(env._last_vehicles), env._route_table
                    )
                    if director.spillback_stage == "clearing":
                        env.stop_all_spawns()
                    elif spawns and len(env._last_vehicles) < 750:
                        env.apply_spawn_batch(spawns)
                obs_d, rew_d, done, info = env.step(actions_dict)
                rew_arr = _pack_rewards(rew_d)
                term_means = _mean_reward_terms(info["reward_terms"])
                trunc_obs = None
                trunc_state = None
                ep_metrics: dict[str, Any] | None = None

                if done:
                    trunc_obs = _pack_obs(obs_d)
                    trunc_state = env.global_state().astype(np.float32)
                    ep_metrics = env.get_metrics()
                    assert next_ep is not None, "next_ep must be supplied on episode reset"
                    next_seed = int(next_ep["seed"])
                    if next_seed in TEST_SEEDS:
                        raise ValueError(f"Training worker {worker_id} refused test seed {next_seed}!")
                    env.horizon = int(next_ep.get("horizon", default_horizon))
                    obs_d, info = env.reset(scenario=next_ep["scenario"], seed=next_seed)
                    director = ScenarioDirector(next_ep["scenario"], next_seed)
                    director.reset(
                        next_ep["scenario"],
                        next_seed,
                        dynamic_mode=(next_ep["scenario"] == "spillback_stress"),
                    )

                conn.send(
                    (
                        "ok",
                        (
                            _pack_obs(obs_d),
                            env.global_state().astype(np.float32),
                            _pack_mask(info["action_mask"]),
                            rew_arr,
                            bool(done),
                            trunc_obs,
                            trunc_state,
                            term_means,
                            ep_metrics,
                        ),
                    )
                )

            elif cmd == "close":
                break
    except EOFError:
        pass
    except Exception:
        tb = f"[worker {worker_id}] {traceback.format_exc()}"
        try:
            conn.send(("error", tb))
        except Exception:
            pass
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            conn.close()


class VecTrafficEnv:
    """Spawn-based vectorized wrapper over N persistent libsumo TrafficEnv workers."""

    def __init__(
        self,
        num_workers: int,
        horizon: int = 600,
        reward_mode: str = "mixed",
        beta: float = 0.8,
        recv_timeout: float = 120.0,
        sublane: bool | str = False,
    ) -> None:
        self.num_workers = int(num_workers)
        self.horizon = int(horizon)
        self.reward_mode = reward_mode
        self.beta = float(beta)
        self.recv_timeout = float(recv_timeout)
        self.num_agents = len(JUNCTIONS)
        from env.sublane import DIM, GLOBAL
        self.obs_dim = DIM if sublane else OBS_DIM
        self.state_dim = GLOBAL if sublane else STATE_DIM
        if sublane:
            from env.corridor import dimensions
            self.obs_dim,self.state_dim = dimensions(sublane)
        self.num_actions = NUM_PHASES

        ctx = mp.get_context("spawn")
        self._conns: list[Connection] = []
        self._procs: list[mp.Process] = []
        self._closed = False
        try:
            for wid in range(self.num_workers):
                parent_conn, child_conn = ctx.Pipe()
                try:
                    proc = ctx.Process(
                        target=_worker_main,
                        args=(child_conn, wid, self.horizon, self.reward_mode, self.beta, sublane),
                        daemon=True,
                    )
                    proc.start()
                except Exception:
                    parent_conn.close()
                    child_conn.close()
                    raise
                child_conn.close()
                self._conns.append(parent_conn)
                self._procs.append(proc)
        except Exception:
            self.close()
            raise

    def _recv(self, conn: Connection, wid: int) -> Any:
        if not conn.poll(self.recv_timeout):
            raise TimeoutError(f"Worker {wid} timed out after {self.recv_timeout:.1f}s.")
        status, payload = conn.recv()
        if status == "error":
            raise RuntimeError(f"Worker {wid} crashed:\n{payload}")
        return payload

    def reset_all(
        self, episodes: list[dict[str, Any]]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert len(episodes) == self.num_workers
        for conn, ep in zip(self._conns, episodes):
            conn.send(("reset", ep))
        obs_list, state_list, mask_list = [], [], []
        for wid, conn in enumerate(self._conns):
            o, s, m = self._recv(conn, wid)
            obs_list.append(o)
            state_list.append(s)
            mask_list.append(m)
        return (
            np.stack(obs_list, axis=0),
            np.stack(state_list, axis=0),
            np.stack(mask_list, axis=0),
        )

    def step(
        self,
        actions: np.ndarray,
        next_episodes: list[dict[str, Any]],
    ) -> dict[str, Any]:
        for w, conn in enumerate(self._conns):
            conn.send(("step", {"actions": actions[w], "next_ep": next_episodes[w]}))

        obs_list, state_list, mask_list, rew_list = [], [], [], []
        truncs = np.zeros(self.num_workers, dtype=bool)
        trunc_obs = np.zeros((self.num_workers, self.num_agents, self.obs_dim), dtype=np.float32)
        trunc_state = np.zeros((self.num_workers, self.state_dim), dtype=np.float32)
        term_accum = {k: 0.0 for k in REWARD_TERM_KEYS}
        ep_metrics_list: list[dict[str, Any]] = []

        for w, conn in enumerate(self._conns):
            o, s, m, r, done, t_o, t_s, terms, ep_m = self._recv(conn, w)
            obs_list.append(o)
            state_list.append(s)
            mask_list.append(m)
            rew_list.append(r)
            truncs[w] = done
            if done and t_o is not None and t_s is not None:
                trunc_obs[w] = t_o
                trunc_state[w] = t_s
            for k in REWARD_TERM_KEYS:
                term_accum[k] += terms[k]
            if ep_m is not None:
                ep_metrics_list.append(ep_m)

        term_means = {k: v / self.num_workers for k, v in term_accum.items()}
        return {
            "obs": np.stack(obs_list, axis=0),
            "state": np.stack(state_list, axis=0),
            "mask": np.stack(mask_list, axis=0),
            "rewards": np.stack(rew_list, axis=0),
            "truncs": truncs,
            "trunc_obs": trunc_obs,
            "trunc_state": trunc_state,
            "reward_terms": term_means,
            "ep_metrics": ep_metrics_list,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for conn in self._conns:
            try:
                conn.send(("close", None))
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2.0)
