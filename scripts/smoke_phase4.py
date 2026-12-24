"""Phase 4 smoke test: tiny train, save/reload determinism, strict masking, exact resume."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.config import JUNCTIONS, NUM_PHASES, OBS_DIM  # noqa: E402
from marl.model import apply_action_mask, load_policy_checkpoint, select_policy_actions  # noqa: E402
from marl.ppo import PPOTrainer  # noqa: E402
from scripts.train import train  # noqa: E402


def main() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="smoke_phase4_"))
    try:
        best_path = tmp_dir / "mappo_best.pt"
        resume_path = tmp_dir / "mappo_resume.pt"
        csv_path = tmp_dir / "curves.csv"

        print("[TEST 1] Tiny MAPPO run (16 steps, 2 workers) + save checkpoint...")
        res1 = train(
            algo="mappo",
            total_steps=16,
            num_workers=2,
            rollout_steps=8,
            horizon=60,
            val_horizon=60,
            eval_every=16,
            ppo_epochs=2,
            minibatch_size=32,
            resume=False,
            seed=7,
            best_path=best_path,
            resume_path=resume_path,
            csv_path=csv_path,
            val_scenarios=("cars_light",),
            val_seeds=(4,),
        )
        assert best_path.exists(), "Best checkpoint was not saved."
        assert resume_path.exists(), "Resume checkpoint was not saved."
        assert res1["env_steps"] == 16, f"Expected 16 steps, got {res1['env_steps']}"

        print("[TEST 2] Default torch.load() reload + deterministic action repeatability...")
        raw = torch.load(best_path, map_location="cpu")  # default weights_only=True in torch 2.x
        for key in ("actor", "obs_norm", "obs_dim", "config", "git_commit"):
            assert key in raw, f"Checkpoint missing required contract key '{key}'"
        assert raw["obs_dim"] == OBS_DIM

        actor1, norm1, _ = load_policy_checkpoint(best_path, device="cpu")
        actor2, norm2, _ = load_policy_checkpoint(best_path, device="cpu")

        rng = np.random.default_rng(42)
        obs_dict = {j: rng.uniform(0.0, 1.0, size=(OBS_DIM,)).astype(np.float32) for j in JUNCTIONS}
        masks = {j: [True, True, False, True] for j in JUNCTIONS}
        a1 = select_policy_actions(actor1, norm1, obs_dict, masks, deterministic=True)
        a2 = select_policy_actions(actor2, norm2, obs_dict, masks, deterministic=True)
        assert a1 == a2, f"Deterministic reload mismatch: {a1} vs {a2}"
        print(f"  [OK] Reloaded cleanly with default torch.load(); deterministic actions={a1}")

        print("[TEST 3] Masked actions are NEVER chosen (100 random masks)...")
        for _ in range(100):
            o = {j: rng.normal(0.0, 2.0, size=(OBS_DIM,)).astype(np.float32) for j in JUNCTIONS}
            m = {}
            for j in JUNCTIONS:
                allowed = int(rng.integers(0, NUM_PHASES))
                mask = [bool(rng.random() < 0.4) for _ in range(NUM_PHASES)]
                mask[allowed] = True
                m[j] = mask
            acts_det = select_policy_actions(actor1, norm1, o, m, deterministic=True)
            acts_sto = select_policy_actions(actor1, norm1, o, m, deterministic=False)
            for j in JUNCTIONS:
                assert m[j][acts_det[j]], f"Deterministic chose masked action {acts_det[j]} for mask {m[j]}"
                assert m[j][acts_sto[j]], f"Stochastic chose masked action {acts_sto[j]} for mask {m[j]}"
        print("  [OK] 0 masked actions selected across 100 random masks (det & stochastic).")

        print("[TEST 4] Resume continues strictly from saved step count (16 -> 32)...")
        res2 = train(
            algo="mappo",
            total_steps=32,
            num_workers=2,
            rollout_steps=8,
            horizon=60,
            val_horizon=60,
            eval_every=16,
            ppo_epochs=2,
            minibatch_size=32,
            resume=True,
            seed=7,
            best_path=best_path,
            resume_path=resume_path,
            csv_path=csv_path,
            val_scenarios=("cars_light",),
            val_seeds=(4,),
        )
        assert res2["env_steps"] == 32, f"Expected 32 steps after resume, got {res2['env_steps']}"
        print("  [OK] Resume continued cleanly from step 16 to step 32.")

        print("[TEST 5] Guard checks: all-false mask, algo mismatch resume, ablation routing...")
        try:
            apply_action_mask(torch.zeros((1, NUM_PHASES)), torch.zeros((1, NUM_PHASES), dtype=torch.bool))
            raise AssertionError("Expected ValueError for all-false mask")
        except ValueError:
            pass

        ippo_t = PPOTrainer(algo="ippo")
        ippo_coop_t = PPOTrainer(algo="ippo_coop")
        mappo_t = PPOTrainer(algo="mappo")
        assert ippo_t.reward_mode == "local" and not ippo_t.is_central_critic
        assert ippo_coop_t.reward_mode == "mixed" and not ippo_coop_t.is_central_critic
        assert mappo_t.reward_mode == "mixed" and mappo_t.is_central_critic

        bad_ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        try:
            ippo_t.load_resume_state(bad_ckpt)
            raise AssertionError("Expected ValueError for algo mismatch on resume")
        except ValueError:
            pass
        print("  [OK] All safety guards and ablation routes verified.")

        print("\nPhase 4 smoke test PASSED.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
