"""Fresh Phase 5 training using the original README budget and curriculum."""
import argparse
import torch
from env.config import ROOT
from scripts.train import train

OUT = ROOT / "results/phase5"
CKPT = ROOT / "checkpoints/phase5"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("algo", choices=("ippo", "ippo_coop", "mappo"))
    algo = parser.parse_args().algo
    torch.set_num_threads(1)
    CKPT.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    csv_path = OUT / f"{algo}.csv"
    if csv_path.exists():
        # Keep validation histories from separate experiments distinct.
        from datetime import datetime
        csv_path.rename(OUT / f"{algo}_{datetime.now():%Y%m%d_%H%M%S}.csv")
    from scripts.randomized import prepare
    prepare()
    train(algo=algo, total_steps=26880, num_workers=6, rollout_steps=64,
          horizon=600, val_horizon=600, eval_every=2688, ppo_epochs=4,
          minibatch_size=256, resume=False, seed=0, sublane="randomized",
          best_path=CKPT/f"{algo}_best.pt", resume_path=CKPT/f"{algo}_resume.pt",
          csv_path=csv_path)
