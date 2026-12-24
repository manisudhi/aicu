# AICUXORA — Multi-Agent RL Traffic Signal Control (PS-03)

Multi-agent reinforcement learning (MARL) control of 6 signalized intersections on a 2×3 left-hand SUMO urban grid with Indian mixed, lane-free (`SL2015`) traffic (`two_wheeler`, `auto_rickshaw`, `car`, `bus`, `ambulance`), compared against `Fixed-Time`, `Actuated`, and `Max-Pressure` baselines and streamed live into a Three.js 3D city viewer.

## Corridor experiments and jury demo

[Results](results/final/report.md) · [Three-minute video](results/final/corridor.webm) · [Offline walkthrough](results/final/walkthrough.html) · [Reproduction guide and jury notes](docs/corridor.md)

After launching the demo, select **IPPO Corridor** for live decisions or **Live duel** for independent, synchronized SUMO comparisons. These are optional. Earlier controllers and checkpoints are preserved.

## Setup (Python 3.10–3.12 & Node 20+)

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS / WSL:
source .venv/bin/activate

pip install -r requirements.txt
cd frontend && npm install && cd ..
```

Verify SUMO (`sumo`, `libsumo` / `traci`), Python packages, Node 20+, checkpoints, replay data, and frontend dependencies:

```bash
python run_demo.py --check
```

## One-Command Live 3D Demo

```bash
python run_demo.py
```

- Launches the FastAPI + WebSocket backend (`uvicorn backend.server:app`, default `http://127.0.0.1:8000`) and Vite Three.js frontend (default `http://127.0.0.1:5173`), opens the browser automatically, and stops both cleanly on `Ctrl+C`.
- Defaults to the heavy Indian rush-hour `peak` scenario (`4100 veh/hr`, `120 s` fast warm-up on start/reset) on a curved, staggered 2×3 city network with CC0 GLB vehicles, PBR roads/buildings, HDRI sky lighting, and `MAPPO+Preempt` active.
- Optional flags: `--port <backend_port>`, `--frontend-port <frontend_port>`, `--no-browser`, `--check`.
- In the 3D UI, switch live between `Fixed-Time`, `Actuated`, `Max-Pressure`, `MAPPO`, and `MAPPO+Preempt`, switch scenarios (`peak`, `cars_light`, `mixed`, `rush_asymmetric`, `spillback_stress`, `ambulance_frequent`), trigger `Spawn Ambulance` + `Follow Amb`, or open **Judge Replay** for the synchronized Fixed-Time vs MAPPO side-by-side comparison (`results/replay/comparison.json.gz`).

## Project Structure

- `sumo_net/` — Curved `grid_2x3.net.xml`, `tls_phases.json`, 50 train/test `.rou.xml` demand files (`sumo_net/demand/train/`, `sumo_net/demand/test/`), and `peak` rush-hour `.rou.xml` files (`sumo_net/demand/peak/`)
- `env/` — Multi-agent SUMO environment (`OBS_DIM=107`, `STATE_DIM=656`, safety timing & action masking, unified `MetricsTracker`, reward shaping)
- `baselines/` — Tuned `Fixed-Time`, `Actuated`, `Max-Pressure`, and `PreemptionWrapper` controllers
- `marl/` — Custom PyTorch PPO/MAPPO trainer (`Actor`, `CentralCritic`, `LocalCritic`, `RunningMeanStd`, `VecTrafficEnv`, CPU inference `MARLController`)
- `backend/` — FastAPI + WebSocket simulation server (`server.py`, `sim_process.py`)
- `frontend/` — Vite + Three.js 3D Indian city renderer (`22` CC0 GLBs, `5` PBR texture sets, `1` HDRI in `frontend/public/` — see [docs/ASSETS.md](docs/ASSETS.md)), HUD, rolling KPI chart, and Judge Replay view
- `checkpoints/` — Trained CPU-loadable policy checkpoints (`ippo_best.pt`, `ippo_coop_best.pt`, `mappo_best.pt`)
- `scripts/` — Phase smoke tests (`smoke_phase1.py`–`smoke_phase6.py`), `build_network.py`, `make_demand.py`, `train.py`, `plot_curves.py`, `evaluate_all.py`, `make_report.py`, `record_replay.py`
- `results/` — Held-out evaluation CSV (`eval.csv`), `eval_peak.csv`, summary JSON (`eval_summary.json`), plots (`*.png`), `report.md`, `peak_report.md`, and `replay/`
- `docs/` — [SPEC.md](docs/SPEC.md), [ASSETS.md](docs/ASSETS.md), upgrade screenshots (`docs/screenshots/baseline/`, `stage1/`..`stage7/`)
- `HANDOFF.md` — Turn-by-turn team handoff log and exact verification commands

## Reproducing Training, Evaluation & Smoke Tests

```bash
# Train / re-plot validation learning curves (train split only; test seeds 100..104 never touched)
python scripts/train.py --algo mappo --steps 26880 --workers 6 --rollout-steps 64 --horizon 600 --val-horizon 600 --eval-every 2688 --epochs 4 --minibatch-size 256 --seed 0
python scripts/plot_curves.py

# Multi-ambulance upgrade: regression suite & synchronized v2 evaluation (peak + 6 multi-amb scenarios)
python scripts/make_multi_amb_demand.py
python scripts/test_regression_suite.py
python scripts/evaluate_v2.py --suite all --workers 6

# Full unseen test evaluation (7 controllers x 5 scenarios x 5 test seeds = 175 runs, 1800 s) & report
python scripts/evaluate_all.py --workers 6
python scripts/make_report.py

# Phase smoke tests
python scripts/smoke_phase1.py
python scripts/smoke_phase2.py
python scripts/smoke_phase3.py
python scripts/smoke_phase4.py
python scripts/smoke_phase5.py
python scripts/smoke_phase6.py
```

## Unseen Test Evaluation Summary (175 Runs, 1800 s Horizon)

Evaluated on unseen `split="test"` (`cars_light`, `mixed`, `rush_asymmetric`, `spillback_stress`, `ambulance_frequent`) × seeds `100..104`, `--time-to-teleport -1`, `bluelight` OFF, with zero dropped seeds and unified finished + active + uninserted vehicle accounting. See [results/report.md](results/report.md) for full per-scenario tables, plots, and honest limits.

| Controller | PaxWait (s/pax) | AmbDelay (s/amb) | CorridorTime (s) | AvgQueue (veh) | Throughput (veh) | Backlog (veh) | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Fixed-Time** | 94.20 ± 10.74 | 76.30 ± 12.11 | 153.24 ± 14.09 | 34.51 ± 14.19 | 907.9 ± 306.2 | 0.04 ± 0.20 | 0.00 ± 0.00 |
| **Actuated** | 77.93 ± 4.94 | 65.20 ± 6.66 | 142.72 ± 8.46 | 25.54 ± 9.24 | 918.8 ± 313.5 | 0.04 ± 0.20 | 0.00 ± 0.00 |
| **Max-Pressure** | 91.77 ± 56.24 | 59.94 ± 33.87 | 136.69 ± 31.82 | 46.33 ± 46.27 | 860.0 ± 248.0 | 1.16 ± 3.86 | 0.04 ± 0.20 |
| **IPPO** | **55.35 ± 5.46** | 22.57 ± 6.16 | 100.74 ± 6.65 | **22.40 ± 8.80** | **922.5 ± 315.8** | 0.04 ± 0.20 | 0.04 ± 0.20 |
| **IPPO-coop** | 56.28 ± 4.60 | 25.27 ± 5.38 | 103.43 ± 7.02 | 23.48 ± 9.05 | 921.5 ± 315.9 | 0.04 ± 0.20 | 0.00 ± 0.00 |
| **MAPPO** | 62.04 ± 5.19 | 23.24 ± 5.98 | 101.49 ± 7.09 | 26.28 ± 9.45 | 918.8 ± 315.7 | 0.04 ± 0.20 | 0.04 ± 0.20 |
| **MAPPO+Preempt** | 61.88 ± 6.28 | **11.19 ± 3.00** | **89.65 ± 4.74** | 26.26 ± 10.29 | 917.4 ± 313.4 | 0.04 ± 0.20 | 0.00 ± 0.00 |

*Modeling note*: SUMO vehicle PCU values and passenger weights in `env/config.py` are modeling assumptions, not empirical field measurements.
