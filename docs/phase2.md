# Phase 2 experiments

Use the repository Python environment and run from the project root. The training and evaluation commands replace the Phase 2 model and results for the same experiment. The Phase 1 policies and the live demo remain separate.

```powershell
.venv/Scripts/python.exe -m scripts.fit_clearance
.venv/Scripts/python.exe -m scripts.train_phase2 ippo
.venv/Scripts/python.exe -m scripts.train_phase2 ippo_coop
.venv/Scripts/python.exe -m scripts.train_phase2 mappo
.venv/Scripts/python.exe -m unittest scripts.test_phase1 scripts.test_phase2
.venv/Scripts/python.exe -m scripts.phase2
```

To rebuild only the comparison, run `python -m scripts.phase2_report`. It expects the original Phase 1 report, CSV and network. It checks byte hashes, so preserve line endings when transferring the experiment.

## Observation layout

Enable `TrafficEnv(sublane=True)` and use a matching policy in `checkpoints/phase2`. The first 107 entries keep their original meaning. Each N, E, S, W approach adds 22 inputs.

- 0–11 cover the projected vehicle footprint in three distance bands (0–25, 25–75, 75–150 m), each divided into four equal strips from right to left in travel direction. A vehicle can overlap several cells. Width uses the current road segment, including turn pockets. These are approximate rectangular footprints.
- 12–15 give fractions of motorcycles, autos, cars and buses among vehicles in the observed area.
- 16–19 measure motorcycle presence within 12 m, summed slow bus width fraction within 25 m, slow queue tail and queued PCUs. These are proxies for filtering and obstruction. They do not identify individual passing maneuvers.
- 20–21 give clearance estimates divided by 20 for through/left and protected right movements. An empty cohort gets zero. The model uses current features only. For labels the simulator holds green 20 s and tracks vehicles initially below 1 m/s within 25 m until the last one exits the approach. The label is capped at 20 s. This is a conditional estimate under sustained green, not a guarantee of clearing a whole approach.

The centralized state stacks six 195-value observations and 14 directed link occupancies. Reward and emergency scheduler inputs are unchanged. Each training run uses six workers, 64 decisions per rollout, 70 updates, and seed 0. The best validation passenger-delay checkpoint is used. The benchmark is a comparison of trained systems, with one training seed and no separate policy ablation for the predictor.
