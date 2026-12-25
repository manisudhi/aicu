# Antigravity handoff | Smart Traffic India Phase 6

**HOLD — files prepared for integration. No learning has started.**
Local working tree `E:\Smart_Traffic_india\phase6_v2\` on 25 December 2026. The code is local and uncommitted. The simulator was being edited concurrently. Use the working tree and the evidence hashes below when reviewing compatibility.

## What to do first

1. Finish the open simulator repairs and the pretraining readiness report. Recheck the current branch against this package before merging. Leave the original checkpoints and the current approval hold alone.
2. Rerun the read-only checks after your last simulator change. Investigate any mismatch, failed vehicle accounting, empty priority coverage, unexpected action, safety event or source change. Keep the actual failing trace.
3. Confirm the exact physics, action mask, active feature semantics, reward weights, validation limits and wall-clock budget with the owner. Obtain the existing Phase 6 release only after the required evidence passes. Do not use a trial run to choose them.
4. After release, start one full run from scratch. Resume only that run. Do not train a second policy, run a pilot, reuse legacy weights or open the final test seeds for tuning.

## What is here

| File | Role |
|---|---|
| `features.py` | Encodes the 40 world-state families, sensor confidence, unknown values, observed intent, mixed road users, side inflows, wave errors, pedestrian crossings and per-ambulance rows. |
| `sim.py` | Uses the existing v2 sensor, world-state, emergency authorization and feasibility functions. Checks executed greens, IDs, pending demand and simulator safety counters. |
| `pool.py` | Isolated CPU libsumo processes. No separate learner per worker. |
| `policy.py` | Shared six-junction graph attention and GRU policy with centralized PopArt critic, GAE and recurrent MAPPO. One CUDA learner. |
| `runner.py` | Full-hour collection, validation, release checks, history, recovery and candidate selection. |
| `live.py` | Inference adapter with checkpoint digest, contract and runtime checks. Backend and viewer integration remain pending. |
| `verify.py`, `__main__.py` | Read-only checks and command-line entry point. Verification is the default. |
| `release.template.json` | Inactive template with empty approval evidence and thresholds. Never treat it as authorization. |

**Action contract.** Preserve 24 output IDs. For this package the environment is explicitly `new_16p` with eligible IDs **8–23 only**, further constrained per junction by the simulator. IDs 0–7 stay disabled, including single-arm “all” phases. They receive no learned action credit. This is a conservative implementation decision pending review. Enabling any of them requires a new audit and consistent changes to training, verification, inference and the signed-off contract. The existing metadata's `comb_24p` label describes the 24-ID inventory and cannot be used to enable those actions.

An empty legal set produces a hold request (`None`) for the environment to manage through its transition logic. No illegal green is substituted by the adapter. Forced and overridden decisions are excluded from policy credit. Pedestrians remain enabled and the SUMO blue-light device stays disabled. An emergency request is a preemption flag, never proof of a clear path.

**Feature contract.** Numeric fields use signed log scaling with presence bits. Categories include an unknown bucket. Every reported ambulance is encoded individually, then pooled by junction with its count. The policy does not retain an independent recurrent memory per ambulance. Identity tracking and handoff state come from the world-state engine. The encoder checks registered IDs and uses selected fields from each family. Verify the field meanings, range limits and causal visibility after any change to the engine. A matching tensor shape alone cannot establish this.

## Reproduce before approval

Run from the project root using the existing virtual environment. These commands do not fit a model. Verification uses temporary demand files, in-memory untrained weights and inference mode. It checks CPU/CUDA agreement, held actions, action masks, actual SUMO steps, recurrent replay, finite loss arithmetic and a memory-only serialization round trip. No optimizer is created.

```powershell
Set-Location -LiteralPath 'E:\Smart_Traffic_india'
.\.venv\Scripts\python.exe -B -m phase6_v2 verify --profile bus_only --dt 1
.\.venv\Scripts\python.exe -B -m phase6_v2 verify --profile bus_only --dt 0.25
.\.venv\Scripts\python.exe -B -m phase6_v2 verify --profile damped_balanced --dt 1
.\.venv\Scripts\python.exe -B -m phase6_v2 verify --profile damped_balanced --dt 0.25
.\.venv\Scripts\python.exe -B -m phase6_v2 verify --profile damped_balanced --dt 1 --full-hour
```

Short cases use `ambulance_frequent` and `ped_school` seed 0 for 150 simulated seconds each, followed by `ped_station` seed 10 for 30 seconds. The full-hour option exercises 3,600 seconds per case. The first two sample legal actions and the third uses greedy inference, all from a fixed untrained initialization. Rerun the long check on the selected profile and timestep. No test here replaces the benchmark matrix.

## Local verification record

**Integration passed. Performance and release remain unapproved.** The long run took 556.8 seconds wall time on this machine with concurrent work. Do not extrapolate it to a completion guarantee for 09:00 IST on 26 December. The frozen station controller severely starved traffic. Reproduce with a corrected deterministic baseline and inspect masks, discharge, pedestrian locks and ambulance blockers before attributing it to any single cause.

| Full-hour case | Vehicles arrived | Active at end | Due but not admitted | Ambulances arrived / due | P95 wait so far (s) | Worst movement wait (s) |
|---|---:|---:|---:|---:|---:|---:|
| ambulance_frequent | 1309 | 1340 | 0 | 115 / 250 | 2190.5 | 2025 |
| ped_school | 805 | 1325 | 0 | 14 / 40 | 2349.7 | 2090 |
| ped_station | 22 | 1976 | 835 | 1 / 67 | 3117.8 | 3580 |

The station case finished with **22 vehicles out of 2,833 due** and **1 ambulance out of 67 due**. The two other cases also had substantial unfinished demand. These are deliberately untrained forward passes for checking data flow. Keep starvation, completion and residual queues visible even when collision counters are zero.

| Profile | Step (s) | Simulated seconds per case | Check | Elapsed (s) | Peak CUDA (MiB) | ID checks | Safety counter sum |
|---|---:|---|---|---:|---:|---:|---:|
| bus_only | 1 | 150 / 150 / 30 | PASS | 4.078 | 38.1 | 3/3 | 0 |
| bus_only | 0.25 | 150 / 150 / 30 | PASS | 4.297 | 38.1 | 3/3 | 0 |
| damped_balanced | 1 | 150 / 150 / 30 | PASS | 3.578 | 38.1 | 3/3 | 0 |
| damped_balanced | 0.25 | 150 / 150 / 30 | PASS | 4.109 | 38.1 | 3/3 | 0 |
| damped_balanced | 1 | 3600 / 3600 / 3600 | PASS | 556.813 | 356.7 | 3/3 | 0 |

The counters include the listed SUMO, pose and pedestrian checks in `sim.py`. Their sum is not a count of unique incidents. See `phase6_v2/verification.json` for scenario-level diagnostics and the exact file hashes. Time and memory are from the inference process, excluding process startup and other workloads. They do not predict the training duration.

- Device: NVIDIA GeForce RTX 4070 Laptop GPU. The encoder produced 5231 local scalars per junction and 273 per ambulance row. All 40 registered families were represented. Maximum initial-frame absolute CPU/GPU differences across these checks were 0.000e+0 for action probabilities and 2.742e-6 for values.
- Separate frozen synthetic checks passed for every singleton action 8–23, an empty legal set, 30 × 8 × 6 recurrent inputs, a 720-step bootstrap, rejection of short or unreconciled episodes, a simulated pedestrian violation and forbidden split requests.
- Zero optimizer updates. No checkpoint was written. Verification ends with an unchanged hold and model tensors. No inference result here estimates the performance of a learned controller.

## Remaining gates

- Reconcile every selected 3,600 s benchmark with cumulative departed and arrived IDs and verify pending, unfinished and dropped demand. Recheck preemption during crossings, rear clearance, blocked turn rows, competing ambulances, handoffs, spillback and recovery. Confirm the selected profile and masks across reset, transitions, fallback and live operation.
- Run the independent five-channel safety harness on matching trajectories, including interpolated frames. This trainer reads SUMO and pedestrian counters. It does **not** measure OBB, GLB vehicle contacts or pedestrian mesh contacts. Connect external geometry validation to each validation cycle or maintain a separate blocking review before accepting any candidate. The original long-run mesh and pedestrian failures cannot be cleared by this package.
- Check the reward and pressure units against corrected baselines. Confirm full-horizon data coverage, graph adjacency, timing, sensor-fault scenarios, no hidden route leakage and actual use of the 40 groups. The trainer inherits simulator behavior and does not add new incident physics or sensor fault generation.
- At launch, measure available GPU and system memory and set a defensible worker count. Six workers is a proposed setting. Verification uses two. No gradient, optimizer, actual recovery, full-training memory, convergence, final evaluation or trained browser control has been tested. Never report the frozen initialization as a trained policy.

## Run contract to review

A training pass visits the 11 declared training scenarios across seeds 0–9 in randomized order. Each rollout is 720 decisions at 5 seconds per decision. Full-hour episodes supersede the older short curriculum for this package. Sequence chunks of 30 decisions are for the recurrent update only. Validation uses all four declared validation families at seed 10 once per pass. Seeds 11–14 remain for separate validation and 15–24 are excluded from training and selection. Preserve the final seeds 20–24 for independent evaluation.

Reward combines departures from the network, local and network stopped delay, pedestrian waiting, oldest movement wait and insertion backlog. Proposed stopped passenger weights are 1.2 per two-wheeler, 2.5 per auto, 2 per car and 40 per bus. Emergency stopped and pending time receives weight 60. These weights are assumptions for review. The runner checks full horizon, admitted ID accounting and exposed safety counters before updating on each batch.

Fill the following targets from reviewed baseline evidence. No target has been invented to pass the deadline.

| Target | Measured over the four validation runs |
|---|---|
| `min_throughput` | Minimum number of arrived vehicles in any run |
| `min_ambulance_fraction` | Minimum arrived / scheduled ambulance fraction, counting unfinished and pending demand |
| `max_movement_wait_s` | Largest observed movement wait |
| `max_ambulance_wait_p95_s` | Largest scenario P95 of stopped plus pending time across due ambulances, censored at the horizon |
| `max_cost` | Mean scenario cost per arrival. Sum passenger stopped seconds, pedestrian waiting seconds, boundary vehicle seconds, 60 times ambulance stopped seconds and 59 extra times ambulance boundary seconds. Divide by at least one arrival. |

Proposed selection requires three consecutive qualifying validation passes with cost spread within 2% of the minimum cost, using a floor of 1 for that minimum. This means at least **330 training episodes plus 12 validation episodes**. The best qualifying checkpoint becomes a candidate for independent testing. A time budget can stop the run incomplete between batches. It cannot certify a model or enforce an exact wall-clock deadline.

## Only after readiness and explicit owner release

1. Freeze the reviewed working tree. Preserve the original report, evidence, hardware and environment versions. Copy `release.template.json` to a separate local `phase6_v2/release.local.json`. Set the approved profile, dt, worker count, seed, cumulative hours and all numerical targets. Preserve the exact eligible IDs. Record the project-relative `readiness_report` path and its SHA-256 in `report_sha256`.
2. Run `.\.venv\Scripts\python.exe -B -m phase6_v2 hashes --profile damped_balanced` with the approved profile substituted. Copy that JSON object into `hashes`. Review any change since verification. A digest detects changed bytes. It cannot interpret whether the report passed.
3. Only if the evidence passes and the owner has approved, record `status=PASS` and `owner_approved=true` in that separate release. Clear `awaiting_phase_1_to_5_approval` in `checkpoints_v2_24p/metadata.json` under that authorization. Leave `training_started=false` for the first launch. The runner sets it. Retain the legacy weight block. No automatic launch is configured.
4. The single authorized launch command is `.\.venv\Scripts\python.exe -B -m phase6_v2 train --release phase6_v2/release.local.json`. Monitor `checkpoints_v2_24p/full_mappo/history.jsonl`. Inspect every failed batch before considering resume. For an approved interrupted run, use `resume` in place of `train`. Only a reviewed increase to the cumulative hours is supported without changing the run contract. Never overwrite the recovery directory or promote `resume.pt` to a final model.

## Live integration after independent evaluation

After the selected model passes independent matched benchmarks and geometry checks, record its SHA-256. In the backend, instantiate `LivePolicy(env, artifact, approved_sha256)` with the matching profile, network, dt, enabled pedestrians, disabled blue-light device, protected mode and allowed IDs. Reset its recurrent state with `reset(env)` after each environment reset. At each 5-second decision, call `decide(env)` exactly once and pass the returned actions and preemption flags together to the same environment step. Use the returned world state for that tick. Avoid a second sensor sampling path. Verify actual lamps, pedestrians, emergency paths and checkpoint identity in the live viewer across reset and rollover. Stop on mismatch. Do not silently substitute a baseline.
