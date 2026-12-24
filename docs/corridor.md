# PS-03 jury guide

## Three-minute demo

Open [the offline replay](../results/final/walkthrough.html) and press Play or use [the silent video](../results/final/corridor.webm). Both use the actual amb_multi_junction case with seed 0. The opening comparison uses conventional actuated control. The closing numbers come from the separate 20-case unseen suite.

For a live challenge, launch the existing demo with python run_demo.py. Select IPPO Corridor in the 3D city. Live duel opens http://127.0.0.1:8000/compare on the default port. Select a demand scenario and baseline before starting. Dispatching one ambulance sends it west to east. Dispatching two uses matching seeded routes. Each side runs an independent SUMO process. Five-second decisions advance in lockstep. The diagram is schematic. The local server accepts one comparison session at a time.

## What to tell the judges

**What did the AI learn?** The agents learn signal phases from queues, vehicle footprints, traffic mix, discharge forecasts and emergency reservations. A deterministic scheduler and timing masks constrain their choices during training and inference. A separate ridge model predicts clearance under 20 seconds of sustained green for slow vehicles within 25 metres.

**How does the corridor work?** Every five seconds the controller projects routes up to two downstream signals. ETA adds free-flow link times to the registry estimate. The controller subtracts queue clearance and five seconds for transition. At 18 seconds of remaining margin or less it may request an early green for a nonempty queue. It skips exits at or above 85% occupancy. Competing requests use urgency, accumulated wait and shared phase demand. Direct priority wins. Reservations refresh each decision. A pre-clear step counts an instruction, including holding an existing green. It does not prove the queue cleared.

**Does pre-clearing always help?** No. On five peak cases the same Phase 3 MAPPO weights averaged 11.20 seconds of ambulance delay with enforced pre-clearing and 11.91 seconds in advisory mode. On standard traffic those figures were 9.80 and 9.16 seconds. Show both results.

**What did the graph add?** Graph-MAPPO encodes three successive occupancy, phase and elapsed-time observations per neighbor with a GRU. Four attention heads aggregate the directed neighbor messages. This is a one-hop temporal graph actor with a centralized MLP critic. It did not consistently beat simpler agents.

**What are the limits?** Simulated traffic, assumed passenger loads, one training seed per policy and exact route telemetry. Rain represents lower speed and acceleration. Bus disruptions are timed stops. A field pilot would need measured traffic calibration, authenticated dispatch data, independent controller safety validation and fallback testing.

## Reproduction

Run from the repository root with the project Python environment. Preserve Phase 1 and 2 results and the Phase 2 clearance model. Training replaces the corresponding experimental checkpoints. The comparison reads frozen earlier CSVs.

~~~powershell
python -m scripts.train_phase3 ippo
python -m scripts.train_phase3 ippo_coop
python -m scripts.train_phase3 mappo
python -m scripts.train_phase4 mappo
python -m scripts.train_phase5 ippo
python -m scripts.final_suite phase3
python -m scripts.final_suite ablation
python -m scripts.final_suite phase4
python -m scripts.final_suite stress
python -m scripts.final_suite unseen
python -m scripts.final_suite randomized
python -m scripts.final_report
python -m unittest scripts.test_phase1 scripts.test_phase2 scripts.test_corridor
python -m scripts.test_final
python -m scripts.walkthrough
python -m scripts.export_walkthrough
~~~

The video exporter uses Windows Chrome. [Report](../results/final/report.md) and [paired differences](../results/final/paired.csv) use equal episode weights. Differences subtract the reference from the named policy. Negative favors the named policy. Intervals resample matched demand seeds within scenarios 10,000 times and exclude training variability.
