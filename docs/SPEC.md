# PROJECT (PS-03)
Multi-agent RL control of 6 traffic signals in SUMO with Indian mixed, lane-free traffic, compared against baselines and shown live in a Three.js 3D city. SUMO is the only source of physics. The 3D layer only draws.

# TEAM RELAY RULES (STRICT)
- 3 developers, 3 laptops, one repo, one shared account, branch `main` only. No branches, no PRs, no parallel work.
- Order: T1 (P1) -> T2 (P2) -> T3 (P3) -> T4 (P2) -> T5 (P3) -> T6 (P1).
- Do ONLY the turn you are told to do. Stop after its push.
- Never hardcode absolute paths; use pathlib.Path(__file__).resolve().
- Support Windows, Linux and WSL. Python 3.10-3.12, Node 20+. Install SUMO through pinned pip packages (eclipse-sumo, libsumo, traci, sumolib) and auto-detect SUMO_HOME. Fall back to traci if libsumo fails.
- libsumo allows one simulation per process. Use multiprocessing "spawn" and `if __name__ == "__main__"` guards.
- Install dependencies yourself. No TODOs, stubs or fake results. Never report a test as passed unless you ran it.
- If a command fails, fix it. If something cannot be fixed, say so in HANDOFF.md.
- Do not change another person's interface contract. If one has a bug, make the smallest fix and record it.

# FOLDERS
sumo_net/ env/ baselines/ marl/ backend/ frontend/ checkpoints/ results/ scripts/ docs/

# FIXED CONTRACTS
1. Junctions: J1 J2 J3 (north row, west to east), J4 J5 J6 (south row). Neighbor slot order is always [N,E,S,W], zero-padded with a binary mask.
2. Phases (action index): 0 = EW through+left, 1 = NS through+left, 2 = EW protected right, 3 = NS protected right.
3. Env (env/traffic_env.py): TrafficEnv(scenario, seed, gui=False)
   reset() -> (obs, info); step(actions) -> (obs, rewards, done, info)
   obs, actions, rewards are dicts keyed "J1".."J6". info["action_mask"][j] = 4 booleans.
   global_state() -> 1D float array. OBS_DIM and STATE_DIM are exported.
   An optional tick callback fires after EVERY SUMO step, including yellow and all-red.
4. Controller (baselines/base.py): reset(); act(obs, info) -> {junction: phase}. All settings live in env/config.py.
5. WebSocket ws://localhost:8000/ws, server to client:
   {"type":"tick","t":0.0,"controller":"fixed","vehicles":[{"id":"","type":"","x":0,"y":0,"angle":0,"length":0}],"signals":{"J1":{"phase":0,"state":""}},"kpis":{"avg_passenger_wait":0,"ambulance_delay":0,"queue":0,"throughput":0,"backlog":0,"teleports":0}}
   client to server: {"cmd":"set_controller","value":"fixed|actuated|maxpressure|mappo|mappo_preempt"} | {"cmd":"spawn_ambulance"} | {"cmd":"reset","scenario":"","seed":0}
6. Checkpoint checkpoints/mappo_best.pt: dict with actor, obs_norm, obs_dim, config, git_commit.
7. Results CSV (results/eval.csv): controller,scenario,seed,avg_passenger_wait,ambulance_delay,corridor_time,avg_queue,max_queue,throughput,backlog,teleports
