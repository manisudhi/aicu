# Smart Traffic India v2 — Training & Model Architecture Design

*Strictly separate from `docs/requirements_and_state_register_v2.md`.*

## 1. Scratch-Training Isolation Contract (`checkpoints_v2_24p/`)

- Checkpoint directory: `checkpoints_v2_24p/`
- Metadata & version lock: `checkpoints_v2_24p/metadata.json` (`obs_schema_version = "obs_schema_v2"`, `action_space = "comb_24p"`, `n_actions = 24`, `pretrained_init = null`)
- Strictly NO loading of legacy `checkpoints/` 8-state weights or legacy running normalization buffers.

## 2. Planned Architecture (Pending Approval for Phase 6)

- **Multi-Agent Paradigm:** MAPPO with centralized PopArt / Value-Normalized Critic (`obs_schema_v2`) and decentralized factorized actor heads over `0–23` masked by exact `env.feasible_phases(jid)` validity masks.
- **Temporal & Relational Encoding:**
  - Per-approach & per-movement continuous representation encoder preserving missing/unknown masks (`obs`, `est`, `unk`).
  - Junction-local GRU temporal state for startup discharge (`C13`), green-without-flow (`C06`), and wave arrival progression (`C03`, `C07`).
  - Graph Attention (GAT) message passing across `(N, E, S, W)` connected neighbors carrying `C01–C15` and `A09–A11` multi-hop handoffs.
- **Convergence & Safety Gating (Phase 6 Policy):**
  - Episode curriculum across `900, 1800, 2700, 3600 s` horizons on all `train` scenarios.
  - No arbitrary early step cutoff: training continues up to operational GPU resource ceiling ONLY while held-out validation (`val`) and safety acceptance gates (all 5 collision channels, zero red/clearance violations, non-dry 3,600 s throughput & ambulance p95 delay) are continuously evaluated.
