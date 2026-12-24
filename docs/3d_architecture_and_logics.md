# AICUXORA — 3D Visualization Architecture & Logic Reference

This document details the exact Three.js 3D rendering pipeline, spatial mathematics, procedural geometry generation, vehicle instancing/interpolation, signal visualization, camera logic, and side-by-side replay architecture implemented in `frontend/src/`.

## 1. Module Overview & Data Flow

```mermaid
flowchart LR
    BE["FastAPI Backend (/network, /status, /replay, /ws)"] --> MAIN["main.ts (Renderer, Lights, OrbitControls, Render Loop)"]
    BE --> WS["wsClient.ts (Live Tick Stream)"]
    WS --> MAIN
    MAIN --> CITY["scene/city.ts (Roads, Markings, Signals, Buildings, Trees, Route Overlay)"]
    MAIN --> VEH["scene/vehicles.ts (Procedural Assets, InstancedMesh, Interpolation, Amb FX)"]
    MAIN --> REPLAY["ui/replayView.ts (Dual-Pane Fixed vs MAPPO Replay)"]
    REPLAY --> CITY
    REPLAY --> VEH
```

| Module | Responsibility |
|---|---|
| [main.ts](file:///e:/New%20folder/AICUXORA/frontend/src/main.ts) | `WebGLRenderer` setup, sky/fog, lighting, `OrbitControls`, quality presets, Follow-Ambulance camera, FPS counter, and `requestAnimationFrame` loop. |
| [city.ts](file:///e:/New%20folder/AICUXORA/frontend/src/scene/city.ts) | Builds the static 2×3 left-hand road network, lane markings, signal gantries + per-link lamps, off-road procedural city blocks, and pre-built ambulance corridor highlights. |
| [vehicles.ts](file:///e:/New%20folder/AICUXORA/frontend/src/scene/vehicles.ts) | Builds procedural vehicle geometries, transforms SUMO bumper poses to Three.js centers, renders via `THREE.InstancedMesh`, interpolates ticks, and animates ambulance FX. |
| [replayView.ts](file:///e:/New%20folder/AICUXORA/frontend/src/ui/replayView.ts) | Runs two synchronized WebGL panes (`Fixed-Time` vs `MAPPO`) on a shared playback clock with bidirectional camera lock and binary-search frame lookup. |
| [types.ts](file:///e:/New%20folder/AICUXORA/frontend/src/types.ts) & [ASSETS.md](file:///e:/New%20folder/AICUXORA/docs/ASSETS.md) | Typed telemetry contracts and procedural asset provenance (zero external `.glb` downloads). |

---

## 2. SUMO-to-Three.js Coordinate & Heading Math

SUMO operates in a 2D planar coordinate frame where `+X` is East, `+Y` is North, and heading `angle` is measured in **degrees clockwise from North (`+Y`)**. Three.js uses a right-handed 3D space where `+Y` is Up and `-Z` is North.

### 2.1 Static Network Geometry (`city.ts`)
Every SUMO point `(x, y)` maps onto the Three.js XZ ground plane at elevation `y_layer`:

$$(x_3, y_3, z_3) = (x,\; y_{\text{layer}},\; -y)$$

For any road segment from `A(ax, az)` to `B(bx, bz)` with unit tangent `(ux, uz)`, the **left normal** in the XZ plane is computed as:

$$(l_x, l_z) = (u_z,\; -u_x)$$

Junction polygons use `THREE.Shape` in `(x, y)` and rotate `-π/2` around the X axis (`jGeom.rotateX(-Math.PI / 2)`), which maps `(x, y, 0) → (x, 0, -y)` to align identically with road ribbons.

### 2.2 Vehicle Bumper-to-Center & Yaw Transform (`vehicles.ts`)
SUMO `traci.vehicle.getPosition()` reports the **front bumper** `(v.x, v.y)`, whereas procedural Three.js vehicle meshes are centered at local `(0, 0, 0)` facing `+Z` (`y = 0` at tire contact). Given vehicle length `len` (falling back to `NOMINAL_LENGTH[vtype]` if `v.length <= 0.1`):

1. Convert clockwise-from-North degrees to radians:

$$\theta = \frac{\text{v.angle} \cdot \pi}{180}$$

2. Step backward half a vehicle length from the front bumper along `(sin θ, cos θ)` in SUMO space (mapped to Three.js XZ):

$$x_3 = \text{v.x} - \sin(\theta) \cdot \frac{\text{len}}{2}, \qquad z_3 = -\text{v.y} + \cos(\theta) \cdot \frac{\text{len}}{2}$$

3. Orient the `+Z`-forward mesh (`rotY` around `+Y`):

$$\text{rotY} = \pi - \theta$$

4. Stretch along local Z to match exact SUMO instance length:

$$\text{scaleZ} = \frac{\text{len}}{\text{NOMINAL\_LENGTH}[\text{vtype}]}$$

---

## 3. Procedural City, Layering & Scenery Placement (`city.ts`)

### 3.1 Draw-Call Consolidation & Layer Stacking
To keep draw calls minimal, `addMergedLayer()` normalizes indexed parts to non-indexed geometries and calls `mergeGeometries(..., false)` so each material class renders in a single draw call at a distinct `y` offset to prevent z-fighting:

| Layer | Y Offset | Width / Dimensions | Visual Role |
|---|---:|---|---|
| Ground plane | `-0.050 m` | `span + 800 m` | Base terrain (`0x26312a`, receives shadows) |
| Sidewalk aprons | `-0.025 m` | `lane.width + 5.2 m` | Concrete curb/footpath (`0x646b75`) |
| Lane ribbons | `0.000 m` | `lane.width + 0.08 m` | Road asphalt (`0x242933`) |
| Junction polygons | `+0.002 m` | SUMO `jn.shape` | Intersection asphalt fill |
| Lane dividers | `+0.012 m` | `3.0 m` dash / `4.0 m` gap | Dashed white separators (`li < maxLaneIdx`) |
| Median line | `+0.013 m` | `0.16 m` wide | Solid yellow line on rightmost lane (`li === maxLaneIdx`) for **left-hand** traffic |
| Crosswalks | `+0.014 m` | `3` stripes (`2.1 m × 0.42 m`) | Downstream of incoming TLS stop bars |
| Stop bars | `+0.015 m` | `0.45 m` thick | Solid white stop line `-0.45 m` upstream of junction |
| Ambulance route overlay | `+0.032 m` | `lane.width * 0.92` | Pre-merged cyan corridor highlight per `edge_id` |

### 3.2 Ambulance Corridor Highlighting
For every `edge_id`, all constituent lanes are pre-merged at startup into `edgeRouteMeshes` (`visible = false` initially) sharing one `MeshBasicMaterial` (`color: 0x22d3ee`, `depthWrite: false`). On each tick, `updateAmbulanceRoutes()` simply toggles `.visible` per active edge (zero runtime geometry allocations), and `pulseEffects(nowMs)` oscillates opacity:

$$\text{opacity} = 0.34 + 0.16 \sin(0.006 \cdot t_{\text{ms}})$$

### 3.3 Seeded Off-Road Buildings & Trees
Using deterministic PRNG `mulberry32(202603)`, candidate centers are sampled across a `42 m` grid (`±7 m` jitter) inside the network bounds. Each candidate calls `isOffRoad(px, pz, clearance)` which rejects points within any junction radius (`hypot < jz.r + clearance`) or within any lane segment capsule (`distPointToSegSq < (halfW + clearance)^2`):
- **Buildings**: Placed if `isOffRoad(px, pz, diagClearance)` passes (`diagClearance = hypot(bw, bd) * 0.5 + 8.0`). Width/depth `16–30 m`, height `12–46 m`, with a dark rooftop mechanical cap added when `bh > 24 m`. All boxes receive vertex colors (`toColoredNonIndexed`) and merge into a single `buildingsGroup` mesh.
- **Trees**: If too wide for a building but `isOffRoad(px, pz, 5.8)` passes, a `CylinderGeometry` trunk (`h = 2.8 m`) and `ConeGeometry` crown (`h = 5.2 m`) are merged into `treesGroup`.

---

## 4. Traffic Signal Gantries & Per-Link Lamps (`city.ts`)

1. **Gantry Placement**: `network.tls_links[jid]` is grouped by approach edge (`from_lane` stripped of `_laneIdx`) and sorted curb-to-median. Behind the curb lane stop line (`-ux * 1.4` along travel direction, `+lx * (lane_width * 0.5 + 1.1)` laterally), a `5.8 m` vertical `CylinderGeometry` post supports a cantilever `BoxGeometry` arm (`span = lane_width * 3.0 + 1.0`, elevation `5.6 m`) oriented by `atan2(ux, uz)`. All poles and signal housings merge into two static meshes.
2. **Per-Link Signal Heads**: Each controlled link gets a `0.76 × 0.76 × 0.34 m` housing at `y = 4.85 m` (`r` right-turn arrow using custom `ShapeGeometry`) or `y = 5.3 m` (straight/left using `CircleGeometry(0.34, 16)`), shifted laterally by `-0.72 m` when multiple links share one `from_lane`.
3. **Dual-Sided Lamps & State Updates**: Each head spawns a front lamp facing oncoming traffic (`(-ux, -uz)`) and a rear repeater lamp (`(+ux, +uz)`). On every tick, `updateSignals(signals)` reads `signals[jid].state[link.index]` and swaps the lamp's shared emissive material (`emissiveIntensity: 2.2`) among green (`G`/`g`), yellow (`y`/`Y`), and red.

---

## 5. Instanced Vehicles, Temporal Interpolation & Ambulance FX (`vehicles.ts`)

### 5.1 Procedural Vehicle Geometries & Instancing
`buildProceduralVehicleGeometry(vtype)` assembles multi-part vertex-colored `BoxGeometry` components (tires, chassis, cabin/canopy, windshield, headlights, taillights, AC pod, ambulance cross & lightbar) normalized to SUMO dimensions ([ASSETS.md](file:///e:/New%20folder/AICUXORA/docs/ASSETS.md)):
- `two_wheeler`: `2.0 m × 0.75 m` (cyan frame, rider jacket, white helmet)
- `auto_rickshaw`: `2.7 m × 1.35 m` (3 wheels, green lower body, yellow canopy)
- `car`: `4.2 m × 1.75 m` (4 wheels, blue chassis, tinted cabin)
- `bus`: `10.5 m × 2.45 m` (orange/cream city bus with roof AC pod)
- `ambulance`: `5.0 m × 1.95 m` (white van, red side stripe & roof cross, red/blue lightbar)

Each type creates one `THREE.InstancedMesh` capped at `MAX_INSTANCES = 512` (`frustumCulled = false`, `castShadow = true`, `receiveShadow = true`), sharing a single vertex-colored `MeshStandardMaterial` (5 draw calls total for up to `2,560` vehicles).

### 5.2 Non-Extrapolating Frame Interpolation
Because backend simulation ticks arrive at discrete intervals (`simDt`) while the browser renders at 60 FPS:
- `pushTick(simTime, vehicles)` buffers `(prevFrame, currFrame)` stamped with `arrivedAt = performance.now()`, resetting `prevFrame = null` if `simTime <= currFrame.simTime` (simulation reset or replay loop).
- In `update(speed, paused)`, when `prevFrame` exists and `!paused`:

$$\text{expectedWallMs} = \frac{\max(0.1,\; \text{curr.simTime} - \text{prev.simTime}) \cdot 1000}{\max(0.5,\; \text{speed})}$$

$$\alpha = \min\!\left(1.0,\; \max\!\left(0.0,\; \frac{\text{now} - \text{arrivedAt}}{\max(40.0,\; \text{expectedWallMs})}\right)\right)$$

- Clamping `alpha` to `[0, 1]` guarantees smooth interpolation without extrapolating vehicles through intersections if a WebSocket tick is delayed.
- Heading angles interpolate via wrapped shortest angular difference:

$$\Delta\psi = \operatorname{atan2}(\sin(\psi_1 - \psi_0),\; \cos(\psi_1 - \psi_0))$$

### 5.3 Ambulance Visual Pool
Up to `MAX_AMBULANCE_FX = 16` pre-allocated ground rings (`RingGeometry(2.8, 3.9, 32)` at `y = 0.06`) and roof beacons (`SphereGeometry(0.55)` bobbing around `y = 3.15 ± 0.2 m`) track active ambulances. The ring scales by `1.0 + 0.18 * sin(now * 0.009)` while the shared beacon material alternates red (`0xef4444`) and cyan (`0x38bdf8`) via `sin(now * 0.012)`.

---

## 6. Renderer, Lighting, Quality Presets & Camera Modes (`main.ts`)

- **Renderer & Tone Mapping**: `WebGLRenderer` with `SRGBColorSpace`, `NeutralToneMapping` (`exposure = 1.0`), `PCFSoftShadowMap`, sky background `0xb8cde0`, and `THREE.Fog(0xb8cde0, 850, 2200)`. No post-processing bloom is used so emissive signal lamps stay crisp.
- **Lighting**: `HemisphereLight(0xeef6ff, 0x3b473d, 0.95)` plus one `DirectionalLight(0xfff7e8, 1.45)` offset from `networkCenter` by `(+260, 460, +240)` with an orthographic shadow camera covering `[-650, 650]` (`near = 50`, `far = 1800`, `bias = -0.0005`).
- **Quality Presets (`applyQuality`)**:

| Preset | Pixel Ratio (`DPR`) | Shadow Map | Buildings | Footpaths | Trees |
|---|---|---|---|---|---|
| `low` | `1.0` | Disabled | Hidden | Hidden | Hidden |
| `medium` (default) | `min(DPR, 1.5)` | `1024 × 1024` | Visible | Visible | Hidden |
| `high` | `min(DPR, 2.0)` | `2048 × 2048` | Visible | Visible | Visible |

- **Camera Controls & Follow Mode**:
  - `PerspectiveCamera(50, aspect, 1.0, 4000)` + damped `OrbitControls` (`dampingFactor = 0.08`, `maxPolarAngle = 0.47π`, distance `[20, 1600]`).
  - **Overview** (`setOverviewCamera`): sets target to `networkCenter` and camera to `(cx, 420, cz + 490)`.
  - **Follow Amb**: each animation frame tracks `vehicleManager.getActiveAmbulancePosition()` by shifting both `controls.target` (`lerp(ambPos, 0.12)`) and `camera.position` (`addScaledVector(delta, 0.12)`), preserving the user's manual orbit offset.

---

## 7. Side-by-Side Judge Replay Logic (`ui/replayView.ts`)

`JudgeReplayController` overlays two independent `ReplayPaneInstance` canvases (`Fixed-Time` left, `MAPPO` right), each with its own `WebGLRenderer` (shadows disabled, `medium` city quality), `Scene`, `PerspectiveCamera`, `CityBuildResult`, and `VehicleManager`:

- **Synchronized Camera**: `"change"` listeners on both `OrbitControls` copy `camera.position` and `controls.target` to the sibling pane guarded by a `syncingCamera` boolean lock to prevent recursive events.
- **Shared Clock & Frame Lookup**: `tickRender()` advances `clockSec += min(0.1, dt) * speed` (wrapping to `0` at `horizon` and clearing interpolation buffers). `findFrameIndex()` performs `O(log N)` binary search (`frames[mid].t <= clockSec`) independently on `fixed.frames` and `mappo.frames`, decoding compact tuple frames (`decodeVehicles`, `decodeSignals`) only when `idxKey` changes.
