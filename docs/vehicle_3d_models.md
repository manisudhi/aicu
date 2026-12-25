# 3D Vehicle Models & Rendering System

This document describes all 3D vehicle assets, metric scaling, color variations, visual effects (brake lights, turn blinkers, ambulance beacons), and instanced rendering logic used in the Three.js city viewer ([vehicles.ts](file:///E:/Smart_Traffic_india/frontend/src/scene/vehicles.ts)).

---

## 1. Vehicle `.glb` Asset Inventory

There are **7 `.glb` 3D models** stored in [frontend/public/models/vehicles/](file:///E:/Smart_Traffic_india/frontend/public/models/vehicles), covering **5 simulation vehicle types** (`cars` randomly hash across 3 distinct body styles).

| Simulation Type | 3D Model File | File Size | 3D Target Dimensions (`W × H × L`) | SUMO Physics Size (`W × L`, [vtypes.add.xml](file:///E:/Smart_Traffic_india/sumo_net/vtypes.add.xml)) |
| :--- | :--- | :--- | :--- | :--- |
| **`two_wheeler`** | [two_wheeler.glb](file:///E:/Smart_Traffic_india/frontend/public/models/vehicles/two_wheeler.glb) | `444 KB` | `0.72 m × 1.32 m × 2.00 m` | `0.75 m × 2.00 m` |
| **`auto_rickshaw`** | [auto_rickshaw.glb](file:///E:/Smart_Traffic_india/frontend/public/models/vehicles/auto_rickshaw.glb) | `548 KB` | `1.26 m × 1.72 m × 2.65 m` | `1.35 m × 2.70 m` |
| **`car`** (Hatchback) | [car_hatchback.glb](file:///E:/Smart_Traffic_india/frontend/public/models/vehicles/car_hatchback.glb) | `477 KB` | `1.64 m × 1.46 m × 4.10 m` | `1.75 m × 4.20 m` |
| **`car`** (Sedan) | [car_sedan.glb](file:///E:/Smart_Traffic_india/frontend/public/models/vehicles/car_sedan.glb) | `484 KB` | `1.68 m × 1.48 m × 4.30 m` | `1.75 m × 4.20 m` |
| **`car`** (SUV) | [car_suv.glb](file:///E:/Smart_Traffic_india/frontend/public/models/vehicles/car_suv.glb) | `513 KB` | `1.72 m × 1.66 m × 4.45 m` | `1.75 m × 4.20 m` |
| **`bus`** | [bus.glb](file:///E:/Smart_Traffic_india/frontend/public/models/vehicles/bus.glb) | `799 KB` | `2.36 m × 3.25 m × 10.60 m` | `2.45 m × 10.50 m` |
| **`ambulance`** | [ambulance.glb](file:///E:/Smart_Traffic_india/frontend/public/models/vehicles/ambulance.glb) | `457 KB` | `1.88 m × 2.60 m × 5.80 m` | `1.95 m × 5.00 m` |

### Normalization & Ground Seating
* At load time, `extractNormalizedParts` rescales each `.glb` bounding box strictly to `1 Three.js unit = 1 meter` using its target `[width, height, length]` and seats the tire bottoms cleanly at `y = 0.0`.
* At runtime, each vehicle's forward length axis is stretched gently (`scaleZ = len / dims[2]`) if SUMO reports a slightly varied vehicle length.
* Any unknown vehicle type defaults cleanly to `"car"`.

---

## 2. Procedural Additions & Deterministic Variety

* **Scooter Riders (`buildScooterRiderParts`):**
  On top of `two_wheeler.glb`, `vehicles.ts` attaches a procedural rider (helmeted head, visor, jacket torso, and arms gripping the handlebars) as extra mesh parts.
* **Car Styles & Paint Tints (`hashId(veh_id)`):**
  * Each car deterministically hashes its SUMO `veh_id` to pick one of `car_hatchback`, `car_sedan`, or `car_suv`, plus a paint color from a 7-color pastel/metallic palette (`white`, `slate silver`, `warm cream`, `ice blue`, `soft coral`, `mint`, `pale gold`).
  * Each two-wheeler hashes its `veh_id` to vary the rider's jacket across 6 colors (`dark slate`, `royal blue`, `crimson`, `emerald`, `amber`, `indigo`).
* **Procedural Fallback Meshes (`buildProceduralVehicleGeometry`):**
  If a `.glb` file fails to load, `VehicleManager` automatically falls back to lightweight vertex-colored procedural box meshes (wheels + cabin + body) for all 5 vehicle types so vehicles never disappear.

---

## 3. Live Visual Effects & Telemetry Overlays

1. **Soft Ground Contact Shadows:**
   A radial-gradient `64×64` transparent decal sits beneath every vehicle at `y = 0.025`, scaled to `1.25 × width` by `1.12 × length`.
2. **Automatic Brake Lights:**
   Whenever a vehicle's estimated speed drops below `1.8 m/s`, two bright red rear brake lamps light up on its back bumper (`y = 0.38 × height`).
3. **Turn-Signal Blinkers (`curr.ind`):**
   When SUMO reports an active left (`"l"`) or right (`"r"`) blinker near an intersection, front and rear amber indicator cubes blink in sync (`~320 ms` cycle) on the turning side of the vehicle.
4. **Ambulance Priority Effects (`ambFxByVid`, keyed strictly by `veh_id`):**
   * **Roof Strobe Pods:** Alternating red and cyan-blue lightbar pods flash on the ambulance roof (`MAX_AMBULANCE_FX = 16`).
   * **Pulsing Cyan Halo Ring:** A translucent cyan floor ring (`3.2–4.4 m` radius) pulses smoothly around every active ambulance at `y = 0.06`.
   * **Floating Beacon Sphere:** A red/blue flashing sphere bobs above the ambulance roof for instant bird's-eye spotting.
   * **Click-to-Follow Hitbox:** An invisible `1.5×` enlarged bounding box (`3.23 m × 3.98 m × 9.0 m`) tagged with `userData.ambulanceId = vid` lets users click any ambulance in 3D to attach the follow camera.

---

## 4. Coordinate Sync, Interpolation & GPU Performance

* **SUMO-to-3D Coordinate Transform (`parseVehicle`):**
  SUMO reports `(x, y)` at the **front bumper** and heading `angle` in degrees clockwise from North. `parseVehicle` shifts back by `0.5 × length` along heading so the Three.js mesh sits centered properly over `(x3, z3)` with `rotY = Math.PI - angleRad`.
* **Smooth Motion Interpolation:**
  Between 1-second simulation ticks, `VehicleManager.update()` interpolates `(x3, z3)` and shortest-angle heading `rotY` based on playback speed (`alpha` in `[0, 1]`), skipping interpolation on a vehicle's first spawn frame so meshes never fly in from the origin.
* **GPU Instancing Caps:**
  * Up to **`1,024` instances** per `.glb` model (`MAX_INSTANCES = 1024`).
  * Up to **`2,048` vehicles** for shared shadows, brake lights, and turn indicators (`MAX_TOTAL_VEHICLES = 2048`).
  * `frustumCulled = false` is set on instanced pools so camera panning/zooming never clips distant queues.
