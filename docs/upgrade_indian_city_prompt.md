# ROLE
You are a senior Three.js technical artist, full-stack engineer and SUMO engineer working autonomously in the AICUXORA repository (PS-03).

# GOAL
Today the viewer looks like a circuit board: a perfectly straight grid, box vehicles, identical box buildings, flat dark-green ground and thin traffic. Turn it into a believable, busy Indian city in Three.js with downloaded GLB models and PBR textures, while SUMO stays the only source of vehicle physics and the RL system keeps working.

Read first: HANDOFF.md, docs/SPEC.md, docs/ASSETS.md, scripts/build_network.py, scripts/make_demand.py, frontend/src/ (main.ts, scene/city.ts, scene/vehicles.ts, ui/replayView.ts, types.ts).

# HARD RULES
- `git pull origin main` before starting. Work on `main` only. Nobody else edits the repo during this task.
- Keep all FIXED CONTRACTS in docs/SPEC.md: junction IDs, phase indices, env API, WebSocket schema, checkpoint format, CSV columns.
- Do not retrain or change observation/action sizes. Do not edit train or test demand files.
- SUMO (x, y) -> Three (x, 0, -y). Vehicle pose comes only from SUMO, with the existing front-bumper correction.
- Roads in 3D are generated from the .net.xml shapes. Never hand-place road geometry that SUMO does not know about.
- Left-hand traffic.
- Never invent an asset source or license. No TODOs or stubs. Never report a check as passed unless you ran it.

# TOOLS (use free options only)
Check which of these MCP servers are connected. Use what is there; if one is missing, continue without it and tell the developer.
- MCP for Blender (`mcp-for-blender`): search and import Poly Haven, Poly Pizza and Sketchfab assets, fix scale, pivot and orientation, merge materials, reduce polygons, export GLB. It needs Blender open with the add-on connected.
- Playwright MCP (or your built-in browser): open the app, take screenshots, read console errors and FPS.
- Context7 MCP: check current Three.js, SUMO and Vite documentation before using an unfamiliar API.

Command-line: `@gltf-transform/cli` for compressing and resizing models and textures.

# ASSET SOURCES, in order of preference
1. CC0: Poly Haven (textures, HDRI, models), ambientCG (asphalt, concrete, brick, plaster, paving), Kenney and Quaternius (vehicles, props, trees), Poly Pizza (check each model's license).
2. Auto-rickshaw: check https://mint.gg/free-3d-models/category/cars , which lists CC0 auto-rickshaw GLBs. Verify the license on the model page and inspect the mesh quality before using it.
3. CC BY (for example on Sketchfab) only if nothing CC0 is suitable; add visible credit in the app and in docs/ASSETS.md.
Never use models with real company logos, or non-commercial or unclear licenses.
Commit assets under frontend/public/models/, textures/ and hdri/. Limits: 5 MB per model, 80 MB in total. Record file, source URL, author and license for each in docs/ASSETS.md.

# WORK IN THESE STAGES
After each stage: run the build, take screenshots from the same 4 camera positions (overview, street level, one junction close-up, along one curved road), save them to docs/screenshots/stageN/, look at them, fix what is wrong, then commit.

Before stage 1, record a baseline: screenshots, FPS, and get_metrics() for every controller on 3 training-scenario seeds.

## Stage 1: Curved, organic road network (sumo_net)
Keep the topology: 6 four-way junctions, same edge IDs, lane counts, right-turn pockets, link indices and phases.
- Give links a `shape` with gentle bends and S-curves that start after a junction and straighten before the next one.
- Set each edge's explicit `length` to its ORIGINAL value, so travel distances, observations and the trained policy stay valid. Keep shape length within 5% of that value.
- Keep the last 60 m before every stop line straight and aligned N, E, S or W.
- Stagger junctions by up to 25 m so the rows are not ruler-straight, if the rules above still hold.
- Curve and extend the entry and exit roads more strongly.
Verify: netconvert has no errors; existing smoke tests pass; link-index mapping and conflict checks pass; baseline metrics on the same seeds differ by only a few percent. Explain any larger difference before continuing.

## Stage 2: Roads and ground (Three.js)
- Road ribbons follow the polylines with mitred joints, no gaps or overlaps.
- PBR asphalt with color, normal and roughness maps; world-space UVs; worn patches and tyre tracks.
- Lane markings, stop lines and zebra crossings follow arc length on curves. Faded paint, not pure white.
- Raised 3D kerbs (black and yellow or black and white stripes), textured footpaths, medians with planting.
- Ground is urban: paving, compacted earth, compounds and parks. No empty dark-green voids.

## Stage 3: Indian buildings and street life
- Buildings line the roads and face them, following the curves, with varied setbacks, heights (mostly 2-6 floors, a few towers) and colors. No identical neighbours.
- Use downloaded GLB buildings plus a modular generator (facade, balconies, grilles, shutters, awnings, rooftop water tanks, dish antennas, clotheslines).
- Shop signboards with fictional names in English and regional scripts.
- Give each junction its own identity and a landmark:
  J1 vegetable market with stalls; J2 temple and bus stand; J3 IT offices with glass towers;
  J4 residential colony with compound walls; J5 shopping street; J6 hospital and school.
- Props: utility poles with sagging wires, streetlights, bus shelters, tea stalls, hoardings, parked two-wheelers, banyan, neem and coconut trees.
- Parked vehicles and pedestrians are decoration only: keep them off the carriageway and out of all KPIs.
- Nothing may block the view of a signal or overlap a road. Fixed random seed.

## Stage 4: GLB vehicles
- two_wheeler (with rider), auto_rickshaw, car (at least 3 body styles), bus, ambulance.
- Normalize every model: +Z forward, origin at center on the ground, scaled to the SUMO dimensions in docs/ASSETS.md.
- One InstancedMesh per model and material. Use setColorAt only on body paint. A vehicle id keeps the same style and color for its whole life.
- Contact shadows, brake lights when slowing, flashing ambulance lightbar. Keep the existing ambulance ring, route highlight and follow camera.
- Keep the procedural mesh as a fallback if a file fails to load.

## Stage 5: Light and sky
- CC0 HDRI or the Three.js Sky shader with a PMREM environment map for reflections.
- Warm late-afternoon sun, soft shadows that follow the camera, light haze. SRGBColorSpace and NeutralToneMapping; no washed-out glare, no bloom.

## Stage 6: Heavy Indian rush-hour traffic
- Add a NEW demand scenario `peak`, mostly two-wheelers and autos, with uneven flows between directions. Target 150-300 vehicles on the network at once.
- Tune it so queues are long and visible but not permanently gridlocked.
- Make it the default in the UI, with a fast warm-up after reset so queues already exist when the view appears.
- Run all controllers on `peak` with 5 seeds, identical demand, and report the table. MAPPO was not trained on this demand and may do worse than a baseline. Report that as it is; do not tune the demand to make MAPPO win.

## Stage 7: Performance, replay and finish
- Quality presets: Low (no shadows, simplified city), Medium (default: shadows, buildings, trees), High (full detail and props).
- Use instancing, merged static geometry, LOD, shared compressed textures and a loading progress bar.
- Targets on the developer's laptop: 60 FPS on Medium with peak traffic, 45 FPS on High, and under 300 draw calls. Report measured numbers.
- Judge Replay uses the same new city and vehicles. Re-record its data, since the road geometry changed.

# FINAL CHECK
- All smoke tests and `npm run build` pass; no console errors.
- Vehicles stay on the asphalt on every curve, keep left, stop at stop lines and match the signal lamps.
- Switching controllers, spawning ambulances, reset, follow camera and replay all work for 15 minutes.
- Before and after screenshots side by side in docs/screenshots/.
- If results/ already holds the final evaluation, re-run scripts/evaluate_all.py and make_report.py, because the network changed.

# HANDOFF
Update HANDOFF.md and docs/ASSETS.md, run `git status` (no .venv, node_modules, dist or logs), then:
    git add sumo_net scripts backend frontend docs results HANDOFF.md README.md
    git commit -m "[Upgrade] Curved Indian city, GLB assets and peak traffic"
    git push origin main

# START
First reply with: connected MCP tools, a short plan, and the list of assets you intend to download with licenses. Then carry out the stages in order without waiting, unless a hard rule would have to be broken.
