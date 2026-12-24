# 3D Assets Provenance & Licensing (`docs/ASSETS.md`)

Total acquired binary assets size: **24.33 MB** (limit: 5 MB/model, 80 MB total). All `.glb` assets are uncompressed glTF 2.0 buffers optimized via `@gltf-transform/cli` (`--compress false`), with `glTF` binary headers verified.

## Vehicle Dimensions (SUMO Physics Contract + Normalized Three.js Target)

| Vehicle Type | SUMO Dimensions (`L × W`) | Procedural Fallback | GLB Asset |
|---|---|---|---|
| `two_wheeler` | `2.0 m × 0.75 m` | `frontend/src/scene/vehicles.ts` | `frontend/public/models/vehicles/two_wheeler.glb` |
| `auto_rickshaw` | `2.7 m × 1.35 m` | `frontend/src/scene/vehicles.ts` | `frontend/public/models/vehicles/auto_rickshaw.glb` |
| `car` | `4.2 m × 1.75 m` | `frontend/src/scene/vehicles.ts` | `car_hatchback.glb`, `car_sedan.glb`, `car_suv.glb` |
| `bus` | `10.5 m × 2.45 m` | `frontend/src/scene/vehicles.ts` | `frontend/public/models/vehicles/bus.glb` |
| `ambulance` | `5.0 m × 1.95 m` | `frontend/src/scene/vehicles.ts` | `frontend/public/models/vehicles/ambulance.glb` |

## Downloaded CC0 3D Models (Verified via Browser + `@gltf-transform/cli inspect`)

| Local Path | Source URL | Author | License | Size | Triangles | Raw BBox (W×H×D) |
|---|---|---|---|---:|---:|---|
| `frontend/public/models/vehicles/two_wheeler.glb` | https://mint.gg/free-3d-models/modern-commuter-scooter | Mint.gg | CC0 1.0 Universal | 433.8 KB | 6,988 | `0.88×1.43×1.90` |
| `frontend/public/models/vehicles/auto_rickshaw.glb` | https://mint.gg/free-3d-models/auto-rickshaw | Mint.gg | CC0 1.0 Universal | 534.9 KB | 8,558 | `0.93×1.41×1.90` |
| `frontend/public/models/vehicles/car_hatchback.glb` | https://mint.gg/free-3d-models/beige-hatchback-car | Mint.gg | CC0 1.0 Universal | 466.1 KB | 7,222 | `0.90×0.68×1.90` |
| `frontend/public/models/vehicles/car_sedan.glb` | https://mint.gg/free-3d-models/blue-sedan-car | Mint.gg | CC0 1.0 Universal | 473.1 KB | 7,488 | `0.82×0.59×1.91` |
| `frontend/public/models/vehicles/car_suv.glb` | https://mint.gg/free-3d-models/blue-crossover-suv | Mint.gg | CC0 1.0 Universal | 500.9 KB | 8,310 | `0.94×0.76×1.90` |
| `frontend/public/models/vehicles/bus.glb` | https://mint.gg/free-3d-models/indian-state-transport-bus | Mint.gg | CC0 1.0 Universal | 779.9 KB | 11,518 | `1.01×1.33×1.88` |
| `frontend/public/models/vehicles/ambulance.glb` | https://mint.gg/free-3d-models/white-ambulance | Mint.gg | CC0 1.0 Universal | 446.3 KB | 7,144 | `0.98×1.05×1.90` |
| `frontend/public/models/props/tree_banyan.glb` | https://mint.gg/free-3d-models/banyan-tree | Mint.gg | CC0 1.0 Universal | 656.1 KB | 12,542 | `1.88×1.36×1.89` |
| `frontend/public/models/props/tree_neem.glb` | https://mint.gg/free-3d-models/neem-tree | Mint.gg | CC0 1.0 Universal | 662.5 KB | 13,644 | `1.87×1.82×1.86` |
| `frontend/public/models/props/tree_palm.glb` | https://mint.gg/free-3d-models/coconut-palm-tree | Mint.gg | CC0 1.0 Universal | 1226.6 KB | 16,988 | `0.98×1.88×0.97` |
| `frontend/public/models/props/street_lamp.glb` | https://mint.gg/free-3d-models/cast-iron-street-lamp | Mint.gg | CC0 1.0 Universal | 209.0 KB | 5,841 | `0.70×3.87×0.39` |
| `frontend/public/models/props/bus_shelter.glb` | https://mint.gg/free-3d-models/bus-stop-shelter | Mint.gg | CC0 1.0 Universal | 520.2 KB | 7,842 | `1.92×1.77×1.16` |
| `frontend/public/models/props/utility_pole.glb` | https://mint.gg/free-3d-models/utility-pole | Mint.gg | CC0 1.0 Universal | 44.0 KB | 416 | `0.58×0.53×0.21` |
| `frontend/public/models/props/tea_stall.glb` | https://mint.gg/free-3d-models/indian-tea-stall | Mint.gg | CC0 1.0 Universal | 512.4 KB | 8,878 | `1.79×1.90×1.38` |
| `frontend/public/models/props/market_stall.glb` | https://mint.gg/free-3d-models/street-newsstand-kiosk | Mint.gg | CC0 1.0 Universal | 604.2 KB | 9,182 | `1.50×1.89×1.57` |
| `frontend/public/models/props/billboard.glb` | https://mint.gg/free-3d-models/blank-roadside-billboard | Mint.gg | CC0 1.0 Universal | 606.6 KB | 7,824 | `1.43×1.89×0.34` |
| `frontend/public/models/buildings/temple.glb` | https://mint.gg/free-3d-models/brihadeeswara-temple | Mint.gg | CC0 1.0 Universal | 1262.2 KB | 14,766 | `1.92×1.80×1.91` |
| `frontend/public/models/buildings/office_tower.glb` | https://mint.gg/free-3d-models/glass-office-building | Mint.gg | CC0 1.0 Universal | 759.7 KB | 7,422 | `1.21×1.90×1.12` |
| `frontend/public/models/buildings/hospital.glb` | https://mint.gg/free-3d-models/hospital-building | Mint.gg | CC0 1.0 Universal | 914.9 KB | 9,416 | `1.90×1.64×1.42` |
| `frontend/public/models/buildings/school.glb` | https://mint.gg/free-3d-models/modern-school-building | Mint.gg | CC0 1.0 Universal | 815.7 KB | 7,590 | `1.90×0.82×1.89` |
| `frontend/public/models/buildings/shophouse.glb` | https://mint.gg/free-3d-models/asian-shophouse-row | Mint.gg | CC0 1.0 Universal | 782.2 KB | 9,200 | `1.90×1.34×1.54` |
| `frontend/public/models/buildings/apartment.glb` | https://mint.gg/free-3d-models/apartment-tower-block | Mint.gg | CC0 1.0 Universal | 1384.2 KB | 14,290 | `0.83×1.90×0.66` |

## Downloaded CC0 PBR Textures & HDRI (Poly Haven 1K)

| Local Directory / File | Source URL | Author(s) | License | Size |
|---|---|---|---|---:|
| `frontend/public/textures/asphalt_02/` (`color/normal/roughness.jpg`) | https://polyhaven.com/a/asphalt_02 | Rob Tuytel | CC0 1.0 Universal | 2456.9 KB |
| `frontend/public/textures/concrete_floor_02/` (`color/normal/roughness.jpg`) | https://polyhaven.com/a/concrete_floor_02 | Rob Tuytel | CC0 1.0 Universal | 1257.2 KB |
| `frontend/public/textures/brick_pavement_02/` (`color/normal/roughness.jpg`) | https://polyhaven.com/a/brick_pavement_02 | Charlotte Baglioni | CC0 1.0 Universal | 2420.0 KB |
| `frontend/public/textures/blue_plaster_wall/` (`color/normal/roughness.jpg`) | https://polyhaven.com/a/blue_plaster_wall | Dimitrios Savva | CC0 1.0 Universal | 1571.2 KB |
| `frontend/public/textures/clay_plaster/` (`color/normal/roughness.jpg`) | https://polyhaven.com/a/clay_plaster | Amal Kumar | CC0 1.0 Universal | 1450.0 KB |
| `frontend/public/hdri/belfast_sunset_puresky_1k.hdr` | https://polyhaven.com/a/belfast_sunset_puresky | Greg Zaal, Dimitrios Savva, Jarod Guest | CC0 1.0 Universal | 1162.4 KB |

## Diverse Open-Source Building Pack (CC0 1.0 Public Domain — mint.gg)

| Local Path | Source Page URL | License | Size (KB) | Triangles |
|---|---|---|---:|---:|
| `frontend/public/models/buildings/house_pitched.glb` | https://mint.gg/free-3d-models/30x40-house | CC0 1.0 | 666.4 | 14,316 |
| `frontend/public/models/buildings/house_terrace.glb` | https://mint.gg/free-3d-models/modern-bungalow-house | CC0 1.0 | 612.2 | 15,086 |
| `frontend/public/models/buildings/duplex_house.glb` | https://mint.gg/free-3d-models/duplex-house | CC0 1.0 | 725.1 | 15,118 |
| `frontend/public/models/buildings/corner_cafe.glb` | https://mint.gg/free-3d-models/corner-cafe-building | CC0 1.0 | 776.4 | 17,030 |
| `frontend/public/models/buildings/corner_grocery.glb` | https://mint.gg/free-3d-models/corner-grocery-store | CC0 1.0 | 806.6 | 17,480 |
| `frontend/public/models/buildings/medical_clinic.glb` | https://mint.gg/free-3d-models/medical-clinic | CC0 1.0 | 616.7 | 14,650 |
| `frontend/public/models/buildings/apartment_brick.glb` | https://mint.gg/free-3d-models/brick-apartment-building | CC0 1.0 | 735.0 | 15,460 |
