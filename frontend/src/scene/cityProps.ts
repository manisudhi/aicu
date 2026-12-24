import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type { NetworkLane, NetworkPayload, QualityPreset } from "../types";
import { buildInstancedAsset, extractNormalizedParts, loadGlbCached } from "./glbUtils";
import { cleanPolylineXZ, samplePolyline } from "./roadGeometry";

export interface StreetLifeController {
  root: THREE.Group;
  setQuality: (preset: QualityPreset) => void;
  dispose: () => void;
}

interface PlacementTransform {
  x: number;
  y: number;
  z: number;
  rotY: number;
  scale?: number;
  tint?: number;
}

type BuildingArchetypeId =
  | "house_pitched"
  | "house_terrace"
  | "duplex_house"
  | "shophouse"
  | "corner_cafe"
  | "corner_grocery"
  | "medical_clinic"
  | "hospital"
  | "school"
  | "apartment"
  | "apartment_brick";

interface BuildingSpec {
  id: BuildingArchetypeId;
  url: string;
  options: { targetHeight?: number; targetSize?: [number, number, number] };
  radius: number;
}

const BUILDING_SPECS: Record<BuildingArchetypeId, BuildingSpec> = {
  house_pitched: {
    id: "house_pitched",
    url: "/models/buildings/house_pitched.glb",
    options: { targetSize: [9.8, 8.2, 8.4] },
    radius: 6.4,
  },
  house_terrace: {
    id: "house_terrace",
    url: "/models/buildings/house_terrace.glb",
    options: { targetSize: [11.5, 7.2, 10.5] },
    radius: 7.4,
  },
  duplex_house: {
    id: "duplex_house",
    url: "/models/buildings/duplex_house.glb",
    options: { targetSize: [11.2, 8.8, 10.4] },
    radius: 7.4,
  },
  shophouse: {
    id: "shophouse",
    url: "/models/buildings/shophouse.glb",
    options: { targetHeight: 7.8 },
    radius: 7.2,
  },
  corner_cafe: {
    id: "corner_cafe",
    url: "/models/buildings/corner_cafe.glb",
    options: { targetSize: [10.6, 8.4, 9.6] },
    radius: 7.0,
  },
  corner_grocery: {
    id: "corner_grocery",
    url: "/models/buildings/corner_grocery.glb",
    options: { targetSize: [10.2, 8.2, 9.4] },
    radius: 6.8,
  },
  medical_clinic: {
    id: "medical_clinic",
    url: "/models/buildings/medical_clinic.glb",
    options: { targetSize: [12.8, 8.6, 11.2] },
    radius: 8.2,
  },
  hospital: {
    id: "hospital",
    url: "/models/buildings/hospital.glb",
    options: { targetHeight: 11.8 },
    radius: 8.0,
  },
  school: {
    id: "school",
    url: "/models/buildings/school.glb",
    options: { targetHeight: 8.0 },
    radius: 8.4,
  },
  apartment: {
    id: "apartment",
    url: "/models/buildings/apartment.glb",
    options: { targetSize: [11.5, 14.2, 9.5] },
    radius: 7.4,
  },
  apartment_brick: {
    id: "apartment_brick",
    url: "/models/buildings/apartment_brick.glb",
    options: { targetSize: [12.6, 13.8, 9.8] },
    radius: 7.8,
  },
};

const HOUSE_POOL: BuildingArchetypeId[] = ["house_pitched", "house_terrace", "duplex_house"];
const COMMERCIAL_POOL: BuildingArchetypeId[] = [
  "corner_cafe",
  "corner_grocery",
  "medical_clinic",
  "shophouse",
  "school",
  "hospital",
];
const APARTMENT_POOL: BuildingArchetypeId[] = ["apartment", "apartment_brick"];

const MUTED_WARM_TINTS = [
  0xffffff,
  0xf6f0e7,
  0xefe3d4,
  0xf3e5d7,
  0xeae3da,
  0xe8dfd1,
  0xdfe5e8,
  0xe5e8de,
];

interface RoadSeg {
  ax: number;
  az: number;
  bx: number;
  bz: number;
}

interface PlacedPlot {
  x: number;
  z: number;
  r: number;
  archetype: BuildingArchetypeId;
}

function addColoredBox(
  target: THREE.BufferGeometry[],
  w: number,
  h: number,
  d: number,
  x: number,
  y: number,
  z: number,
  rotY: number,
  colorHex: number
): void {
  const box = new THREE.BoxGeometry(w, h, d);
  if (box.getAttribute("uv")) box.deleteAttribute("uv");
  if (rotY !== 0) box.rotateY(rotY);
  box.translate(x, y, z);
  const nonIdx = box.toNonIndexed();
  box.dispose();
  const count = nonIdx.getAttribute("position").count;
  const cols = new Float32Array(count * 3);
  const c = new THREE.Color(colorHex);
  for (let i = 0; i < count; i++) {
    cols[i * 3] = c.r;
    cols[i * 3 + 1] = c.g;
    cols[i * 3 + 2] = c.b;
  }
  nonIdx.setAttribute("color", new THREE.BufferAttribute(cols, 3));
  target.push(nonIdx);
}

function nearestRoadFacingYaw(px: number, pz: number, segs: RoadSeg[]): number {
  let bestDistSq = Infinity;
  let faceX = 0;
  let faceZ = 1;
  for (const seg of segs) {
    const abx = seg.bx - seg.ax;
    const abz = seg.bz - seg.az;
    const lenSq = abx * abx + abz * abz;
    const t =
      lenSq > 1e-6
        ? Math.max(0, Math.min(1, ((px - seg.ax) * abx + (pz - seg.az) * abz) / lenSq))
        : 0;
    const cx = seg.ax + abx * t;
    const cz = seg.az + abz * t;
    const dx = cx - px;
    const dz = cz - pz;
    const dSq = dx * dx + dz * dz;
    if (dSq < bestDistSq) {
      bestDistSq = dSq;
      faceX = dx;
      faceZ = dz;
    }
  }
  return Math.atan2(faceX, faceZ);
}

export function buildIndianStreetLife(
  network: NetworkPayload,
  lanesByEdge: Map<string, NetworkLane[]>,
  isOffRoad: (px: number, pz: number, clearance: number) => boolean,
  _plasterTex: { map: THREE.Texture; normalMap: THREE.Texture; roughnessMap: THREE.Texture },
  rng: () => number,
  track: <T extends { dispose: () => void }>(obj: T) => T
): StreetLifeController {
  const root = new THREE.Group();
  const buildingsGroup = new THREE.Group();
  const treesGroup = new THREE.Group();
  const landmarksGroup = new THREE.Group();
  const streetPropsGroup = new THREE.Group();
  const highDetailGroup = new THREE.Group();

  root.add(buildingsGroup, treesGroup, landmarksGroup, streetPropsGroup, highDetailGroup);

  const junctionCenters = new Map<string, { x: number; z: number }>();
  for (const jn of network.junctions) {
    if (jn.is_tls) junctionCenters.set(jn.id, { x: jn.coord[0], z: -jn.coord[1] });
  }
  const nearJunctionCenter = (x: number, z: number, radius: number): boolean => {
    for (const c of junctionCenters.values()) {
      if (Math.hypot(x - c.x, z - c.z) < radius) return true;
    }
    return false;
  };

  const roadSegs: RoadSeg[] = [];
  for (const edgeLanes of lanesByEdge.values()) {
    const lane0 = edgeLanes[0];
    if (!lane0 || lane0.shape.length < 2) continue;
    for (let i = 0; i < lane0.shape.length - 1; i++) {
      roadSegs.push({
        ax: lane0.shape[i][0],
        az: -lane0.shape[i][1],
        bx: lane0.shape[i + 1][0],
        bz: -lane0.shape[i + 1][1],
      });
    }
  }

  const compoundWallGeoms: THREE.BufferGeometry[] = [];
  const parkBenchGeoms: THREE.BufferGeometry[] = [];
  const parkPatchGeoms: THREE.BufferGeometry[] = [];
  const wirePositions: number[] = [];
  const pedestrianGeoms: THREE.BufferGeometry[] = [];

  const treeBanyanPts: PlacementTransform[] = [];
  const treeNeemPts: PlacementTransform[] = [];
  const treePalmPts: PlacementTransform[] = [];
  const lampPts: PlacementTransform[] = [];
  const polePts: PlacementTransform[] = [];
  const shelterPts: PlacementTransform[] = [];
  const teaStallPts: PlacementTransform[] = [];
  const marketStallPts: PlacementTransform[] = [];
  const billboardPts: PlacementTransform[] = [];
  const parkedBikePts: PlacementTransform[] = [];

  const buildingPts: Record<BuildingArchetypeId, PlacementTransform[]> = {
    house_pitched: [],
    house_terrace: [],
    duplex_house: [],
    shophouse: [],
    corner_cafe: [],
    corner_grocery: [],
    medical_clinic: [],
    hospital: [],
    school: [],
    apartment: [],
    apartment_brick: [],
  };

  const shirtPalette = [0xb91c1c, 0x1d4ed8, 0xd97706, 0x047857, 0xe2e8f0, 0x4338ca];

  let lastTintIdx = -1;
  const pickTint = (): number => {
    let idx = Math.floor(rng() * MUTED_WARM_TINTS.length);
    if (idx === lastTintIdx) idx = (idx + 1) % MUTED_WARM_TINTS.length;
    lastTintIdx = idx;
    return MUTED_WARM_TINTS[idx];
  };

  const placedPlots: PlacedPlot[] = [];
  let totalPlots = 0;
  let shophouseCount = 0;

  const clearOfPlots = (x: number, z: number, r: number): boolean => {
    for (const p of placedPlots) {
      if (Math.hypot(x - p.x, z - p.z) < r + p.r) return false;
    }
    return true;
  };

  const neighborArchetypes = (x: number, z: number, radius = 32.0): Set<BuildingArchetypeId> => {
    const blocked = new Set<BuildingArchetypeId>();
    for (const p of placedPlots) {
      if (Math.hypot(x - p.x, z - p.z) < radius) {
        blocked.add(p.archetype);
      }
    }
    return blocked;
  };

  const pickNonRepeating = (
    pool: BuildingArchetypeId[],
    blocked: Set<BuildingArchetypeId>
  ): BuildingArchetypeId => {
    const allowShophouse = shophouseCount < Math.max(2, Math.floor(totalPlots * 0.14));
    const filtered = pool.filter(
      (id) => !blocked.has(id) && (id !== "shophouse" || allowShophouse)
    );
    if (filtered.length > 0) {
      return filtered[Math.floor(rng() * filtered.length)];
    }
    const fallback = (Object.keys(BUILDING_SPECS) as BuildingArchetypeId[]).filter(
      (id) => !blocked.has(id) && (id !== "shophouse" || allowShophouse)
    );
    if (fallback.length > 0) {
      return fallback[Math.floor(rng() * fallback.length)];
    }
    return pool[Math.floor(rng() * pool.length)];
  };

  const placePlot = (
    x: number,
    z: number,
    preferredCategory: "house" | "commercial" | "apartment",
    forcedId?: BuildingArchetypeId,
    forcedRotY?: number
  ): boolean => {
    const blocked = neighborArchetypes(x, z, 32.0);
    const id =
      forcedId ??
      pickNonRepeating(
        preferredCategory === "house"
          ? HOUSE_POOL
          : preferredCategory === "commercial"
          ? COMMERCIAL_POOL
          : APARTMENT_POOL,
        blocked
      );
    const spec = BUILDING_SPECS[id];
    const sc = 0.92 + rng() * 0.16;
    const clearR = spec.radius * sc + 2.2;
    if (!isOffRoad(x, z, clearR) || !clearOfPlots(x, z, spec.radius * sc * 0.92)) {
      return false;
    }
    const rotY = forcedRotY ?? nearestRoadFacingYaw(x, z, roadSegs);
    buildingPts[id].push({ x, y: 0, z, rotY, scale: sc, tint: pickTint() });
    placedPlots.push({ x, z, r: spec.radius * sc * 0.90, archetype: id });
    totalPlots += 1;
    if (id === "shophouse") shophouseCount += 1;
    return true;
  };

  const addPocketPark = (px: number, pz: number) => {
    addColoredBox(parkPatchGeoms, 14.0, 0.06, 12.0, px, 0.03, pz, 0, 0x5c7252);
    addColoredBox(parkBenchGeoms, 2.2, 0.48, 0.65, px - 1.5, 0.28, pz + 1.0, 0, 0x7c5333);
    addColoredBox(parkBenchGeoms, 2.2, 0.48, 0.65, px + 2.2, 0.28, pz - 1.2, Math.PI * 0.5, 0x7c5333);
    treeNeemPts.push({ x: px - 4.0, y: 0, z: pz - 3.0, rotY: rng() * Math.PI * 2, scale: 0.92 });
    treePalmPts.push({ x: px + 4.2, y: 0, z: pz + 2.8, rotY: rng() * Math.PI * 2, scale: 0.90 });
    placedPlots.push({ x: px, z: pz, r: 7.2, archetype: "school" });
    totalPlots += 1;
  };

  const addCompoundWalls = (cx: number, cz: number, hw: number, hd: number) => {
    addColoredBox(compoundWallGeoms, hw * 2, 1.3, 0.35, cx, 0.65, cz - hd, 0, 0xc8b8a4);
    addColoredBox(compoundWallGeoms, hw * 2, 1.3, 0.35, cx, 0.65, cz + hd, 0, 0xc8b8a4);
    addColoredBox(compoundWallGeoms, 0.35, 1.3, hd * 2, cx - hw, 0.65, cz, 0, 0xc8b8a4);
  };

  for (const edgeLanes of lanesByEdge.values()) {
    edgeLanes.sort((a, b) => a.index - b.index);
    const curbLane = edgeLanes[0];
    if (!curbLane || curbLane.shape.length < 2) continue;

    const cleanPts = cleanPolylineXZ(curbLane.shape);
    if (cleanPts.length < 2) continue;
    const sampler = samplePolyline(cleanPts);

    const poleCoords: Array<{ x: number; z: number }> = [];
    for (let s = 28.0; s < sampler.totalLength - 32.0; s += 36.0) {
      const pt = sampler.at(s);
      const curbOff = curbLane.width * 0.5 + 1.1;
      const sx = pt.x + pt.lx * curbOff;
      const sz = pt.z + pt.lz * curbOff;
      if (nearJunctionCenter(sx, sz, 34.0)) continue;

      const faceRoadRot = Math.atan2(-pt.lx, -pt.lz);
      lampPts.push({ x: sx, y: 0.08, z: sz, rotY: faceRoadRot, scale: 0.96 + rng() * 0.08 });

      const px = pt.x + pt.lx * (curbOff + 1.9);
      const pz = pt.z + pt.lz * (curbOff + 1.9);
      if (!nearJunctionCenter(px, pz, 38.0)) {
        polePts.push({ x: px, y: 0.08, z: pz, rotY: Math.atan2(pt.ux, pt.uz) });
        poleCoords.push({ x: px, z: pz });
      }

      if (rng() < 0.42 && !nearJunctionCenter(sx, sz, 38.0)) {
        parkedBikePts.push({
          x: pt.x + pt.lx * (curbOff + 0.7),
          y: 0.08,
          z: pt.z + pt.lz * (curbOff + 0.7),
          rotY: Math.atan2(pt.ux, pt.uz) + (rng() - 0.5) * 0.45,
        });
      }

      if (rng() < 0.55) {
        const pedX = pt.x + pt.lx * (curbOff + 0.75 + rng() * 0.45);
        const pedZ = pt.z + pt.lz * (curbOff + 0.75 + rng() * 0.45);
        const shirtCol = shirtPalette[Math.floor(rng() * shirtPalette.length)];
        addColoredBox(pedestrianGeoms, 0.36, 0.72, 0.24, pedX, 1.05, pedZ, faceRoadRot, shirtCol);
        addColoredBox(pedestrianGeoms, 0.32, 0.68, 0.22, pedX, 0.42, pedZ, faceRoadRot, 0x1e293b);
        addColoredBox(pedestrianGeoms, 0.22, 0.22, 0.22, pedX, 1.54, pedZ, faceRoadRot, 0xd4a373);
      }
    }

    for (let i = 0; i < poleCoords.length - 1; i++) {
      const a = poleCoords[i];
      const b = poleCoords[i + 1];
      if (Math.hypot(b.x - a.x, b.z - a.z) > 48.0) continue;
      for (const wireY of [5.8, 6.25]) {
        const segs = 6;
        for (let k = 0; k < segs; k++) {
          const t0 = k / segs;
          const t1 = (k + 1) / segs;
          const sag0 = 0.55 * Math.sin(Math.PI * t0);
          const sag1 = 0.55 * Math.sin(Math.PI * t1);
          wirePositions.push(
            a.x + (b.x - a.x) * t0, wireY - sag0, a.z + (b.z - a.z) * t0,
            a.x + (b.x - a.x) * t1, wireY - sag1, a.z + (b.z - a.z) * t1
          );
        }
      }
    }

    for (let s = 34.0; s < sampler.totalLength - 34.0; s += 22.0 + rng() * 5.0) {
      const pt = sampler.at(s);
      const setback = curbLane.width * 0.5 + 12.6 + rng() * 3.0;
      const bx = pt.x + pt.lx * setback;
      const bz = pt.z + pt.lz * setback;
      if (nearJunctionCenter(bx, bz, 36.0)) continue;

      const roll = rng();
      if (roll < 0.14 && isOffRoad(bx, bz, 9.0) && clearOfPlots(bx, bz, 7.5)) {
        addPocketPark(bx, bz);
        continue;
      }
      const cat = roll < 0.54 ? "house" : roll < 0.80 ? "commercial" : "apartment";
      const ok = placePlot(bx, bz, cat, undefined, Math.atan2(-pt.lx, -pt.lz));
      if (ok && rng() < 0.45) {
        const tx = bx + pt.ux * 9.8;
        const tz = bz + pt.uz * 9.8;
        if (isOffRoad(tx, tz, 3.6)) {
          const tRoll = rng();
          const tScale = 0.85 + rng() * 0.28;
          if (tRoll < 0.45) treeNeemPts.push({ x: tx, y: 0, z: tz, rotY: rng() * Math.PI * 2, scale: tScale });
          else if (tRoll < 0.78) treePalmPts.push({ x: tx, y: 0, z: tz, rotY: rng() * Math.PI * 2, scale: tScale });
          else treeBanyanPts.push({ x: tx, y: 0, z: tz, rotY: rng() * Math.PI * 2, scale: tScale });
        }
      }
    }
  }

  const bMinX = network.bounds.min_x + 36;
  const bMaxX = network.bounds.max_x - 36;
  const bMinZ = -network.bounds.max_y + 36;
  const bMaxZ = -network.bounds.min_y - 36;
  for (let gx = bMinX; gx <= bMaxX; gx += 38) {
    for (let gz = bMinZ; gz <= bMaxZ; gz += 38) {
      const ix = gx + (rng() - 0.5) * 10;
      const iz = gz + (rng() - 0.5) * 10;
      if (nearJunctionCenter(ix, iz, 42.0)) continue;
      if (!isOffRoad(ix, iz, 10.5) || !clearOfPlots(ix, iz, 8.2)) continue;

      const roll = rng();
      if (roll < 0.16) {
        addPocketPark(ix, iz);
        continue;
      }
      const cat = roll < 0.56 ? "house" : roll < 0.78 ? "commercial" : "apartment";
      placePlot(ix, iz, cat);
    }
  }

  const findClearLandmarkSpot = (
    jx: number,
    jz: number,
    offsets: Array<[number, number]>,
    clearance: number
  ): { x: number; z: number } | null => {
    for (const [dx, dz] of offsets) {
      const tx = jx + dx;
      const tz = jz + dz;
      if (isOffRoad(tx, tz, clearance)) return { x: tx, z: tz };
    }
    return null;
  };

  const quadOffsets = (d: number): Array<[number, number]> => [
    [d, d],
    [-d, d],
    [d, -d],
    [-d, -d],
    [d * 1.35, -d * 0.95],
    [-d * 1.35, d * 0.95],
  ];

  const j1 = junctionCenters.get("J1");
  if (j1) {
    const spot = findClearLandmarkSpot(j1.x, j1.z, quadOffsets(32), 10.0);
    if (spot) {
      for (const [ox, oz, ry] of [
        [-4.2, -2.8, 0.3],
        [4.2, -2.8, -0.3],
        [-4.2, 3.8, 2.6],
        [4.2, 3.8, -2.6],
      ]) {
        marketStallPts.push({ x: spot.x + ox, y: 0, z: spot.z + oz, rotY: ry });
      }
      teaStallPts.push({ x: spot.x, y: 0, z: spot.z + 0.4, rotY: 0 });
    }
  }

  const j2 = junctionCenters.get("J2");
  if (j2) {
    const spot = findClearLandmarkSpot(j2.x, j2.z, quadOffsets(34), 10.0);
    if (spot) {
      placedPlots.push({ x: spot.x, z: spot.z, r: 9.5, archetype: "shophouse" });
      addCompoundWalls(spot.x, spot.z, 8.6, 8.6);
      void loadGlbCached("/models/buildings/temple.glb").then((gltf) => {
        const parts = extractNormalizedParts(gltf.scene, { targetHeight: 12.5 });
        const inst = buildInstancedAsset(parts, [{ x: spot.x, y: 0, z: spot.z, rotY: 0 }]);
        landmarksGroup.add(inst.group);
        track(inst);
      });
    }
    const busSpot = findClearLandmarkSpot(j2.x, j2.z, [[-34, 21], [34, -21]], 4.0);
    if (busSpot) {
      shelterPts.push({ x: busSpot.x, y: 0.08, z: busSpot.z, rotY: 0 });
      teaStallPts.push({ x: busSpot.x - 5.5, y: 0.08, z: busSpot.z, rotY: 0.2 });
    }
  }

  const j3 = junctionCenters.get("J3");
  if (j3) {
    const s1 = findClearLandmarkSpot(j3.x, j3.z, [[36, -36], [-36, 36]], 10.0);
    const s2 = findClearLandmarkSpot(j3.x, j3.z, [[-36, -36], [36, 36]], 10.0);
    const towerSpots = [s1, s2].filter((s): s is { x: number; z: number } => s !== null);
    if (towerSpots.length > 0) {
      for (const sp of towerSpots) placedPlots.push({ x: sp.x, z: sp.z, r: 8.5, archetype: "apartment" });
      void loadGlbCached("/models/buildings/office_tower.glb").then((gltf) => {
        const parts = extractNormalizedParts(gltf.scene, { targetSize: [12.0, 15.0, 10.8] });
        const inst = buildInstancedAsset(
          parts,
          towerSpots.map((sp, i) => ({ x: sp.x, y: 0, z: sp.z, rotY: i * (Math.PI * 0.5) }))
        );
        landmarksGroup.add(inst.group);
        track(inst);
      });
    }
  }

  const j4 = junctionCenters.get("J4");
  if (j4) {
    const spot = findClearLandmarkSpot(j4.x, j4.z, quadOffsets(36), 10.0);
    if (spot) {
      placePlot(spot.x, spot.z, "apartment", "apartment");
      addCompoundWalls(spot.x, spot.z, 8.2, 7.6);
      treeBanyanPts.push({ x: spot.x + 9.2, y: 0, z: spot.z + 7.2, rotY: 0.4, scale: 0.95 });
    }
  }

  const j5 = junctionCenters.get("J5");
  if (j5) {
    const spot = findClearLandmarkSpot(j5.x, j5.z, quadOffsets(33), 9.0);
    if (spot) {
      billboardPts.push({ x: spot.x, y: 0, z: spot.z, rotY: -Math.PI * 0.25 });
      placePlot(spot.x - 11, spot.z + 5, "commercial", "corner_cafe");
      shelterPts.push({ x: spot.x + 7, y: 0.08, z: spot.z - 5, rotY: Math.PI / 2 });
    }
  }

  const j6 = junctionCenters.get("J6");
  if (j6) {
    const hSpot = findClearLandmarkSpot(j6.x, j6.z, [[-36, -36], [36, 36]], 10.0);
    const schSpot = findClearLandmarkSpot(j6.x, j6.z, [[36, -36], [-36, 36]], 10.0);
    if (hSpot) {
      placePlot(hSpot.x, hSpot.z, "commercial", "hospital");
      addCompoundWalls(hSpot.x, hSpot.z, 8.8, 7.2);
    }
    if (schSpot) {
      placePlot(schSpot.x, schSpot.z, "commercial", "school");
    }
  }

  const mergeAndAdd = (
    geoms: THREE.BufferGeometry[],
    mat: THREE.Material,
    target: THREE.Group,
    castShadow: boolean,
    receiveShadow: boolean
  ) => {
    if (geoms.length === 0) return;
    const merged = track(mergeGeometries(geoms, false));
    for (const g of geoms) g.dispose();
    const mesh = new THREE.Mesh(merged, mat);
    mesh.castShadow = castShadow;
    mesh.receiveShadow = receiveShadow;
    target.add(mesh);
  };

  mergeAndAdd(
    compoundWallGeoms,
    track(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.90, metalness: 0.02 })),
    buildingsGroup,
    true,
    true
  );
  mergeAndAdd(
    parkPatchGeoms,
    track(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.96 })),
    treesGroup,
    false,
    true
  );
  mergeAndAdd(
    parkBenchGeoms,
    track(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.85 })),
    streetPropsGroup,
    true,
    true
  );
  mergeAndAdd(
    pedestrianGeoms,
    track(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.8 })),
    highDetailGroup,
    true,
    false
  );

  if (wirePositions.length > 0) {
    const wireGeom = track(new THREE.BufferGeometry());
    wireGeom.setAttribute("position", new THREE.Float32BufferAttribute(wirePositions, 3));
    const wireMat = track(new THREE.LineBasicMaterial({ color: 0x1e293b }));
    highDetailGroup.add(new THREE.LineSegments(wireGeom, wireMat));
  }

  const spawnInstanced = (
    url: string,
    pts: PlacementTransform[],
    options: { targetHeight?: number; targetSize?: [number, number, number] },
    targetGroup: THREE.Group,
    castShadow = true,
    doubleSided = false
  ) => {
    if (pts.length === 0) return;
    void loadGlbCached(url)
      .then((gltf) => {
        const parts = extractNormalizedParts(gltf.scene, {
          ...options,
          doubleSided,
        });
        const inst = buildInstancedAsset(parts, pts, { castShadow, receiveShadow: true });
        targetGroup.add(inst.group);
        track(inst);
      })
      .catch((err) => {
        console.warn(`Failed loading GLB ${url}:`, err);
      });
  };

  for (const id of Object.keys(BUILDING_SPECS) as BuildingArchetypeId[]) {
    const spec = BUILDING_SPECS[id];
    spawnInstanced(spec.url, buildingPts[id], spec.options, buildingsGroup, true);
  }

  spawnInstanced("/models/props/tree_banyan.glb", treeBanyanPts, { targetHeight: 7.8 }, treesGroup, true, true);
  spawnInstanced("/models/props/tree_neem.glb", treeNeemPts, { targetHeight: 6.8 }, treesGroup, true, true);
  spawnInstanced("/models/props/tree_palm.glb", treePalmPts, { targetHeight: 8.2 }, treesGroup, true, true);
  spawnInstanced("/models/props/street_lamp.glb", lampPts, { targetHeight: 7.0 }, streetPropsGroup, false);
  spawnInstanced("/models/props/bus_shelter.glb", shelterPts, { targetHeight: 3.1 }, streetPropsGroup, true);
  spawnInstanced("/models/props/utility_pole.glb", polePts, { targetHeight: 7.2 }, highDetailGroup, false);
  spawnInstanced("/models/props/tea_stall.glb", teaStallPts, { targetHeight: 2.9 }, highDetailGroup, true);
  spawnInstanced("/models/props/market_stall.glb", marketStallPts, { targetHeight: 2.8 }, highDetailGroup, true);
  spawnInstanced("/models/props/billboard.glb", billboardPts, { targetHeight: 7.2 }, highDetailGroup, true);
  spawnInstanced("/models/vehicles/two_wheeler.glb", parkedBikePts, { targetHeight: 1.35 }, highDetailGroup, false);

  const setQuality = (preset: QualityPreset) => {
    if (preset === "low") {
      buildingsGroup.visible = true;
      landmarksGroup.visible = true;
      treesGroup.visible = false;
      streetPropsGroup.visible = false;
      highDetailGroup.visible = false;
    } else if (preset === "medium") {
      buildingsGroup.visible = true;
      landmarksGroup.visible = true;
      treesGroup.visible = true;
      streetPropsGroup.visible = true;
      highDetailGroup.visible = false;
    } else {
      buildingsGroup.visible = true;
      landmarksGroup.visible = true;
      treesGroup.visible = true;
      streetPropsGroup.visible = true;
      highDetailGroup.visible = true;
    }
  };

  return {
    root,
    setQuality,
    dispose: () => {},
  };
}
