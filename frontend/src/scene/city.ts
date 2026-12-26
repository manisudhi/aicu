import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type {
  CorridorJunctionDetail,
  NetworkPayload,
  PedestrianCrossingState,
  PreemptedJunctionInfo,
  QualityPreset,
  SignalState,
  TlsLinkInfo,
} from "../types";
import { buildIndianStreetLife } from "./cityProps";
import {
  buildArcDashedQuads,
  buildMitredRibbon,
  buildStripedKerb3D,
  cleanPolylineXZ,
  loadPbrMaps,
  samplePolyline,
} from "./roadGeometry";

export interface CityBuildResult {
  root: THREE.Group;
  updateSignals: (signals: Record<string, SignalState>) => void;
  updatePedestrianCrossings?: (
    crossings?: Record<string, Record<string, PedestrianCrossingState>>
  ) => void;
  updateAmbulanceRoutes: (
    routes: Record<string, string[]>,
    showCorridorHighlight?: boolean
  ) => void;
  updateCorridorVisuals: (
    corridor?: Record<string, CorridorJunctionDetail>,
    preempted?: Array<PreemptedJunctionInfo | string>
  ) => void;
  updateSpillback: (occupancy: Record<string, number>, activeEdges?: string[]) => void;
  pulseEffects: (nowMs: number) => void;
  setQuality: (preset: QualityPreset) => void;
  getJunctionCenters: () => Map<string, THREE.Vector3>;
  getJunctionRaycastTargets: () => THREE.Object3D[];
  dispose: () => void;
}

interface Segment2D {
  ax: number;
  az: number;
  bx: number;
  bz: number;
  halfW: number;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function distPointToSegSq(
  px: number,
  pz: number,
  ax: number,
  az: number,
  bx: number,
  bz: number
): number {
  const vx = bx - ax;
  const vz = bz - az;
  const wx = px - ax;
  const wz = pz - az;
  const c1 = vx * wx + vz * wz;
  if (c1 <= 0) return wx * wx + wz * wz;
  const c2 = vx * vx + vz * vz;
  if (c2 <= c1) {
    const dx = px - bx;
    const dz = pz - bz;
    return dx * dx + dz * dz;
  }
  const b = c1 / c2;
  const projX = ax + b * vx;
  const projZ = az + b * vz;
  const dx = px - projX;
  const dz = pz - projZ;
  return dx * dx + dz * dz;
}

function makeQuadXZ(
  cx: number,
  cz: number,
  dirX: number,
  dirZ: number,
  lengthAlong: number,
  widthAcross: number,
  y: number
): THREE.BufferGeometry {
  const halfL = lengthAlong * 0.5;
  const halfW = widthAcross * 0.5;
  const lx = dirZ * halfW;
  const lz = -dirX * halfW;
  const fx = dirX * halfL;
  const fz = dirZ * halfL;

  const p0x = cx - fx + lx;
  const p0z = cz - fz + lz;
  const p1x = cx - fx - lx;
  const p1z = cz - fz - lz;
  const p2x = cx + fx + lx;
  const p2z = cz + fz + lz;
  const p3x = cx + fx - lx;
  const p3z = cz + fz - lz;

  const positions = new Float32Array([
    p0x, y, p0z,
    p1x, y, p1z,
    p2x, y, p2z,
    p1x, y, p1z,
    p3x, y, p3z,
    p2x, y, p2z,
  ]);
  const normals = new Float32Array([
    0, 1, 0, 0, 1, 0, 0, 1, 0,
    0, 1, 0, 0, 1, 0, 0, 1, 0,
  ]);
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geom.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
  return geom;
}

function toColoredNonIndexed(
  geom: THREE.BufferGeometry,
  colorHex: number,
  keepUv = false
): THREE.BufferGeometry {
  const nonIdx = geom.index ? geom.toNonIndexed() : geom.clone();
  if (!nonIdx.getAttribute("normal")) {
    nonIdx.computeVertexNormals();
  }
  if (!keepUv && nonIdx.getAttribute("uv")) {
    nonIdx.deleteAttribute("uv");
  }
  const count = nonIdx.getAttribute("position").count;
  const colors = new Float32Array(count * 3);
  const c = new THREE.Color(colorHex);
  for (let i = 0; i < count; i++) {
    colors[i * 3] = c.r;
    colors[i * 3 + 1] = c.g;
    colors[i * 3 + 2] = c.b;
  }
  nonIdx.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  return nonIdx;
}

function ensureUniformVertexColors(geom: THREE.BufferGeometry, colorHex: number): THREE.BufferGeometry {
  const g = geom.index ? geom.toNonIndexed() : geom;
  if (!g.getAttribute("color")) {
    const count = g.getAttribute("position").count;
    const cols = new Float32Array(count * 3);
    const c = new THREE.Color(colorHex);
    for (let i = 0; i < count; i++) {
      cols[i * 3] = c.r;
      cols[i * 3 + 1] = c.g;
      cols[i * 3 + 2] = c.b;
    }
    g.setAttribute("color", new THREE.BufferAttribute(cols, 3));
  }
  return g;
}

function applyWorldPlanarUvs(geom: THREE.BufferGeometry, metersPerTile: number): void {
  const pos = geom.getAttribute("position");
  const uvs = new Float32Array(pos.count * 2);
  for (let i = 0; i < pos.count; i++) {
    uvs[i * 2] = pos.getX(i) / metersPerTile;
    uvs[i * 2 + 1] = -pos.getZ(i) / metersPerTile;
  }
  geom.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
}

export function buildCityScene(
  network: NetworkPayload,
  maxAnisotropy = 4
): CityBuildResult {
  const root = new THREE.Group();
  const disposables: Array<{ dispose: () => void }> = [];
  const track = <T extends { dispose: () => void }>(obj: T): T => {
    disposables.push(obj);
    return obj;
  };

  const cx = network.bounds.center[0];
  const cz = -network.bounds.center[1];
  const spanX = network.bounds.max_x - network.bounds.min_x;
  const spanZ = network.bounds.max_y - network.bounds.min_y;

  // Shared PBR texture maps (1K CC0 Poly Haven)
  const asphaltMaps = loadPbrMaps("/textures/asphalt_02", 1, 1, maxAnisotropy, track);
  const concreteMaps = loadPbrMaps("/textures/concrete_floor_02", 1, 1, maxAnisotropy, track);
  const paverMaps = loadPbrMaps("/textures/brick_pavement_02", 1, 1, maxAnisotropy, track);
  const plasterMaps = loadPbrMaps("/textures/clay_plaster", 1, 1, maxAnisotropy, track);

  // 1. Urban Ground Plane (textured compacted concrete/urban earth, zero empty void)
  const groundW = spanX + 900;
  const groundD = spanZ + 900;
  const groundGeom = track(new THREE.PlaneGeometry(groundW, groundD));
  groundGeom.rotateX(-Math.PI / 2);
  const uvAttr = groundGeom.getAttribute("uv");
  for (let i = 0; i < uvAttr.count; i++) {
    uvAttr.setXY(i, (uvAttr.getX(i) * groundW) / 26.0, (uvAttr.getY(i) * groundD) / 26.0);
  }
  const groundMat = track(
    new THREE.MeshStandardMaterial({
      color: 0x9b907f,
      map: concreteMaps.map,
      normalMap: concreteMaps.normalMap,
      normalScale: new THREE.Vector2(0.55, 0.55),
      roughnessMap: concreteMaps.roughnessMap,
      roughness: 0.94,
      metalness: 0.02,
    })
  );
  const groundMesh = new THREE.Mesh(groundGeom, groundMat);
  groundMesh.position.set(cx, -0.04, cz);
  groundMesh.receiveShadow = true;
  root.add(groundMesh);

  // Spatial collision structures from /network shapes
  const roadSegments: Segment2D[] = [];
  const junctionZones: Array<{ x: number; z: number; r: number }> = [];

  const sidewalkGeoms: THREE.BufferGeometry[] = [];
  const asphaltGeoms: THREE.BufferGeometry[] = [];
  const wearPatchGeoms: THREE.BufferGeometry[] = [];
  const whiteMarkGeoms: THREE.BufferGeometry[] = [];
  const yellowMarkGeoms: THREE.BufferGeometry[] = [];
  const kerbGeoms: THREE.BufferGeometry[] = [];
  const medianPlantGeoms: THREE.BufferGeometry[] = [];
  const urbanPadGeoms: THREE.BufferGeometry[] = [];
  const parkLotGeoms: THREE.BufferGeometry[] = [];
  const earthLotGeoms: THREE.BufferGeometry[] = [];

  const lanesByEdge = new Map<string, typeof network.lanes>();
  const laneRng = mulberry32(84219);
  for (const lane of network.lanes) {
    if (lane.is_sidewalk || lane.width <= 2.5) continue;
    const arr = lanesByEdge.get(lane.edge_id) ?? [];
    arr.push(lane);
    lanesByEdge.set(lane.edge_id, arr);

    for (let i = 0; i < lane.shape.length - 1; i++) {
      roadSegments.push({
        ax: lane.shape[i][0],
        az: -lane.shape[i][1],
        bx: lane.shape[i + 1][0],
        bz: -lane.shape[i + 1][1],
        halfW: lane.width * 0.5,
      });
    }

    const visualStrips = lane.width >= 6.0 ? Math.max(2, Math.round(lane.width / 3.5)) : 1;
    const stripW = lane.width / visualStrips;
    for (let si = 0; si < visualStrips; si++) {
      const stripOffset = visualStrips > 1 ? (lane.width * 0.5) - (si + 0.5) * stripW : 0.0;
      const laneGeom = buildMitredRibbon(lane.shape, stripW + 0.04, 0.0, {
        offsetLeft: stripOffset,
        uScale: 1.0,
        vScale: 1.0 / 11.0,
        tyreTrackShading: true,
        baseColorHex: 0x8a9099,
        seedOffset: (laneRng() + si * 0.37) * 40.0,
      });
      if (laneGeom) asphaltGeoms.push(laneGeom);
    }

    // Subtle worn asphalt patches along curve segments
    const cleanPts = cleanPolylineXZ(lane.shape);
    if (cleanPts.length >= 2) {
      const sampler = samplePolyline(cleanPts);
      for (let s = 18.0; s < sampler.totalLength - 18.0; s += 34.0 + laneRng() * 28.0) {
        if (laneRng() > 0.55) continue;
        const p = sampler.at(s);
        const patch = makeQuadXZ(
          p.x + p.lx * (laneRng() - 0.5) * 0.9,
          p.z + p.lz * (laneRng() - 0.5) * 0.9,
          p.ux,
          p.uz,
          3.2 + laneRng() * 3.0,
          0.9 + laneRng() * 0.5,
          0.004
        );
        wearPatchGeoms.push(toColoredNonIndexed(patch, laneRng() > 0.5 ? 0x1e2024 : 0x2a2d32));
        patch.dispose();
      }
    }
  }

  // Junction polygons (world-space PBR asphalt UVs + uniform color matching lanes)
  for (const jn of network.junctions) {
    let maxR = 8;
    const jx = jn.coord[0];
    const jz = -jn.coord[1];
    const shape = new THREE.Shape();
    jn.shape.forEach(([x, y], idx) => {
      if (idx === 0) shape.moveTo(x, y);
      else shape.lineTo(x, y);
      const r = Math.hypot(x - jx, -y - jz);
      if (r > maxR) maxR = r;
    });
    shape.closePath();
    junctionZones.push({ x: jx, z: jz, r: maxR });

    const jGeomRaw = new THREE.ShapeGeometry(shape);
    jGeomRaw.rotateX(-Math.PI / 2);
    jGeomRaw.translate(0, 0.002, 0);
    const jGeom = jGeomRaw.toNonIndexed();
    jGeomRaw.dispose();
    applyWorldPlanarUvs(jGeom, 11.0);
    asphaltGeoms.push(ensureUniformVertexColors(jGeom, 0x7c828b));
  }

  // Lane markings, raised striped kerbs, textured footpaths & median planting along curves
  const seenMedianCorridors = new Set<string>();
  for (const edgeLanes of lanesByEdge.values()) {
    edgeLanes.sort((a, b) => a.index - b.index);
    const maxLaneIdx = edgeLanes.length - 1;
    const curbLane = edgeLanes[0];
    const medLane = edgeLanes[maxLaneIdx];

    if (curbLane && curbLane.shape.length >= 2) {
      const curbOffset = curbLane.width * 0.5 + 0.14;
      const kerb = buildStripedKerb3D(
        curbLane.shape,
        curbOffset,
        0.24,
        0.16,
        1.6,
        0x1d2128,
        0xd99b16,
        1.5,
        1.5
      );
      if (kerb) kerbGeoms.push(kerb);

      const footpathOffset = curbLane.width * 0.5 + 1.31;
      const fpRibbon = buildMitredRibbon(curbLane.shape, 2.1, 0.08, {
        offsetLeft: footpathOffset,
        uScale: 0.6,
        vScale: 1.0 / 5.5,
      });
      if (fpRibbon) sidewalkGeoms.push(fpRibbon);
    }

    // Arc-length dashed white dividers & curved yellow median border
    for (let li = 0; li < edgeLanes.length; li++) {
      const lane = edgeLanes[li];
      if (lane.shape.length < 2) continue;

      // Dashed faded-white divider between adjacent visual/SUMO lanes on same carriageway
      if (li < maxLaneIdx) {
        const dashed = buildArcDashedQuads(
          lane.shape,
          -lane.width * 0.5,
          3.0,
          4.5,
          0.13,
          0.015,
          4.0,
          6.0
        );
        if (dashed) whiteMarkGeoms.push(dashed);
      } else if (edgeLanes.length === 1 && lane.width >= 6.0) {
        const virtualLanes = Math.max(2, Math.round(lane.width / 3.5));
        const subW = lane.width / virtualLanes;
        for (let vi = 1; vi < virtualLanes; vi++) {
          const dashed = buildArcDashedQuads(
            lane.shape,
            lane.width * 0.5 - vi * subW,
            3.0,
            4.5,
            0.13,
            0.015,
            4.0,
            6.0
          );
          if (dashed) whiteMarkGeoms.push(dashed);
        }
      }

      // Continuous faded-yellow median line along the inner (right) edge of rightmost lane
      if (li === maxLaneIdx) {
        const yellowRibbon = buildMitredRibbon(lane.shape, 0.15, 0.016, {
          offsetLeft: -lane.width * 0.5 + 0.09,
          uScale: 1.0,
          vScale: 0.1,
        });
        if (yellowRibbon) {
          yellowRibbon.deleteAttribute("uv");
          yellowMarkGeoms.push(yellowRibbon);
        }
      }

      // Stop line + zebra crosswalk on incoming lanes to TLS (last 60m is straight)
      if (lane.is_incoming_to_tls) {
        const cleanPts = cleanPolylineXZ(lane.shape);
        if (cleanPts.length >= 2) {
          const a = cleanPts[cleanPts.length - 2];
          const b = cleanPts[cleanPts.length - 1];
          const dx = b.x - a.x;
          const dz = b.z - a.z;
          const segLen = Math.hypot(dx, dz);
          if (segLen > 0.5) {
            const ux = dx / segLen;
            const uz = dz / segLen;
            const lx = uz;
            const lz = -ux;

            const stopX = b.x - ux * 0.45;
            const stopZ = b.z - uz * 0.45;
            whiteMarkGeoms.push(
              makeQuadXZ(stopX, stopZ, ux, uz, 0.45, lane.width - 0.35, 0.018)
            );
            const cwX = b.x + ux * 1.4;
            const cwZ = b.z + uz * 1.4;
            const stripeCount = Math.max(3, Math.round(lane.width / 1.15));
            const stepW = lane.width / stripeCount;
            for (let s = 0; s < stripeCount; s++) {
              const off = (s - (stripeCount - 1) * 0.5) * stepW;
              whiteMarkGeoms.push(
                makeQuadXZ(cwX + lx * off, cwZ + lz * off, ux, uz, 2.1, 0.40, 0.017)
              );
            }
          }
        }
      }
    }

    // Median strip kerb (black/white) + planted shrubs between opposing carriageways (once per corridor)
    if (medLane && medLane.shape.length >= 2 && !medLane.is_pocket) {
      const pairKey = [medLane.from_node, medLane.to_node].sort().join("--");
      if (!seenMedianCorridors.has(pairKey)) {
        seenMedianCorridors.add(pairKey);
        // Median sits just inside rightmost edge of main lane
        const medOffset = -medLane.width * 0.5 - 0.05;
        const medKerb = buildStripedKerb3D(
          medLane.shape,
          medOffset,
          0.38,
          0.14,
          1.8,
          0x22262e,
          0xc8cfd8,
          52.0,
          18.0
        );
        if (medKerb) kerbGeoms.push(medKerb);

        // Low planted shrubs every 14m along median away from junctions/pockets
        const cleanMed = cleanPolylineXZ(medLane.shape);
        if (cleanMed.length >= 2) {
          const sampler = samplePolyline(cleanMed);
          for (let s = 56.0; s < sampler.totalLength - 22.0; s += 14.0) {
            const pt = sampler.at(s);
            const mx = pt.x + pt.lx * medOffset;
            const mz = pt.z + pt.lz * medOffset;
            const bush = new THREE.BoxGeometry(0.45, 0.42, 1.8);
            bush.rotateY(Math.atan2(pt.ux, pt.uz));
            bush.translate(mx, 0.34, mz);
            medianPlantGeoms.push(toColoredNonIndexed(bush, s % 28 < 14 ? 0x2d6a3e : 0x3b7d48));
            bush.dispose();
          }
        }
      }
    }
  }

  const addMergedStdLayer = (
    geoms: THREE.BufferGeometry[],
    mat: THREE.Material,
    receiveShadow: boolean,
    castShadow: boolean,
    targetGroup: THREE.Group = root
  ) => {
    if (geoms.length === 0) return null;
    const normalized = geoms.map((g) => (g.index ? g.toNonIndexed() : g));
    const merged = track(mergeGeometries(normalized, false));
    for (const g of geoms) g.dispose();
    const mesh = new THREE.Mesh(merged, mat);
    mesh.receiveShadow = receiveShadow;
    mesh.castShadow = castShadow;
    targetGroup.add(mesh);
    return mesh;
  };

  // Asphalt PBR material (with vertexColors for tyre-track darkening)
  const asphaltMat = track(
    new THREE.MeshStandardMaterial({
      vertexColors: true,
      map: asphaltMaps.map,
      normalMap: asphaltMaps.normalMap,
      normalScale: new THREE.Vector2(0.85, 0.85),
      roughnessMap: asphaltMaps.roughnessMap,
      roughness: 0.92,
      metalness: 0.04,
    })
  );
  addMergedStdLayer(asphaltGeoms, asphaltMat, true, false, root);

  const wearMat = track(
    new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.97,
      metalness: 0.0,
    })
  );
  addMergedStdLayer(wearPatchGeoms, wearMat, true, false, root);

  // Footpaths PBR brick pavement
  const footpathGroup = new THREE.Group();
  root.add(footpathGroup);
  const footpathMat = track(
    new THREE.MeshStandardMaterial({
      color: 0xb6afa3,
      map: paverMaps.map,
      normalMap: paverMaps.normalMap,
      normalScale: new THREE.Vector2(0.75, 0.75),
      roughnessMap: paverMaps.roughnessMap,
      roughness: 0.90,
      metalness: 0.03,
    })
  );
  addMergedStdLayer(sidewalkGeoms, footpathMat, true, false, footpathGroup);

  // Faded paint road markings (never pure white)
  const whitePaintMat = track(
    new THREE.MeshStandardMaterial({ color: 0xcbd2dc, roughness: 0.82, metalness: 0.02 })
  );
  const yellowPaintMat = track(
    new THREE.MeshStandardMaterial({ color: 0xcfa32b, roughness: 0.82, metalness: 0.02 })
  );
  addMergedStdLayer(whiteMarkGeoms, whitePaintMat, true, false, root);
  addMergedStdLayer(yellowMarkGeoms, yellowPaintMat, true, false, root);

  // 3D striped kerbs & median planting
  const kerbMat = track(
    new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.85,
      metalness: 0.04,
    })
  );
  addMergedStdLayer(kerbGeoms, kerbMat, true, true, footpathGroup);

  const medianPlantMat = track(
    new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.90,
      metalness: 0.0,
    })
  );
  addMergedStdLayer(medianPlantGeoms, medianPlantMat, true, true, footpathGroup);

  const routeHighlightGroup = new THREE.Group();
  root.add(routeHighlightGroup);
  const routeHighlightMat = track(
    new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.20,
      depthWrite: false,
    })
  );
  const edgeRouteMeshes = new Map<string, THREE.Mesh>();
  for (const [edgeId, edgeLanes] of lanesByEdge.entries()) {
    const parts: THREE.BufferGeometry[] = [];
    for (const lane of edgeLanes) {
      const g = buildMitredRibbon(lane.shape, lane.width * 0.92, 0.035);
      if (g) {
        g.deleteAttribute("uv");
        parts.push(g);
      }
    }
    if (parts.length === 0) continue;
    const merged = track(mergeGeometries(parts, false));
    for (const p of parts) p.dispose();
    const mesh = new THREE.Mesh(merged, routeHighlightMat);
    mesh.visible = false;
    routeHighlightGroup.add(mesh);
    edgeRouteMeshes.set(edgeId, mesh);
  }

  // 2. Traffic Signal Poles & Per-Link Lamps (unchanged contract & visibility)
  const poleGeoms: THREE.BufferGeometry[] = [];
  const housingGeoms: THREE.BufferGeometry[] = [];

  const greenLampMat = track(
    new THREE.MeshStandardMaterial({
      color: 0x4ade80,
      emissive: 0x22c55e,
      emissiveIntensity: 2.2,
      roughness: 0.25,
      side: THREE.DoubleSide,
    })
  );
  const yellowLampMat = track(
    new THREE.MeshStandardMaterial({
      color: 0xfbbf24,
      emissive: 0xf59e0b,
      emissiveIntensity: 2.2,
      roughness: 0.25,
      side: THREE.DoubleSide,
    })
  );
  const redLampMat = track(
    new THREE.MeshStandardMaterial({
      color: 0xf87171,
      emissive: 0xef4444,
      emissiveIntensity: 2.2,
      roughness: 0.25,
      side: THREE.DoubleSide,
    })
  );

  const discGeom = track(new THREE.CircleGeometry(0.34, 16));
  const arrowShape = new THREE.Shape();
  arrowShape.moveTo(-0.26, -0.10);
  arrowShape.lineTo(0.06, -0.10);
  arrowShape.lineTo(0.06, -0.24);
  arrowShape.lineTo(0.30, 0.0);
  arrowShape.lineTo(0.06, 0.24);
  arrowShape.lineTo(0.06, 0.10);
  arrowShape.lineTo(-0.26, 0.10);
  arrowShape.closePath();
  const arrowGeom = track(new THREE.ShapeGeometry(arrowShape));

  const lampRefs: Array<{
    jid: string;
    index: number;
    mesh: THREE.Mesh;
  }> = [];

  const pedRefs: Array<{
    jid: string;
    arm: string;
    lampMesh: THREE.Mesh;
    barMesh: THREE.Mesh;
  }> = [];
  const pedLampGeom = track(new THREE.BoxGeometry(0.42, 0.42, 0.18));

  for (const jid of network.junctions_order) {
    const links: TlsLinkInfo[] = network.tls_links[jid] ?? [];
    const byApproach = new Map<string, TlsLinkInfo[]>();
    for (const link of links) {
      const edgeId = link.from_lane.replace(/_\d+$/, "");
      const arr = byApproach.get(edgeId) ?? [];
      arr.push(link);
      byApproach.set(edgeId, arr);
    }

    for (const appLinks of byApproach.values()) {
      appLinks.sort((a, b) => a.from_lane.localeCompare(b.from_lane));
      const curbLink = appLinks[0];
      const ux = curbLink.dir_vec[0];
      const uz = -curbLink.dir_vec[1];
      const lx = uz;
      const lz = -ux;

      const postX = curbLink.stop_pos[0] - ux * 1.4 + lx * (curbLink.lane_width * 0.5 + 1.1);
      const postZ = -curbLink.stop_pos[1] - uz * 1.4 + lz * (curbLink.lane_width * 0.5 + 1.1);

      const post = new THREE.CylinderGeometry(0.14, 0.17, 6.0, 8);
      post.translate(postX, 3.0, postZ);
      poleGeoms.push(post.toNonIndexed());

      const armSpan =
        (curbLink.lane_width >= 6.0 ? curbLink.lane_width : curbLink.lane_width * 3.0) + 1.0;
      const armCx = postX - lx * (armSpan * 0.5);
      const armCz = postZ - lz * (armSpan * 0.5);
      const arm = new THREE.BoxGeometry(armSpan, 0.16, 0.16);
      const yaw = Math.atan2(ux, uz);
      arm.rotateY(yaw);
      arm.translate(armCx, 5.85, armCz);
      poleGeoms.push(arm.toNonIndexed());

      const isSingleWideStrip = curbLink.lane_width >= 6.0;
      const wideHeadOffsetByDir: Record<string, number> = { l: 3.1, s: 0.0, r: -3.1 };
      const laneOffsets = new Map<string, number>();
      for (const link of appLinks) {
        const laneCount = laneOffsets.get(link.from_lane) ?? 0;
        laneOffsets.set(link.from_lane, laneCount + 1);

        const baseX = link.stop_pos[0] - ux * 1.4;
        const baseZ = -link.stop_pos[1] - uz * 1.4;
        const latOff = isSingleWideStrip
          ? (wideHeadOffsetByDir[link.direction] ?? (laneCount - 1) * -3.0)
          : laneCount === 0
          ? 0.0
          : -0.72;
        const headX = baseX + lx * latOff;
        const headZ = baseZ + lz * latOff;
        const headY = link.direction === "r" ? 4.85 : 5.3;

        const box = new THREE.BoxGeometry(0.76, 0.76, 0.34);
        box.rotateY(yaw);
        box.translate(headX, headY, headZ);
        housingGeoms.push(box.toNonIndexed());

        const lampGeom = link.direction === "r" ? arrowGeom : discGeom;
        const lampFront = new THREE.Mesh(lampGeom, redLampMat);
        lampFront.position.set(headX - ux * 0.20, headY, headZ - uz * 0.20);
        lampFront.rotation.y = Math.atan2(-ux, -uz);
        root.add(lampFront);
        lampRefs.push({ jid, index: link.index, mesh: lampFront });

        const lampBack = new THREE.Mesh(lampGeom, redLampMat);
        lampBack.position.set(headX + ux * 0.20, headY, headZ + uz * 0.20);
        lampBack.rotation.y = Math.atan2(ux, uz);
        root.add(lampBack);
        lampRefs.push({ jid, index: link.index, mesh: lampBack });
      }
    }

    // 2b. V2 Pedestrian Crossing Signal Posts & Status Strips at each crosswalk
    const jPeds = network.pedestrian_crossings?.[jid] ?? [];
    for (const pc of jPeds) {
      if (!pc.shape || pc.shape.length < 2) continue;
      const p0x = pc.shape[0][0];
      const p0z = -pc.shape[0][1];
      const p1x = pc.shape[pc.shape.length - 1][0];
      const p1z = -pc.shape[pc.shape.length - 1][1];
      const midX = 0.5 * (p0x + p1x);
      const midZ = 0.5 * (p0z + p1z);
      const dx = p1x - p0x;
      const dz = p1z - p0z;
      const span = Math.max(2.0, Math.hypot(dx, dz));
      const yawP = Math.atan2(dx, dz);

      const postGeom = new THREE.CylinderGeometry(0.07, 0.08, 2.75, 8);
      postGeom.translate(p0x, 1.38, p0z);
      poleGeoms.push(postGeom.toNonIndexed());

      const pedLamp = new THREE.Mesh(pedLampGeom, redLampMat);
      pedLamp.position.set(p0x, 2.65, p0z);
      pedLamp.rotation.y = yawP;
      root.add(pedLamp);

      const barMat = track(
        new THREE.MeshBasicMaterial({
          color: 0xef4444,
          transparent: true,
          opacity: 0.26,
          depthWrite: false,
        })
      );
      const barGeom = track(new THREE.PlaneGeometry(0.45, Math.max(1.0, span * 0.88)));
      barGeom.rotateX(-Math.PI / 2);
      const barMesh = new THREE.Mesh(barGeom, barMat);
      barMesh.position.set(midX, 0.022, midZ);
      barMesh.rotation.y = yawP;
      root.add(barMesh);

      pedRefs.push({ jid, arm: pc.arm, lampMesh: pedLamp, barMesh });
    }
  }

  const poleMat = track(new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.55, metalness: 0.25 }));
  const housingMat = track(new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.6, metalness: 0.1 }));
  for (const g of poleGeoms) g.deleteAttribute("uv");
  for (const g of housingGeoms) g.deleteAttribute("uv");
  addMergedStdLayer(poleGeoms, poleMat, false, false, root);
  addMergedStdLayer(housingGeoms, housingMat, false, false, root);

  // 3. Urban Land Parcels (plazas, compounds, compacted earth, neighborhood parks) + Indian Street Life
  const groundLotsGroup = new THREE.Group();
  root.add(groundLotsGroup);

  const isOffRoad = (px: number, pz: number, clearance: number): boolean => {
    for (const jz of junctionZones) {
      if (Math.hypot(px - jz.x, pz - jz.z) < jz.r + clearance) {
        return false;
      }
    }
    for (const seg of roadSegments) {
      const lim = seg.halfW + clearance;
      if (distPointToSegSq(px, pz, seg.ax, seg.az, seg.bx, seg.bz) < lim * lim) {
        return false;
      }
    }
    return true;
  };

  const rng = mulberry32(202603);
  const minX = network.bounds.min_x + 25;
  const maxX = network.bounds.max_x - 25;
  const minZ = -network.bounds.max_y + 25;
  const maxZ = -network.bounds.min_y - 25;

  for (let gx = minX; gx <= maxX; gx += 40) {
    for (let gz = minZ; gz <= maxZ; gz += 40) {
      const lotW = 34.0 + rng() * 5.0;
      const lotD = 34.0 + rng() * 5.0;
      const lotClear = Math.hypot(lotW, lotD) * 0.5 + 3.2;
      if (isOffRoad(gx, gz, lotClear)) {
        const roll = rng();
        if (roll < 0.18) {
          const park = new THREE.BoxGeometry(lotW, 0.04, lotD);
          park.translate(gx, 0.004, gz);
          parkLotGeoms.push(toColoredNonIndexed(park, rng() > 0.5 ? 0x627358 : 0x6a785f));
          park.dispose();
        } else if (roll < 0.72) {
          const pad = new THREE.BoxGeometry(lotW, 0.05, lotD);
          pad.translate(gx, 0.008, gz);
          const padNon = pad.toNonIndexed();
          pad.dispose();
          applyWorldPlanarUvs(padNon, 9.0);
          urbanPadGeoms.push(padNon);
        } else {
          const earth = new THREE.BoxGeometry(lotW, 0.03, lotD);
          earth.translate(gx, 0.002, gz);
          earthLotGeoms.push(toColoredNonIndexed(earth, rng() > 0.5 ? 0x9b8d7a : 0x918371));
          earth.dispose();
        }
      }
    }
  }

  addMergedStdLayer(urbanPadGeoms, footpathMat, true, false, groundLotsGroup);
  addMergedStdLayer(
    parkLotGeoms,
    track(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.94 })),
    true,
    false,
    groundLotsGroup
  );
  addMergedStdLayer(
    earthLotGeoms,
    track(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.97 })),
    true,
    false,
    groundLotsGroup
  );

  const streetLife = buildIndianStreetLife(
    network,
    lanesByEdge,
    isOffRoad,
    plasterMaps,
    rng,
    track
  );
  root.add(streetLife.root);

  const updateSignals = (signals: Record<string, SignalState>) => {
    for (const ref of lampRefs) {
      const sig = signals[ref.jid];
      if (!sig || ref.index >= sig.state.length) continue;
      const ch = sig.state[ref.index];
      if (ch === "G" || ch === "g") {
        ref.mesh.material = greenLampMat;
      } else if (ch === "y" || ch === "Y") {
        ref.mesh.material = yellowLampMat;
      } else {
        ref.mesh.material = redLampMat;
      }
    }
  };

  const updatePedestrianCrossings = (
    crossings?: Record<string, Record<string, PedestrianCrossingState>>
  ) => {
    if (!crossings || pedRefs.length === 0) return;
    for (const ref of pedRefs) {
      const st = crossings[ref.jid]?.[ref.arm];
      if (!st) continue;
      const mode = String(st.mode ?? "DONT_WALK");
      const occ = Boolean(st.occupied);
      const barMat = ref.barMesh.material as THREE.MeshBasicMaterial;
      if (mode === "WALK") {
        ref.lampMesh.material = greenLampMat;
        barMat.color.setHex(0x22c55e);
        barMat.opacity = occ ? 0.55 : 0.35;
      } else if (mode === "CLEARANCE") {
        ref.lampMesh.material = yellowLampMat;
        barMat.color.setHex(0xf59e0b);
        barMat.opacity = occ ? 0.62 : 0.38;
      } else {
        ref.lampMesh.material = redLampMat;
        barMat.color.setHex(occ ? 0xf59e0b : 0xef4444);
        barMat.opacity = occ ? 0.45 : 0.14;
      }
    }
  };

  const setQuality = (preset: QualityPreset) => {
    footpathGroup.visible = preset !== "low";
    streetLife.setQuality(preset);
  };

  const updateAmbulanceRoutes = (
    routes: Record<string, string[]>,
    showCorridorHighlight = false
  ) => {
    if (!showCorridorHighlight) {
      for (const mesh of edgeRouteMeshes.values()) {
        mesh.visible = false;
      }
      return;
    }
    const activeEdges = new Set<string>();
    for (const edgeList of Object.values(routes)) {
      for (const eid of edgeList) {
        activeEdges.add(eid);
      }
    }
    for (const [eid, mesh] of edgeRouteMeshes.entries()) {
      mesh.visible = activeEdges.has(eid);
    }
  };

  const spillbackMeshes = new Map<string, THREE.Mesh>();
  for (const [edgeId, lanes] of lanesByEdge.entries()) {
    const lane = lanes[0];
    if (!lane || lane.shape.length < 2) continue;
    const geom = buildMitredRibbon(lane.shape, Math.max(2.4, lane.width * lanes.length * 0.92), 0.025, {
      uScale: 1, vScale: 1 / 11, tyreTrackShading: false, baseColorHex: 0xff3b30, seedOffset: 0,
    });
    if (!geom) continue;
    const mat = track(new THREE.MeshBasicMaterial({ color: 0x22c55e, transparent: true, opacity: 0, depthWrite: false }));
    const mesh = new THREE.Mesh(geom, mat);
    mesh.visible = false;
    root.add(mesh);
    spillbackMeshes.set(edgeId, mesh);
  }
  const updateSpillback = (occupancy: Record<string, number>, activeEdges: string[] = []) => {
    const active = new Set(activeEdges);
    for (const [edgeId, mesh] of spillbackMeshes.entries()) {
      const value = Math.max(0, Math.min(1, Number(occupancy[edgeId] ?? 0)));
      const mat = mesh.material as THREE.MeshBasicMaterial;
      mat.color.set(value >= 0.88 ? 0xef4444 : value >= 0.7 ? 0xf59e0b : 0x22c55e);
      mat.opacity = value >= 0.45 ? 0.18 + value * 0.35 : 0;
      mesh.visible = value >= 0.45 || active.has(edgeId);
    }
  };

  type BeaconMode = "idle" | "watch" | "pre_clear" | "priority";
  interface JunctionBeacon {
    mode: BeaconMode;
    outerRing: THREE.Mesh;
    innerRing: THREE.Mesh;
    outerMat: THREE.MeshBasicMaterial;
    innerMat: THREE.MeshBasicMaterial;
    chevronMat: THREE.MeshBasicMaterial;
    ewChevrons: [THREE.Mesh, THREE.Mesh];
    nsChevrons: [THREE.Mesh, THREE.Mesh];
  }

  const beaconGroup = new THREE.Group();
  root.add(beaconGroup);

  const beaconOuterGeom = track(new THREE.RingGeometry(16.6, 17.6, 48));
  beaconOuterGeom.rotateX(-Math.PI / 2);
  const beaconInnerGeom = track(new THREE.RingGeometry(15.2, 15.9, 48));
  beaconInnerGeom.rotateX(-Math.PI / 2);

  const chevronShape = new THREE.Shape();
  chevronShape.moveTo(0, 1.15);
  chevronShape.lineTo(1.45, -0.55);
  chevronShape.lineTo(0.85, -0.95);
  chevronShape.lineTo(0, -0.15);
  chevronShape.lineTo(-0.85, -0.95);
  chevronShape.lineTo(-1.45, -0.55);
  chevronShape.closePath();
  const beaconChevronGeom = track(new THREE.ShapeGeometry(chevronShape));
  beaconChevronGeom.rotateX(-Math.PI / 2);

  const junctionBeacons = new Map<string, JunctionBeacon>();
  const junctionCentersMap = new Map<string, THREE.Vector3>();
  const junctionHitTargets: THREE.Object3D[] = [];
  const jHitGeom = track(new THREE.CylinderGeometry(18, 18, 0.6, 16));
  const jHitMat = track(
    new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false })
  );

  for (const jn of network.junctions) {
    if (!jn.is_tls) continue;
    const jx = jn.coord[0];
    const jz = -jn.coord[1];
    const pos = new THREE.Vector3(jx, 0.3, jz);
    junctionCentersMap.set(jn.id, pos);
    const hitMesh = new THREE.Mesh(jHitGeom, jHitMat);
    hitMesh.position.copy(pos);
    hitMesh.userData.junctionId = jn.id;
    root.add(hitMesh);
    junctionHitTargets.push(hitMesh);

    const outerMat = track(
      new THREE.MeshBasicMaterial({
        color: 0x14b8a6,
        transparent: true,
        opacity: 0,
        depthWrite: false,
        side: THREE.DoubleSide,
      })
    );
    const innerMat = track(
      new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0,
        depthWrite: false,
        side: THREE.DoubleSide,
      })
    );
    const chevronMat = track(
      new THREE.MeshBasicMaterial({
        color: 0x22d3ee,
        transparent: true,
        opacity: 0,
        depthWrite: false,
        side: THREE.DoubleSide,
      })
    );

    const outerRing = new THREE.Mesh(beaconOuterGeom, outerMat);
    outerRing.position.set(jx, 0.07, jz);
    outerRing.visible = false;

    const innerRing = new THREE.Mesh(beaconInnerGeom, innerMat);
    innerRing.position.set(jx, 0.072, jz);
    innerRing.visible = false;

    const makeChevron = (ox: number, oz: number, rotY: number) => {
      const m = new THREE.Mesh(beaconChevronGeom, chevronMat);
      m.position.set(jx + ox, 0.075, jz + oz);
      m.rotation.y = rotY;
      m.visible = false;
      return m;
    };

    const westChevron = makeChevron(-19.0, 0, -Math.PI / 2);
    const eastChevron = makeChevron(19.0, 0, Math.PI / 2);
    const northChevron = makeChevron(0, -19.0, Math.PI);
    const southChevron = makeChevron(0, 19.0, 0);

    beaconGroup.add(
      outerRing,
      innerRing,
      westChevron,
      eastChevron,
      northChevron,
      southChevron
    );

    junctionBeacons.set(jn.id, {
      mode: "idle",
      outerRing,
      innerRing,
      outerMat,
      innerMat,
      chevronMat,
      ewChevrons: [westChevron, eastChevron],
      nsChevrons: [northChevron, southChevron],
    });
  }

  const updateCorridorVisuals = (
    corridor: Record<string, CorridorJunctionDetail> = {},
    preempted: Array<PreemptedJunctionInfo | string> = []
  ) => {
    const preemptedSet = new Set<string>();
    for (const item of preempted) {
      preemptedSet.add(typeof item === "string" ? item : item.junction_id);
    }

    for (const [jid, beacon] of junctionBeacons.entries()) {
      const detail = corridor[jid];
      const isPriority = Boolean(detail?.direct) || preemptedSet.has(jid);
      const forced = detail?.forced ?? null;
      const isPreClear = !isPriority && forced !== null;
      const isWatch = !isPriority && !isPreClear && (detail?.requests?.length ?? 0) > 0;

      const showW = isPreClear && (forced === 0 || forced === 2 || forced === 7);
      const showE = isPreClear && (forced === 0 || forced === 2 || forced === 5);
      const showN = isPreClear && (forced === 1 || forced === 3 || forced === 4);
      const showS = isPreClear && (forced === 1 || forced === 3 || forced === 6);
      beacon.ewChevrons[0].visible = showW;
      beacon.ewChevrons[1].visible = showE;
      beacon.nsChevrons[0].visible = showN;
      beacon.nsChevrons[1].visible = showS;

      if (isPriority) {
        beacon.mode = "priority";
        beacon.outerMat.color.setHex(0xef4444);
        beacon.innerMat.color.setHex(0xf59e0b);
        beacon.outerMat.opacity = 0.72;
        beacon.innerMat.opacity = 0.52;
        beacon.outerRing.visible = true;
        beacon.innerRing.visible = true;
      } else if (isPreClear) {
        beacon.mode = "pre_clear";
        beacon.outerMat.color.setHex(0x22d3ee);
        beacon.innerMat.color.setHex(0x38bdf8);
        beacon.chevronMat.color.setHex(0x22d3ee);
        beacon.outerMat.opacity = 0.62;
        beacon.innerMat.opacity = 0.48;
        beacon.chevronMat.opacity = 0.70;
        beacon.outerRing.visible = true;
        beacon.innerRing.visible = true;
      } else if (isWatch) {
        beacon.mode = "watch";
        beacon.outerMat.color.setHex(0x14b8a6);
        beacon.outerMat.opacity = 0.45;
        beacon.outerRing.visible = true;
        beacon.innerRing.visible = false;
      } else {
        beacon.mode = "idle";
        beacon.outerMat.opacity = 0;
        beacon.innerMat.opacity = 0;
        beacon.chevronMat.opacity = 0;
        beacon.outerRing.visible = false;
        beacon.innerRing.visible = false;
      }
    }
  };

  const pulseEffects = (nowMs: number) => {
    routeHighlightMat.opacity = 0.16 + 0.08 * Math.sin(nowMs * 0.006);
    for (const beacon of junctionBeacons.values()) {
      if (beacon.mode === "idle") continue;
      if (beacon.mode === "watch") {
        const wave = Math.sin(nowMs * 0.004);
        beacon.outerMat.opacity = 0.36 + 0.18 * wave;
        beacon.outerRing.scale.setScalar(1.0 + 0.025 * wave);
      } else if (beacon.mode === "pre_clear") {
        const wave = Math.sin(nowMs * 0.007);
        beacon.outerMat.opacity = 0.58 + 0.24 * wave;
        beacon.innerMat.opacity = 0.42 + 0.22 * Math.cos(nowMs * 0.007);
        beacon.chevronMat.opacity = 0.68 + 0.24 * wave;
        beacon.outerRing.scale.setScalar(1.0 + 0.02 * wave);
        beacon.innerRing.scale.setScalar(1.0 - 0.02 * wave);
      } else {
        const wave = Math.sin(nowMs * 0.011);
        beacon.outerMat.color.setHex(wave >= 0 ? 0xef4444 : 0xf59e0b);
        beacon.outerMat.opacity = 0.64 + 0.28 * Math.abs(wave);
        beacon.innerMat.opacity = 0.45 + 0.25 * wave;
        beacon.outerRing.scale.setScalar(1.0 + 0.04 * wave);
        beacon.innerRing.scale.setScalar(1.0);
      }
    }
  };

  return {
    root,
    updateSignals,
    updatePedestrianCrossings,
    updateAmbulanceRoutes,
    updateCorridorVisuals,
    updateSpillback,
    pulseEffects,
    setQuality,
    getJunctionCenters: () => new Map(junctionCentersMap),
    getJunctionRaycastTargets: () => [...junctionHitTargets],
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}
