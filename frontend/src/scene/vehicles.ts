import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type { VehicleState, VehicleType } from "../types";
import { extractNormalizedParts, loadGlbCached, type ExtractedMeshPart } from "./glbUtils";

const VEHICLE_TYPES: VehicleType[] = [
  "two_wheeler",
  "auto_rickshaw",
  "car",
  "bus",
  "ambulance",
];

type ModelKey =
  | "two_wheeler"
  | "auto_rickshaw"
  | "car_hatchback"
  | "car_sedan"
  | "car_suv"
  | "bus"
  | "ambulance";

const CAR_STYLES: ModelKey[] = ["car_hatchback", "car_sedan", "car_suv"];

const MODEL_SPECS: Record<
  ModelKey,
  { url: string; dims: [number, number, number]; rotYOffset: number }
> = {
  two_wheeler: {
    url: "/models/vehicles/two_wheeler.glb",
    dims: [0.75, 1.32, 2.0],
    rotYOffset: 0,
  },
  auto_rickshaw: {
    url: "/models/vehicles/auto_rickshaw.glb",
    dims: [1.35, 1.72, 2.7],
    rotYOffset: 0,
  },
  car_hatchback: {
    url: "/models/vehicles/car_hatchback.glb",
    dims: [1.75, 1.46, 4.1],
    rotYOffset: 0,
  },
  car_sedan: {
    url: "/models/vehicles/car_sedan.glb",
    dims: [1.75, 1.48, 4.3],
    rotYOffset: 0,
  },
  car_suv: {
    url: "/models/vehicles/car_suv.glb",
    dims: [1.75, 1.66, 4.45],
    rotYOffset: 0,
  },
  bus: {
    url: "/models/vehicles/bus.glb",
    dims: [2.45, 3.25, 10.5],
    rotYOffset: 0,
  },
  ambulance: {
    url: "/models/vehicles/ambulance.glb",
    dims: [1.95, 2.6, 5.0],
    rotYOffset: 0,
  },
};

const NOMINAL_LENGTH: Record<VehicleType, number> = {
  two_wheeler: 2.1,
  auto_rickshaw: 2.7,
  car: 4.4,
  bus: 11.0,
  ambulance: 6.0,
};

const CAR_PAINT_PALETTE = [
  0xffffff,
  0xe2e8f0,
  0xfef3c7,
  0xdbeafe,
  0xfecaca,
  0xd1fae5,
  0xfde68a,
];

const RIDER_JACKET_PALETTE = [
  0x1e293b,
  0x1d4ed8,
  0xb91c1c,
  0x047857,
  0xb45309,
  0x4338ca,
];

const MAX_INSTANCES = 1024;
const MAX_TOTAL_VEHICLES = 2048;
const MAX_AMBULANCE_FX = 16;

interface ParsedVehiclePose {
  id: string;
  type: VehicleType;
  modelKey: ModelKey;
  paintTintHex: number;
  x3: number;
  z3: number;
  rotY: number;
  scaleZ: number;
  len: number;
  width: number;
  height: number;
  ind: string;
}

interface BufferedFrame {
  simTime: number;
  arrivedAt: number;
  vehicles: Map<string, ParsedVehiclePose>;
}

function hashId(str: string): number {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function addColoredBox(
  parts: THREE.BufferGeometry[],
  sx: number,
  sy: number,
  sz: number,
  px: number,
  py: number,
  pz: number,
  hexColor: number,
  rx = 0
): void {
  const box = new THREE.BoxGeometry(sx, sy, sz);
  if (rx !== 0) box.rotateX(rx);
  box.translate(px, py, pz);
  const nonIdx = box.toNonIndexed();
  if (nonIdx.getAttribute("uv")) nonIdx.deleteAttribute("uv");
  const count = nonIdx.getAttribute("position").count;
  const colors = new Float32Array(count * 3);
  const col = new THREE.Color(hexColor);
  for (let i = 0; i < count; i++) {
    colors[i * 3] = col.r;
    colors[i * 3 + 1] = col.g;
    colors[i * 3 + 2] = col.b;
  }
  nonIdx.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  parts.push(nonIdx);
  box.dispose();
}

function buildProceduralVehicleGeometry(vtype: VehicleType): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  if (vtype === "two_wheeler") {
    addColoredBox(parts, 0.16, 0.44, 0.44, 0, 0.22, 0.65, 0x111827);
    addColoredBox(parts, 0.16, 0.44, 0.44, 0, 0.22, -0.65, 0x111827);
    addColoredBox(parts, 0.42, 0.45, 1.45, 0, 0.56, 0.0, 0x06b6d4);
    addColoredBox(parts, 0.65, 0.12, 0.16, 0, 0.96, 0.48, 0x94a3b8);
    addColoredBox(parts, 0.44, 0.52, 0.45, 0, 1.04, -0.1, 0x1e293b);
    addColoredBox(parts, 0.30, 0.30, 0.32, 0, 1.44, -0.04, 0xf8fafc);
  } else if (vtype === "auto_rickshaw") {
    addColoredBox(parts, 0.20, 0.42, 0.42, 0, 0.21, 0.98, 0x111827);
    addColoredBox(parts, 0.20, 0.42, 0.42, -0.52, 0.21, -0.82, 0x111827);
    addColoredBox(parts, 0.20, 0.42, 0.42, 0.52, 0.21, -0.82, 0x111827);
    addColoredBox(parts, 1.28, 0.65, 2.35, 0, 0.62, -0.05, 0x15803d);
    addColoredBox(parts, 1.24, 0.68, 1.75, 0, 1.28, -0.22, 0xfacc15);
    addColoredBox(parts, 0.96, 0.48, 0.12, 0, 1.18, 0.72, 0x1e293b, -0.18);
  } else if (vtype === "car") {
    addColoredBox(parts, 0.22, 0.54, 0.54, -0.78, 0.27, 1.25, 0x111827);
    addColoredBox(parts, 0.22, 0.54, 0.54, 0.78, 0.27, 1.25, 0x111827);
    addColoredBox(parts, 0.22, 0.54, 0.54, -0.78, 0.27, -1.25, 0x111827);
    addColoredBox(parts, 0.22, 0.54, 0.54, 0.78, 0.27, -1.25, 0x111827);
    addColoredBox(parts, 1.72, 0.58, 4.10, 0, 0.54, 0.0, 0x3b82f6);
    addColoredBox(parts, 1.48, 0.52, 2.15, 0, 1.06, -0.18, 0x1e293b);
    addColoredBox(parts, 1.38, 0.10, 1.70, 0, 1.32, -0.20, 0x60a5fa);
  } else if (vtype === "bus") {
    addColoredBox(parts, 0.28, 0.85, 0.85, -1.12, 0.425, 3.2, 0x111827);
    addColoredBox(parts, 0.28, 0.85, 0.85, 1.12, 0.425, 3.2, 0x111827);
    addColoredBox(parts, 0.28, 0.85, 0.85, -1.12, 0.425, -3.2, 0x111827);
    addColoredBox(parts, 0.28, 0.85, 0.85, 1.12, 0.425, -3.2, 0x111827);
    addColoredBox(parts, 2.42, 1.25, 10.3, 0, 1.05, 0.0, 0xea580c);
    addColoredBox(parts, 2.38, 1.15, 10.1, 0, 2.25, 0.0, 0x1e293b);
    addColoredBox(parts, 2.36, 0.24, 10.1, 0, 2.94, 0.0, 0xf8fafc);
  } else {
    addColoredBox(parts, 0.26, 0.68, 0.68, -0.90, 0.34, 1.55, 0x111827);
    addColoredBox(parts, 0.26, 0.68, 0.68, 0.90, 0.34, 1.55, 0x111827);
    addColoredBox(parts, 0.26, 0.68, 0.68, -0.90, 0.34, -1.55, 0x111827);
    addColoredBox(parts, 0.26, 0.68, 0.68, 0.90, 0.34, -1.55, 0x111827);
    addColoredBox(parts, 1.92, 1.50, 3.45, 0, 1.12, -0.68, 0xf8fafc);
    addColoredBox(parts, 1.88, 0.95, 1.45, 0, 0.85, 1.72, 0xf1f5f9);
    addColoredBox(parts, 1.96, 0.22, 3.50, 0, 1.05, -0.68, 0xdc2626);
  }

  const merged = mergeGeometries(parts, false);
  for (const p of parts) p.dispose();
  return merged;
}

function buildScooterRiderParts(): ExtractedMeshPart[] {
  const jacketParts: THREE.BufferGeometry[] = [];
  addColoredBox(jacketParts, 0.42, 0.56, 0.32, 0, 1.06, -0.14, 0xffffff, 0.14);
  addColoredBox(jacketParts, 0.11, 0.12, 0.42, -0.22, 1.12, 0.08, 0xffffff, -0.25);
  addColoredBox(jacketParts, 0.11, 0.12, 0.42, 0.22, 1.12, 0.08, 0xffffff, -0.25);
  const jacketGeom = mergeGeometries(jacketParts, false);
  for (const g of jacketParts) g.dispose();
  jacketGeom.deleteAttribute("color");
  const jacketMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.72, metalness: 0.05 });

  const helmetParts: THREE.BufferGeometry[] = [];
  addColoredBox(helmetParts, 0.28, 0.30, 0.31, 0, 1.48, -0.05, 0xf8fafc);
  addColoredBox(helmetParts, 0.24, 0.11, 0.06, 0, 1.47, 0.10, 0x0f172a);
  addColoredBox(helmetParts, 0.34, 0.44, 0.28, 0, 0.62, -0.12, 0x1e293b);
  const helmetGeom = mergeGeometries(helmetParts, false);
  for (const g of helmetParts) g.dispose();
  const helmetMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.35, metalness: 0.1 });

  return [
    { geometry: jacketGeom, material: jacketMat },
    { geometry: helmetGeom, material: helmetMat },
  ];
}

function createContactShadowTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext("2d")!;
  const grad = ctx.createRadialGradient(32, 32, 4, 32, 32, 30);
  grad.addColorStop(0, "rgba(0, 0, 0, 0.58)");
  grad.addColorStop(0.55, "rgba(0, 0, 0, 0.28)");
  grad.addColorStop(1, "rgba(0, 0, 0, 0.0)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

export function shortestAngleDiff(fromRad: number, toRad: number): number {
  return Math.atan2(Math.sin(toRad - fromRad), Math.cos(toRad - fromRad));
}

export function parseVehicle(v: VehicleState): ParsedVehiclePose {
  const vtype: VehicleType = VEHICLE_TYPES.includes(v.type as VehicleType)
    ? (v.type as VehicleType)
    : "car";
  const h = hashId(v.id);
  let modelKey: ModelKey = vtype as ModelKey;
  let paintTintHex = 0xffffff;

  if (vtype === "car") {
    modelKey = CAR_STYLES[h % CAR_STYLES.length];
    paintTintHex = CAR_PAINT_PALETTE[(h >>> 4) % CAR_PAINT_PALETTE.length];
  } else if (vtype === "two_wheeler") {
    paintTintHex = RIDER_JACKET_PALETTE[(h >>> 3) % RIDER_JACKET_PALETTE.length];
  }

  const angleRad = (v.angle * Math.PI) / 180.0;
  const len = v.length > 0.1 ? v.length : NOMINAL_LENGTH[vtype];
  const dims = MODEL_SPECS[modelKey].dims;
  const x3 = v.x - Math.sin(angleRad) * (len * 0.5);
  const z3 = -v.y + Math.cos(angleRad) * (len * 0.5);
  const rotY = Math.PI - angleRad;

  return {
    id: v.id,
    type: vtype,
    modelKey,
    paintTintHex,
    x3,
    z3,
    rotY,
    scaleZ: len / dims[2],
    len,
    width: dims[0],
    height: dims[1],
    ind: v.ind ?? "",
  };
}

export class VehicleManager {
  public readonly root = new THREE.Group();
  private readonly fallbackMeshes: Record<VehicleType, THREE.InstancedMesh>;
  private readonly glbInstanced: Partial<
    Record<ModelKey, Array<{ mesh: THREE.InstancedMesh; tintable: boolean }>>
  > = {};
  private readonly glbFailed = new Set<ModelKey>();
  private readonly fallbackGeometries: THREE.BufferGeometry[] = [];
  private readonly fallbackMaterial: THREE.MeshStandardMaterial;
  private readonly extraDisposables: Array<{ dispose: () => void }> = [];

  private readonly shadowMesh: THREE.InstancedMesh;
  private readonly brakeLightMesh: THREE.InstancedMesh;
  private readonly indicatorMesh: THREE.InstancedMesh;
  private readonly ambRedPodMesh: THREE.InstancedMesh;
  private readonly ambBluePodMesh: THREE.InstancedMesh;
  private readonly ambRedMat: THREE.MeshBasicMaterial;
  private readonly ambBlueMat: THREE.MeshBasicMaterial;

  private readonly dummy = new THREE.Object3D();
  private readonly tmpColor = new THREE.Color();

  private readonly ambFxGroup = new THREE.Group();
  private readonly ambFxByVid = new Map<
    string,
    { ring: THREE.Mesh; beacon: THREE.Mesh; hitbox: THREE.Mesh }
  >();
  private readonly ambRingGeom: THREE.RingGeometry;
  private readonly ambBeaconGeom: THREE.SphereGeometry;
  private readonly ambHitboxGeom: THREE.BoxGeometry;
  private readonly ambRingMat: THREE.MeshBasicMaterial;
  private readonly ambBeaconMat: THREE.MeshBasicMaterial;
  private readonly ambHitboxMat: THREE.MeshBasicMaterial;

  private prevFrame: BufferedFrame | null = null;
  private currFrame: BufferedFrame | null = null;
  private readonly speedByVid = new Map<string, number>();
  private readonly ambPositions = new Map<string, THREE.Vector3>();
  private activeAmbulancePos: THREE.Vector3 | null = null;

  constructor() {
    this.fallbackMaterial = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.48,
      metalness: 0.12,
    });

    const meshesPartial = {} as Record<VehicleType, THREE.InstancedMesh>;
    for (const vtype of VEHICLE_TYPES) {
      const geom = buildProceduralVehicleGeometry(vtype);
      this.fallbackGeometries.push(geom);
      const im = new THREE.InstancedMesh(geom, this.fallbackMaterial, MAX_INSTANCES);
      im.count = 0;
      im.castShadow = true;
      im.receiveShadow = true;
      im.frustumCulled = false;
      this.root.add(im);
      meshesPartial[vtype] = im;
    }
    this.fallbackMeshes = meshesPartial;

    const shadowGeom = new THREE.PlaneGeometry(1, 1);
    shadowGeom.rotateX(-Math.PI / 2);
    const shadowTex = createContactShadowTexture();
    const shadowMat = new THREE.MeshBasicMaterial({
      map: shadowTex,
      transparent: true,
      depthWrite: false,
    });
    this.extraDisposables.push(shadowGeom, shadowTex, shadowMat);
    this.shadowMesh = new THREE.InstancedMesh(shadowGeom, shadowMat, MAX_TOTAL_VEHICLES);
    this.shadowMesh.count = 0;
    this.shadowMesh.frustumCulled = false;
    this.root.add(this.shadowMesh);

    const brakeGeom = new THREE.BoxGeometry(0.24, 0.12, 0.08);
    const brakeMat = new THREE.MeshBasicMaterial({ color: 0xff2b2b });
    this.extraDisposables.push(brakeGeom, brakeMat);
    this.brakeLightMesh = new THREE.InstancedMesh(brakeGeom, brakeMat, MAX_TOTAL_VEHICLES * 2);
    this.brakeLightMesh.count = 0;
    this.brakeLightMesh.frustumCulled = false;
    this.root.add(this.brakeLightMesh);

    const indGeom = new THREE.BoxGeometry(0.28, 0.22, 0.28);
    const indMat = new THREE.MeshBasicMaterial({ color: 0xfbbf24 });
    this.extraDisposables.push(indGeom, indMat);
    this.indicatorMesh = new THREE.InstancedMesh(indGeom, indMat, MAX_TOTAL_VEHICLES * 2);
    this.indicatorMesh.count = 0;
    this.indicatorMesh.frustumCulled = false;
    this.root.add(this.indicatorMesh);

    const podGeom = new THREE.BoxGeometry(0.36, 0.16, 0.24);
    this.ambRedMat = new THREE.MeshBasicMaterial({ color: 0xff2020 });
    this.ambBlueMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
    this.extraDisposables.push(podGeom, this.ambRedMat, this.ambBlueMat);
    this.ambRedPodMesh = new THREE.InstancedMesh(podGeom, this.ambRedMat, MAX_AMBULANCE_FX);
    this.ambBluePodMesh = new THREE.InstancedMesh(podGeom, this.ambBlueMat, MAX_AMBULANCE_FX);
    this.ambRedPodMesh.count = 0;
    this.ambBluePodMesh.count = 0;
    this.ambRedPodMesh.frustumCulled = false;
    this.ambBluePodMesh.frustumCulled = false;
    this.root.add(this.ambRedPodMesh, this.ambBluePodMesh);

    this.ambRingGeom = new THREE.RingGeometry(3.2, 4.4, 32);
    this.ambRingGeom.rotateX(-Math.PI / 2);
    this.ambBeaconGeom = new THREE.SphereGeometry(0.55, 12, 10);
    this.ambHitboxGeom = new THREE.BoxGeometry(2.15 * 1.5, 2.65 * 1.5, 6.0 * 1.5);
    this.ambRingMat = new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.72,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.ambBeaconMat = new THREE.MeshBasicMaterial({
      color: 0xef4444,
      transparent: true,
      opacity: 0.92,
    });
    this.ambHitboxMat = new THREE.MeshBasicMaterial({
      transparent: true,
      opacity: 0,
      depthWrite: false,
    });
    this.root.add(this.ambFxGroup);

    this.loadGlbAssets();
  }

  private loadGlbAssets(): void {
    (Object.keys(MODEL_SPECS) as ModelKey[]).forEach((key) => {
      const spec = MODEL_SPECS[key];
      void loadGlbCached(spec.url)
        .then((gltf) => {
          const parts = extractNormalizedParts(gltf.scene, {
            targetSize: spec.dims,
            rotYOffset: spec.rotYOffset,
          });
          if (key === "two_wheeler") {
            const riderParts = buildScooterRiderParts();
            parts.push(...riderParts);
          }

          const isCar = key.startsWith("car_");
          const instList: Array<{ mesh: THREE.InstancedMesh; tintable: boolean }> = [];
          parts.forEach((part, partIdx) => {
            this.extraDisposables.push(part.geometry, part.material);
            const tintable = isCar || (key === "two_wheeler" && partIdx === parts.length - 2);
            const im = new THREE.InstancedMesh(part.geometry, part.material, MAX_INSTANCES);
            im.count = 0;
            im.castShadow = true;
            im.receiveShadow = true;
            im.frustumCulled = false;
            this.root.add(im);
            instList.push({ mesh: im, tintable });
          });

          this.glbInstanced[key] = instList;
        })
        .catch((err) => {
          this.glbFailed.add(key);
          console.warn(`Fallback to procedural mesh for ${key} (${spec.url}):`, err);
        });
    });
  }

  public getGlbLoadStatus(): Record<ModelKey, "loaded" | "failed" | "loading"> {
    const out = {} as Record<ModelKey, "loaded" | "failed" | "loading">;
    for (const key of Object.keys(MODEL_SPECS) as ModelKey[]) {
      if (this.glbInstanced[key]) out[key] = "loaded";
      else if (this.glbFailed.has(key)) out[key] = "failed";
      else out[key] = "loading";
    }
    return out;
  }

  pushTick(simTime: number, vehicles: VehicleState[]): void {
    const map = new Map<string, ParsedVehiclePose>();
    for (const v of vehicles) {
      map.set(v.id, parseVehicle(v));
    }

    if (this.currFrame && simTime > this.currFrame.simTime) {
      const simDt = Math.max(0.1, simTime - this.currFrame.simTime);
      for (const [vid, p] of map.entries()) {
        const prev = this.currFrame.vehicles.get(vid);
        if (prev) {
          this.speedByVid.set(vid, Math.hypot(p.x3 - prev.x3, p.z3 - prev.z3) / simDt);
        }
      }
      this.prevFrame = this.currFrame;
    } else {
      this.prevFrame = null;
      this.speedByVid.clear();
    }

    this.currFrame = {
      simTime,
      arrivedAt: performance.now(),
      vehicles: map,
    };
  }

  clear(): void {
    this.prevFrame = null;
    this.currFrame = null;
    this.speedByVid.clear();
    this.activeAmbulancePos = null;
    for (const vtype of VEHICLE_TYPES) {
      this.fallbackMeshes[vtype].count = 0;
      this.fallbackMeshes[vtype].instanceMatrix.needsUpdate = true;
    }
    for (const list of Object.values(this.glbInstanced)) {
      if (!list) continue;
      for (const item of list) {
        item.mesh.count = 0;
        item.mesh.instanceMatrix.needsUpdate = true;
      }
    }
    this.shadowMesh.count = 0;
    this.brakeLightMesh.count = 0;
    this.ambRedPodMesh.count = 0;
    this.ambBluePodMesh.count = 0;
    this.ambPositions.clear();
    for (const fx of this.ambFxByVid.values()) {
      this.ambFxGroup.remove(fx.ring, fx.beacon, fx.hitbox);
    }
    this.ambFxByVid.clear();
  }

  update(speed: number, paused: boolean): void {
    if (!this.currFrame) {
      this.clear();
      return;
    }

    let alpha = 1.0;
    const now = performance.now();
    if (this.prevFrame && !paused) {
      const simDt = Math.max(0.1, this.currFrame.simTime - this.prevFrame.simTime);
      const expectedWallMs = (simDt * 1000.0) / Math.max(0.5, speed);
      const elapsedMs = now - this.currFrame.arrivedAt;
      alpha = Math.min(1.0, Math.max(0.0, elapsedMs / Math.max(40.0, expectedWallMs)));
    }

    const fbCounts: Record<VehicleType, number> = {
      two_wheeler: 0,
      auto_rickshaw: 0,
      car: 0,
      bus: 0,
      ambulance: 0,
    };
    const glbCounts: Record<ModelKey, number> = {
      two_wheeler: 0,
      auto_rickshaw: 0,
      car_hatchback: 0,
      car_sedan: 0,
      car_suv: 0,
      bus: 0,
      ambulance: 0,
    };

    let shadowIdx = 0;
    let brakeIdx = 0;
    let indIdx = 0;
    const blinkOn = Math.floor(performance.now() / 320) % 2 === 0;
    let ambFxCount = 0;
    let firstAmbPos: THREE.Vector3 | null = null;
    this.ambPositions.clear();
    const pulse = 1.0 + 0.18 * Math.sin(now * 0.009);
    const flash = Math.sin(now * 0.016) >= 0;
    this.ambBeaconMat.color.setHex(flash ? 0xef4444 : 0x38bdf8);
    this.ambRedMat.color.setHex(flash ? 0xff2b2b : 0x450a0a);
    this.ambBlueMat.color.setHex(flash ? 0x0c4a6e : 0x38bdf8);

    for (const [vid, curr] of this.currFrame.vehicles.entries()) {
      const prev = this.prevFrame?.vehicles.get(vid);
      let x3 = curr.x3;
      let z3 = curr.z3;
      let rotY = curr.rotY;

      if (prev && alpha < 1.0 && Math.hypot(curr.x3 - prev.x3, curr.z3 - prev.z3) < 35.0) {
        x3 = prev.x3 + (curr.x3 - prev.x3) * alpha;
        z3 = prev.z3 + (curr.z3 - prev.z3) * alpha;
        rotY = prev.rotY + shortestAngleDiff(prev.rotY, curr.rotY) * alpha;
      }

      const glbParts = this.glbInstanced[curr.modelKey];
      if (glbParts) {
        const idx = glbCounts[curr.modelKey];
        if (idx < MAX_INSTANCES) {
          this.dummy.position.set(x3, 0.0, z3);
          this.dummy.rotation.set(0.0, rotY, 0.0);
          this.dummy.scale.set(1.0, 1.0, curr.scaleZ);
          this.dummy.updateMatrix();
          this.tmpColor.setHex(curr.paintTintHex);
          for (const item of glbParts) {
            item.mesh.setMatrixAt(idx, this.dummy.matrix);
            if (item.tintable) {
              item.mesh.setColorAt(idx, this.tmpColor);
            }
          }
          glbCounts[curr.modelKey] = idx + 1;
        }
      } else {
        const idx = fbCounts[curr.type];
        if (idx < MAX_INSTANCES) {
          this.dummy.position.set(x3, 0.0, z3);
          this.dummy.rotation.set(0.0, rotY, 0.0);
          this.dummy.scale.set(1.0, 1.0, curr.len / NOMINAL_LENGTH[curr.type]);
          this.dummy.updateMatrix();
          this.fallbackMeshes[curr.type].setMatrixAt(idx, this.dummy.matrix);
          fbCounts[curr.type] = idx + 1;
        }
      }

      if (shadowIdx < MAX_TOTAL_VEHICLES) {
        this.dummy.position.set(x3, 0.025, z3);
        this.dummy.rotation.set(0.0, rotY, 0.0);
        this.dummy.scale.set(curr.width * 1.25, 1.0, curr.len * 1.12);
        this.dummy.updateMatrix();
        this.shadowMesh.setMatrixAt(shadowIdx++, this.dummy.matrix);
      }

      const spd = this.speedByVid.get(vid) ?? 0.0;
      if (spd < 1.8 && brakeIdx + 1 < MAX_TOTAL_VEHICLES * 2) {
        const backZ = -curr.len * 0.48;
        const sideX = curr.width * 0.34;
        const by = curr.height * 0.38;
        const sinR = Math.sin(rotY);
        const cosR = Math.cos(rotY);
        for (const sx of [-sideX, sideX]) {
          const lx = x3 + sx * cosR + backZ * sinR;
          const lz = z3 - sx * sinR + backZ * cosR;
          this.dummy.position.set(lx, by, lz);
          this.dummy.rotation.set(0.0, rotY, 0.0);
          this.dummy.scale.set(1.0, 1.0, 1.0);
          this.dummy.updateMatrix();
          this.brakeLightMesh.setMatrixAt(brakeIdx++, this.dummy.matrix);
        }
      }

      if (blinkOn && (curr.ind === "l" || curr.ind === "r") && indIdx + 1 < MAX_TOTAL_VEHICLES * 2) {
        const sx = curr.ind === "l" ? curr.width * 0.46 : -curr.width * 0.46;
        const iy = Math.max(0.45, curr.height * 0.44);
        const sinR = Math.sin(rotY);
        const cosR = Math.cos(rotY);
        for (const fz of [curr.len * 0.46, -curr.len * 0.46]) {
          const ix = x3 + sx * cosR + fz * sinR;
          const iz = z3 - sx * sinR + fz * cosR;
          this.dummy.position.set(ix, iy, iz);
          this.dummy.rotation.set(0.0, rotY, 0.0);
          this.dummy.scale.set(1.0, 1.0, 1.0);
          this.dummy.updateMatrix();
          this.indicatorMesh.setMatrixAt(indIdx++, this.dummy.matrix);
        }
      }

      if (curr.type === "ambulance") {
        const pos = new THREE.Vector3(x3, 0.0, z3);
        this.ambPositions.set(vid, pos);
        if (firstAmbPos === null) {
          firstAmbPos = pos;
        }
        let fx = this.ambFxByVid.get(vid);
        if (!fx) {
          const ring = new THREE.Mesh(this.ambRingGeom, this.ambRingMat);
          const beacon = new THREE.Mesh(this.ambBeaconGeom, this.ambBeaconMat);
          const hitbox = new THREE.Mesh(this.ambHitboxGeom, this.ambHitboxMat);
          ring.userData.ambulanceId = vid;
          beacon.userData.ambulanceId = vid;
          hitbox.userData.ambulanceId = vid;
          this.ambFxGroup.add(ring, beacon, hitbox);
          fx = { ring, beacon, hitbox };
          this.ambFxByVid.set(vid, fx);
        }
        fx.ring.visible = true;
        fx.ring.position.set(x3, 0.06, z3);
        fx.ring.scale.set(pulse, pulse, 1.0);
        fx.beacon.visible = true;
        fx.beacon.position.set(x3, curr.height + 0.85 + 0.2 * Math.sin(now * 0.008), z3);
        fx.hitbox.position.set(x3, curr.height * 0.5, z3);
        fx.hitbox.rotation.set(0.0, rotY, 0.0);

        if (ambFxCount < MAX_AMBULANCE_FX) {
          const sinR = Math.sin(rotY);
          const cosR = Math.cos(rotY);
          const barZ = 0.85;
          const barY = curr.height + 0.06;
          this.dummy.rotation.set(0.0, rotY, 0.0);
          this.dummy.scale.set(1.0, 1.0, 1.0);
          this.dummy.position.set(
            x3 + -0.32 * cosR + barZ * sinR,
            barY,
            z3 - -0.32 * sinR + barZ * cosR
          );
          this.dummy.updateMatrix();
          this.ambRedPodMesh.setMatrixAt(ambFxCount, this.dummy.matrix);

          this.dummy.position.set(
            x3 + 0.32 * cosR + barZ * sinR,
            barY,
            z3 - 0.32 * sinR + barZ * cosR
          );
          this.dummy.updateMatrix();
          this.ambBluePodMesh.setMatrixAt(ambFxCount, this.dummy.matrix);

          ambFxCount += 1;
        }
      }
    }

    for (const [vid, fx] of this.ambFxByVid.entries()) {
      const stillPresent = this.currFrame.vehicles.get(vid)?.type === "ambulance";
      if (!stillPresent) {
        this.ambFxGroup.remove(fx.ring, fx.beacon, fx.hitbox);
        this.ambFxByVid.delete(vid);
      }
    }

    this.activeAmbulancePos = firstAmbPos;

    for (const vtype of VEHICLE_TYPES) {
      this.fallbackMeshes[vtype].count = fbCounts[vtype];
      this.fallbackMeshes[vtype].instanceMatrix.needsUpdate = true;
    }
    for (const key of Object.keys(MODEL_SPECS) as ModelKey[]) {
      const list = this.glbInstanced[key];
      if (!list) continue;
      for (const item of list) {
        item.mesh.count = glbCounts[key];
        item.mesh.instanceMatrix.needsUpdate = true;
        if (item.tintable && item.mesh.instanceColor) {
          item.mesh.instanceColor.needsUpdate = true;
        }
      }
    }

    this.shadowMesh.count = shadowIdx;
    this.shadowMesh.instanceMatrix.needsUpdate = true;
    this.brakeLightMesh.count = brakeIdx;
    this.brakeLightMesh.instanceMatrix.needsUpdate = true;
    this.indicatorMesh.count = indIdx;
    this.indicatorMesh.instanceMatrix.needsUpdate = true;
    this.ambRedPodMesh.count = ambFxCount;
    this.ambRedPodMesh.instanceMatrix.needsUpdate = true;
    this.ambBluePodMesh.count = ambFxCount;
    this.ambBluePodMesh.instanceMatrix.needsUpdate = true;
  }

  getActiveAmbulancePosition(): THREE.Vector3 | null {
    return this.activeAmbulancePos ? this.activeAmbulancePos.clone() : null;
  }

  getAmbulanceIds(): string[] {
    return Array.from(this.ambPositions.keys()).sort();
  }

  getAmbulancePositionById(id: string): THREE.Vector3 | null {
    const pos = this.ambPositions.get(id);
    return pos ? pos.clone() : null;
  }

  getAmbulanceRaycastTargets(): THREE.Object3D[] {
    const targets: THREE.Object3D[] = [];
    for (const fx of this.ambFxByVid.values()) {
      targets.push(fx.hitbox, fx.ring, fx.beacon);
    }
    return targets;
  }

  dispose(): void {
    for (const g of this.fallbackGeometries) g.dispose();
    this.fallbackMaterial.dispose();
    for (const d of this.extraDisposables) d.dispose();
    this.ambRingGeom.dispose();
    this.ambBeaconGeom.dispose();
    this.ambHitboxGeom.dispose();
    this.ambRingMat.dispose();
    this.ambBeaconMat.dispose();
    this.ambHitboxMat.dispose();
  }
}
