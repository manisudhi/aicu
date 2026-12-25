import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { buildCityScene, type CityBuildResult } from "../scene/city";
import { PedestrianManager } from "../scene/pedestrians";
import { VehicleManager } from "../scene/vehicles";
import type { NetworkPayload } from "../types";

export interface CityPaneInstance {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  city: CityBuildResult;
  vehicles: VehicleManager;
  pedestrians: PedestrianManager;
  canvas: HTMLCanvasElement;
  networkCenter: THREE.Vector3;
}

export function clampCityPaneCamera(pane: CityPaneInstance): void {
  pane.controls.target.y = Math.max(0.0, pane.controls.target.y);
  pane.camera.position.y = Math.max(2.5, pane.camera.position.y);
}

export function updateCityPaneControls(pane: CityPaneInstance): void {
  pane.controls.update();
  clampCityPaneCamera(pane);
}

export function createSyncedCityPane(
  canvas: HTMLCanvasElement,
  network: NetworkPayload
): CityPaneInstance {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(200, rect.width || window.innerWidth * 0.48);
  const h = Math.max(200, rect.height || window.innerHeight * 0.72);

  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    powerPreference: "high-performance",
  });
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.shadowMap.enabled = false;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
  renderer.setSize(w, h, false);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xd7c4ae);
  scene.fog = new THREE.FogExp2(0xd8c6b2, 0.00052);

  const camera = new THREE.PerspectiveCamera(50, w / h, 1.0, 4000);
  const cx = network.bounds.center[0];
  const cz = -network.bounds.center[1];
  const networkCenter = new THREE.Vector3(cx, 0, cz);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.1;
  controls.minDistance = 10;
  controls.maxDistance = 850;
  controls.maxPolarAngle = Math.PI / 2 - 0.06;
  controls.target.copy(networkCenter);
  camera.position.set(cx, 290, cz + 335);
  controls.update();

  scene.add(new THREE.HemisphereLight(0xffe9d4, 0x4b4238, 0.78));
  const sun = new THREE.DirectionalLight(0xffdfb4, 1.65);
  sun.position.set(cx - 230, 155, cz + 185);
  scene.add(sun);

  const city = buildCityScene(network, renderer.capabilities.getMaxAnisotropy());
  city.setQuality("medium");
  scene.add(city.root);

  const vehicles = new VehicleManager();
  const pedestrians = new PedestrianManager();
  scene.add(vehicles.root);
  scene.add(pedestrians.root);

  const pane: CityPaneInstance = {
    renderer,
    scene,
    camera,
    controls,
    city,
    vehicles,
    pedestrians,
    canvas,
    networkCenter,
  };

  controls.addEventListener("change", () => {
    clampCityPaneCamera(pane);
  });

  return pane;
}

export function resizeCityPane(pane: CityPaneInstance): void {
  const rect = pane.canvas.getBoundingClientRect();
  const w = Math.max(200, Math.floor(rect.width));
  const h = Math.max(200, Math.floor(rect.height));
  pane.camera.aspect = w / h;
  pane.camera.updateProjectionMatrix();
  pane.renderer.setSize(w, h, false);
}

export function syncPaneCameras(
  a: CityPaneInstance,
  b: CityPaneInstance
): () => void {
  let syncing = false;
  let activeOwner: "a" | "b" | null = null;
  let wheelTimer: number | null = null;

  const setTransientOwner = (owner: "a" | "b") => {
    activeOwner = owner;
    if (wheelTimer !== null) window.clearTimeout(wheelTimer);
    wheelTimer = window.setTimeout(() => {
      if (activeOwner === owner) activeOwner = null;
    }, 180);
  };

  const copyPose = (
    src: CityPaneInstance,
    dst: CityPaneInstance,
    sideKey: "a" | "b"
  ) => {
    if (syncing) return;
    if (activeOwner !== null && activeOwner !== sideKey) return;
    syncing = true;
    clampCityPaneCamera(src);
    const prevDamp = dst.controls.enableDamping;
    dst.controls.enableDamping = false;
    dst.camera.position.copy(src.camera.position);
    dst.controls.target.copy(src.controls.target);
    clampCityPaneCamera(dst);
    dst.controls.update();
    dst.controls.enableDamping = prevDamp;
    syncing = false;
  };

  const onAStart = () => {
    if (wheelTimer !== null) window.clearTimeout(wheelTimer);
    activeOwner = "a";
  };
  const onBStart = () => {
    if (wheelTimer !== null) window.clearTimeout(wheelTimer);
    activeOwner = "b";
  };
  const onEnd = () => {
    activeOwner = null;
  };
  const onAWheel = () => setTransientOwner("a");
  const onBWheel = () => setTransientOwner("b");
  const onAChange = () => copyPose(a, b, "a");
  const onBChange = () => copyPose(b, a, "b");

  a.controls.addEventListener("start", onAStart);
  b.controls.addEventListener("start", onBStart);
  a.controls.addEventListener("end", onEnd);
  b.controls.addEventListener("end", onEnd);
  a.canvas.addEventListener("wheel", onAWheel, { passive: true });
  b.canvas.addEventListener("wheel", onBWheel, { passive: true });
  a.controls.addEventListener("change", onAChange);
  b.controls.addEventListener("change", onBChange);

  return () => {
    if (wheelTimer !== null) window.clearTimeout(wheelTimer);
    a.controls.removeEventListener("start", onAStart);
    b.controls.removeEventListener("start", onBStart);
    a.controls.removeEventListener("end", onEnd);
    b.controls.removeEventListener("end", onEnd);
    a.canvas.removeEventListener("wheel", onAWheel);
    b.canvas.removeEventListener("wheel", onBWheel);
    a.controls.removeEventListener("change", onAChange);
    b.controls.removeEventListener("change", onBChange);
  };
}

export function focusOverview(
  pane: CityPaneInstance,
  mirrorPane?: CityPaneInstance | null
): void {
  const { x, z } = pane.networkCenter;
  pane.controls.target.set(x, 0, z);
  pane.camera.position.set(x, 290, z + 335);
  updateCityPaneControls(pane);
  if (mirrorPane) {
    const prevDamp = mirrorPane.controls.enableDamping;
    mirrorPane.controls.enableDamping = false;
    mirrorPane.controls.target.copy(pane.controls.target);
    mirrorPane.camera.position.copy(pane.camera.position);
    updateCityPaneControls(mirrorPane);
    mirrorPane.controls.enableDamping = prevDamp;
  }
}

export function focusJunctionPane(
  pane: CityPaneInstance,
  jid: string,
  mirrorPane?: CityPaneInstance | null
): boolean {
  const center = pane.city.getJunctionCenters().get(jid);
  if (!center) return false;
  const prevDampSrc = pane.controls.enableDamping;
  pane.controls.enableDamping = false;
  pane.controls.target.set(center.x, 0.5, center.z);
  pane.camera.position.set(center.x + 42, 36, center.z + 46);
  updateCityPaneControls(pane);
  pane.controls.enableDamping = prevDampSrc;
  if (mirrorPane) {
    const prevDampDst = mirrorPane.controls.enableDamping;
    mirrorPane.controls.enableDamping = false;
    mirrorPane.controls.target.copy(pane.controls.target);
    mirrorPane.camera.position.copy(pane.camera.position);
    updateCityPaneControls(mirrorPane);
    mirrorPane.controls.enableDamping = prevDampDst;
  }
  return true;
}

export function followAmbulance(
  pane: CityPaneInstance,
  targetId: string | null,
  prevPos: THREE.Vector3 | null,
  mirrorPane?: CityPaneInstance | null
): { activeId: string | null; lastPos: THREE.Vector3 | null } {
  const availableIds = pane.vehicles.getAmbulanceIds();
  const activeId =
    targetId && availableIds.includes(targetId)
      ? targetId
      : (availableIds[0] ?? null);
  if (!activeId) {
    return { activeId: null, lastPos: null };
  }
  const pos = pane.vehicles.getAmbulancePositionById(activeId);
  if (!pos) {
    return { activeId: null, lastPos: null };
  }

  if (!prevPos || activeId !== targetId) {
    pane.controls.target.set(pos.x, 1.5, pos.z);
    pane.camera.position.set(pos.x + 18, 14, pos.z + 22);
  } else {
    const dx = pos.x - prevPos.x;
    const dz = pos.z - prevPos.z;
    pane.controls.target.x += dx;
    pane.controls.target.z += dz;
    pane.camera.position.x += dx;
    pane.camera.position.z += dz;
  }
  updateCityPaneControls(pane);

  if (mirrorPane) {
    mirrorPane.controls.target.copy(pane.controls.target);
    mirrorPane.camera.position.copy(pane.camera.position);
    updateCityPaneControls(mirrorPane);
  }

  return { activeId, lastPos: pos.clone() };
}

export function disposeSyncedCityPane(pane: CityPaneInstance): void {
  pane.controls.dispose();
  pane.vehicles.dispose();
  pane.city.dispose();
  pane.renderer.dispose();
}
