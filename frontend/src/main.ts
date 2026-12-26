import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RGBELoader } from "three/examples/jsm/loaders/RGBELoader.js";
import { SimWsClient, type ConnectionState } from "./net/wsClient";
import { buildCityScene, type CityBuildResult } from "./scene/city";
import { PedestrianManager } from "./scene/pedestrians";
import { VehicleManager } from "./scene/vehicles";
import "./style.css";
import type {
  AmbulanceTelemetry,
  ApproachClearanceForecast,
  ControllerCatalogEntry,
  ControllerName,
  CorridorJunctionDetail,
  EvaluationPayload,
  EvaluationSuite,
  JunctionStressInfo,
  KpiState,
  NetworkPayload,
  PreemptedJunctionInfo,
  QualityPreset,
  ScenarioDirectorInfo,
  ServerMessage,
  SignalState,
  StatusPayload,
} from "./types";
import { KpiHistoryChart } from "./ui/kpiChart";
import { JudgeReplayController } from "./ui/replayView";
import { LiveDuelController } from "./ui/duelView";
import { renderStressOverlay } from "./ui/stressOverlay";

const PHASE_SHORT_NAMES: Record<number, string> = {
  0: "EW Thru+L",
  1: "NS Thru+L",
  2: "EW Right",
  3: "NS Right",
  4: "N ALL",
  5: "E ALL",
  6: "S ALL",
  7: "W ALL",
  8: "N Excl R",
  9: "E Excl R",
  10: "S Excl R",
  11: "W Excl R",
  12: "N Excl S",
  13: "E Excl S",
  14: "S Excl S",
  15: "W Excl S",
  16: "N Excl L",
  17: "E Excl L",
  18: "S Excl L",
  19: "W Excl L",
  20: "EW Thru",
  21: "NS Thru",
  22: "EW Left",
  23: "NS Left",
};

const ACTIVE_TO_UI_CONTROLLER: Record<string, ControllerName> = {
  fixed: "fixed",
  fixed_time: "fixed",
  actuated: "actuated",
  maxpressure: "maxpressure",
  max_pressure: "maxpressure",
  ippo: "ippo",
  ippo_coop: "ippo_coop",
  mappo: "mappo",
  ippo_live: "ippo_live",
  ippo_coop_live: "ippo_coop_live",
  mappo_preempt: "mappo_preempt",
  mappo_preempt_live: "mappo_preempt",
  mappo_live: "mappo_preempt",
  p2_ippo_live: "p2_ippo_live",
  p2_ippo_coop_live: "p2_ippo_coop_live",
  p2_mappo_live: "p2_mappo_live",
  corridor: "corridor",
  p3_ippo: "corridor",
  p3_ippo_live: "corridor",
  p3_ippo_coop: "p3_ippo_coop",
  p3_mappo: "p3_mappo",
  p4_mappo: "p4_mappo",
  p5_ippo: "p5_ippo",
  max_pressure_16p: "max_pressure_16p",
  blocker_aware_16p: "blocker_aware_16p",
  cond_prot_24p: "cond_prot_24p",
  phase6_v2_preview: "phase6_v2_preview",
  phase6_v2: "phase6_v2_preview",
};

const FALLBACK_CONTROLLER_LABELS: Record<ControllerName, string> = {
  fixed: "Fixed-Time",
  actuated: "Actuated",
  maxpressure: "Max-Pressure",
  ippo: "IPPO",
  ippo_coop: "Coop IPPO",
  mappo: "MAPPO",
  ippo_live: "IPPO + Priority",
  ippo_coop_live: "Coop IPPO + Priority",
  mappo_preempt: "MAPPO + Priority",
  p2_ippo_live: "Sublane IPPO + Priority",
  p2_ippo_coop_live: "Sublane Coop IPPO + Priority",
  p2_mappo_live: "Sublane MAPPO + Priority",
  corridor: "IPPO Corridor",
  p3_ippo_coop: "Coop IPPO Corridor",
  p3_mappo: "MAPPO Corridor",
  p4_mappo: "Graph-MAPPO Corridor",
  p5_ippo: "Robust IPPO Corridor",
  max_pressure_16p: "Max-Pressure (16p)",
  blocker_aware_16p: "Blocker-Aware (16p)",
  cond_prot_24p: "Cond-Protected (24p)",
  phase6_v2_preview: "Phase 6 MARL (8h Ep2 Incomplete Preview)",
};

const APPROACH_ORDER = ["N", "E", "S", "W"] as const;

interface CameraTransition {
  startPos: THREE.Vector3;
  endPos: THREE.Vector3;
  startTarget: THREE.Vector3;
  endTarget: THREE.Vector3;
  startTime: number;
  durationMs: number;
}

const isViteDev = Boolean(
  (import.meta as unknown as { env?: { DEV?: boolean } }).env?.DEV
);
const apiBase =
  isViteDev || window.location.port === "5173" ? "" : "http://localhost:8000";

const canvas = document.getElementById("scene-canvas") as HTMLCanvasElement;
const connBadge = document.getElementById("conn-badge") as HTMLSpanElement;
const simTimeEl = document.getElementById("sim-time") as HTMLElement;
const fpsValEl = document.getElementById("fps-val") as HTMLElement;
const corridorPill = document.getElementById("corridor-timer-pill") as HTMLSpanElement;
const ambCorridorVal = document.getElementById("amb-corridor-val") as HTMLElement;
const preemptBanner = document.getElementById("preempt-banner") as HTMLSpanElement;

const btnToggleDrawer = document.getElementById("btn-toggle-drawer") as HTMLButtonElement;
const btnPause = document.getElementById("btn-pause") as HTMLButtonElement;
const speedSlider = document.getElementById("speed-slider") as HTMLInputElement;
const speedValEl = document.getElementById("speed-val") as HTMLElement;
const btnOverview = document.getElementById("btn-overview") as HTMLButtonElement;
const btnFollowAmb = document.getElementById("btn-follow-amb") as HTMLButtonElement;
const btnEvalMetrics = document.getElementById("btn-eval-metrics") as HTMLButtonElement;
const btnHideEval = document.getElementById("btn-hide-eval") as HTMLButtonElement;
const evalModal = document.getElementById("eval-modal") as HTMLDivElement;
const evalMeta = document.getElementById("eval-meta") as HTMLParagraphElement;
const evalTabs = document.getElementById("eval-tabs") as HTMLDivElement;
const evalTheadRow = document.getElementById("eval-thead-row") as HTMLTableRowElement;
const evalTbody = document.getElementById("eval-tbody") as HTMLTableSectionElement;
const evalFootnote = document.getElementById("eval-footnote") as HTMLParagraphElement;
const scenarioBanner = document.getElementById("scenario-director-banner") as HTMLDivElement;
const scenarioBannerTitle = document.getElementById("scenario-banner-title") as HTMLElement;
const scenarioBannerSub = document.getElementById("scenario-banner-sub") as HTMLElement;
const scenarioBannerMeta = document.getElementById("scenario-banner-meta") as HTMLDivElement;
const stressOverlay = document.getElementById("stress-overlay") as HTMLDivElement;
const stressOverlaySummary = document.getElementById("stress-overlay-summary") as HTMLElement;
const stressOverlayList = document.getElementById("stress-overlay-list") as HTMLDivElement;
const btnDuelMode = document.getElementById("btn-duel-mode") as HTMLButtonElement;
const btnReplayMode = document.getElementById("btn-replay-mode") as HTMLButtonElement;
const btnExitReplay = document.getElementById("btn-exit-replay") as HTMLButtonElement;
const btnExitDuel = document.getElementById("btn-exit-duel") as HTMLButtonElement;
const btnToggleChart = document.getElementById("btn-toggle-chart") as HTMLButtonElement;
const chartBody = document.getElementById("chart-body") as HTMLDivElement;

const leftPanel = document.getElementById("left-panel") as HTMLElement;
const chartPanel = document.getElementById("chart-panel") as HTMLElement;
const kpiDock = document.getElementById("kpi-dock") as HTMLElement;

const controllerSelect = document.getElementById("controller-select") as HTMLSelectElement;
const scenarioSelect = document.getElementById("scenario-select") as HTMLSelectElement;
const seedInput = document.getElementById("seed-input") as HTMLInputElement;
const btnReset = document.getElementById("btn-reset") as HTMLButtonElement;
const btnSpawnAmb = document.getElementById("btn-spawn-amb") as HTMLButtonElement;
const signalsGrid = document.getElementById("signals-grid") as HTMLDivElement;
const spillbackStatusEl = document.getElementById("spillback-status") as HTMLDivElement;
const aiWatchListEl = document.getElementById("ai-watch-list") as HTMLDivElement;
const watchCountBadgeEl = document.getElementById("watch-count-badge") as HTMLSpanElement;

const toastEl = document.getElementById("toast") as HTMLDivElement;
const loadingOverlay = document.getElementById("loading-overlay") as HTMLDivElement;
const loadingFill = document.getElementById("loading-fill") as HTMLDivElement;
const loadingStatus = document.getElementById("loading-status") as HTMLElement;

THREE.DefaultLoadingManager.onProgress = (url, loaded, total) => {
  const pct = total > 0 ? Math.min(100, Math.round((loaded / total) * 100)) : 50;
  loadingFill.style.width = `${Math.max(12, pct)}%`;
  const shortName = url.split("/").pop() || "asset";
  loadingStatus.textContent = `Loaded ${loaded}/${total}: ${shortName}`;
};
THREE.DefaultLoadingManager.onLoad = () => {
  loadingFill.style.width = "100%";
  loadingStatus.textContent = "Ready";
  window.setTimeout(() => loadingOverlay.classList.add("hidden"), 250);
};
THREE.DefaultLoadingManager.onError = (url) => {
  loadingStatus.textContent = `Asset fallback used for ${url.split("/").pop() || url}`;
};

const kpiChart = new KpiHistoryChart(
  document.getElementById("kpi-chart") as HTMLCanvasElement
);

const kpiEls = {
  paxWait: document.getElementById("kpi-pax-wait") as HTMLElement,
  ambDelay: document.getElementById("kpi-amb-delay") as HTMLElement,
  corridor: document.getElementById("kpi-corridor") as HTMLElement,
  queue: document.getElementById("kpi-queue") as HTMLElement,
  queueStats: document.getElementById("kpi-queue-stats") as HTMLElement,
  throughput: document.getElementById("kpi-throughput") as HTMLElement,
  backlog: document.getElementById("kpi-backlog") as HTMLElement,
  teleports: document.getElementById("kpi-teleports") as HTMLElement,
};

let toastTimer: number | null = null;
function showToast(msg: string): void {
  toastEl.textContent = msg;
  toastEl.classList.remove("hidden");
  if (toastTimer !== null) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => toastEl.classList.add("hidden"), 4500);
}

const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: true,
  powerPreference: "high-performance",
});
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NeutralToneMapping;
renderer.toneMappingExposure = 0.96;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.setSize(window.innerWidth, window.innerHeight);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xd7c4ae);
scene.fog = new THREE.FogExp2(0xd8c6b2, 0.00048);

const camera = new THREE.PerspectiveCamera(
  50,
  window.innerWidth / window.innerHeight,
  0.5,
  4000
);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI / 2 - 0.06;
controls.minDistance = 10;
controls.maxDistance = 850;

const hemiLight = new THREE.HemisphereLight(0xffe9d4, 0x4b4238, 0.72);
scene.add(hemiLight);

const SUN_OFFSET = new THREE.Vector3(-230, 155, 185);
const sunLight = new THREE.DirectionalLight(0xffdfb4, 1.78);
sunLight.position.copy(SUN_OFFSET);
sunLight.castShadow = true;
sunLight.shadow.mapSize.set(1024, 1024);
sunLight.shadow.camera.left = -280;
sunLight.shadow.camera.right = 280;
sunLight.shadow.camera.top = 280;
sunLight.shadow.camera.bottom = -280;
sunLight.shadow.camera.near = 20;
sunLight.shadow.camera.far = 900;
sunLight.shadow.bias = -0.0006;
sunLight.shadow.normalBias = 0.04;
scene.add(sunLight);
scene.add(sunLight.target);

const pmremGenerator = new THREE.PMREMGenerator(renderer);
pmremGenerator.compileEquirectangularShader();
new RGBELoader().load(
  "/hdri/belfast_sunset_puresky_1k.hdr",
  (hdrTex) => {
    hdrTex.mapping = THREE.EquirectangularReflectionMapping;
    const envRt = pmremGenerator.fromEquirectangular(hdrTex);
    scene.environment = envRt.texture;
    scene.environmentIntensity = 0.72;
    scene.background = hdrTex;
    scene.backgroundIntensity = 0.85;
    pmremGenerator.dispose();
  },
  undefined,
  () => {
    pmremGenerator.dispose();
  }
);

const vehicleManager = new VehicleManager();
const pedestrianManager = new PedestrianManager();
scene.add(vehicleManager.root);
scene.add(pedestrianManager.root);

let city: CityBuildResult | null = null;
let replayCtrl: JudgeReplayController | null = null;
let duelCtrl: LiveDuelController | null = null;
let latestCatalog: ControllerCatalogEntry[] = [];
let networkCenter = new THREE.Vector3(600, 0, -450);
let currentQuality: QualityPreset = "medium";
let currentSpeed = 1.0;
let currentController: ControllerName = "fixed";
let lastConfirmedController: ControllerName = "fixed";
let activeControllerLabel = "fixed_time";
let lastControlEpoch = 0;
let pendingController: ControllerName | null = null;
let lastPreemptionEnabled = false;
let lastPreemptedCount = 0;
let isPaused = false;
let junctionOrder: string[] = [];

const catalogById = new Map<string, ControllerCatalogEntry>();
let availableControllerSet = new Set<string>(["fixed", "actuated", "maxpressure"]);

let focusedJunctionId: string | null = null;
let trackedAmbulanceId: string | null = null;
let lastTrackedAmbPos: THREE.Vector3 | null = null;
let activeTransition: CameraTransition | null = null;
let lastAppliedTransitionSeq = -1;
let pendingScenarioSelect: string | null = null;
let evalCache: EvaluationPayload | null = null;
let activeEvalSuiteId = "held_out_baseline";

const raycaster = new THREE.Raycaster();
const pointerNdc = new THREE.Vector2();
let pointerDownX = 0;
let pointerDownY = 0;

window.setTimeout(() => loadingOverlay.classList.add("hidden"), 6000);

const junctionCards = new Map<
  string,
  { card: HTMLDivElement; dot: HTMLSpanElement; phaseEl: HTMLSpanElement }
>();

function setDrawerOpen(open: boolean): void {
  leftPanel.classList.toggle("drawer-open", open);
  btnToggleDrawer.setAttribute("aria-expanded", open ? "true" : "false");
  btnToggleDrawer.textContent = open ? "Close" : "Menu";
}

function switchSidebarTab(tabName: string): void {
  document.querySelectorAll<HTMLButtonElement>(".panel-tab").forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll<HTMLElement>(".tab-pane").forEach((pane) => {
    const match = pane.id === `tab-${tabName}`;
    pane.classList.toggle("active", match);
    pane.classList.toggle("hidden", !match);
  });
}

function easeInOutCubic(t: number): number {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

function startFlyTo(
  targetPos: THREE.Vector3,
  targetLook: THREE.Vector3,
  durationMs = 700
): void {
  activeTransition = {
    startPos: camera.position.clone(),
    endPos: new THREE.Vector3(targetPos.x, Math.max(2.5, targetPos.y), targetPos.z),
    startTarget: controls.target.clone(),
    endTarget: new THREE.Vector3(targetLook.x, Math.max(0.0, targetLook.y), targetLook.z),
    startTime: performance.now(),
    durationMs,
  };
}

function updateFocusCardUi(): void {
  for (const [jid, entry] of junctionCards.entries()) {
    entry.card.classList.toggle("focused", jid === focusedJunctionId);
  }
}

function updateFollowBtnUi(): void {
  if (!trackedAmbulanceId) {
    btnFollowAmb.textContent = "Follow Amb";
    btnFollowAmb.classList.remove("active");
    return;
  }
  const ids = vehicleManager.getAmbulanceIds();
  const idx = ids.indexOf(trackedAmbulanceId);
  const label = idx >= 0 ? `Amb #${idx + 1}/${ids.length}` : trackedAmbulanceId;
  btnFollowAmb.textContent = label;
  btnFollowAmb.classList.add("active");
}

function releaseCameraLocks(): void {
  focusedJunctionId = null;
  trackedAmbulanceId = null;
  lastTrackedAmbPos = null;
  activeTransition = null;
  updateFocusCardUi();
  updateFollowBtnUi();
}

function focusJunction(jid: string): void {
  if (!city) return;
  const center = city.getJunctionCenters().get(jid);
  if (!center) return;
  trackedAmbulanceId = null;
  lastTrackedAmbPos = null;
  focusedJunctionId = jid;
  updateFollowBtnUi();
  updateFocusCardUi();
  const endLook = new THREE.Vector3(center.x, 0.5, center.z);
  const endPos = new THREE.Vector3(center.x + 42, 36, center.z + 46);
  startFlyTo(endPos, endLook, 700);
}

function selectAmbulance(vid: string): void {
  const pos = vehicleManager.getAmbulancePositionById(vid);
  if (!pos) return;
  focusedJunctionId = null;
  updateFocusCardUi();
  trackedAmbulanceId = vid;
  lastTrackedAmbPos = pos.clone();
  updateFollowBtnUi();
  const endLook = new THREE.Vector3(pos.x, 1.5, pos.z);
  const endPos = new THREE.Vector3(pos.x + 15, 11, pos.z + 18);
  startFlyTo(endPos, endLook, 650);
}

function setOverviewCamera(smooth = true): void {
  releaseCameraLocks();
  const endLook = networkCenter.clone();
  const endPos = new THREE.Vector3(networkCenter.x, 420, networkCenter.z + 490);
  if (smooth) {
    startFlyTo(endPos, endLook, 700);
  } else {
    controls.target.copy(endLook);
    camera.position.copy(endPos);
    controls.update();
  }
}

controls.addEventListener("start", () => {
  activeTransition = null;
});

canvas.addEventListener(
  "wheel",
  () => {
    activeTransition = null;
  },
  { passive: true }
);

canvas.addEventListener("pointerdown", (ev: PointerEvent) => {
  pointerDownX = ev.clientX;
  pointerDownY = ev.clientY;
});

canvas.addEventListener("pointerup", (ev: PointerEvent) => {
  if (duelCtrl?.isActive() || replayCtrl?.isActive()) return;
  const dist = Math.hypot(ev.clientX - pointerDownX, ev.clientY - pointerDownY);
  if (dist >= 5) return;

  if (leftPanel.classList.contains("drawer-open")) {
    setDrawerOpen(false);
  }

  const rect = canvas.getBoundingClientRect();
  pointerNdc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNdc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointerNdc, camera);

  const ambTargets = vehicleManager.getAmbulanceRaycastTargets();
  if (ambTargets.length > 0) {
    const ambHits = raycaster.intersectObjects(ambTargets, false);
    if (ambHits.length > 0) {
      const ambId = String(ambHits[0].object.userData.ambulanceId ?? "");
      if (ambId) {
        selectAmbulance(ambId);
        return;
      }
    }
  }

  if (city) {
    const jTargets = city.getJunctionRaycastTargets();
    if (jTargets.length > 0) {
      const jHits = raycaster.intersectObjects(jTargets, false);
      if (jHits.length > 0) {
        const jid = String(jHits[0].object.userData.junctionId ?? "");
        if (jid) {
          focusJunction(jid);
        }
      }
    }
  }
});

window.addEventListener("keydown", (ev: KeyboardEvent) => {
  const tag = (ev.target as HTMLElement | null)?.tagName;
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
  if (duelCtrl?.isActive() || replayCtrl?.isActive()) return;

  if (ev.key >= "1" && ev.key <= "6") {
    focusJunction(`J${ev.key}`);
  } else if (ev.key === "0" || ev.key === "o" || ev.key === "O") {
    setOverviewCamera(true);
  } else if (ev.key === "Escape") {
    evalModal.classList.add("hidden");
    setDrawerOpen(false);
    releaseCameraLocks();
  }
});

function buildJunctionCards(junctions: string[]): void {
  junctionOrder = [...junctions];
  signalsGrid.innerHTML = "";
  junctionCards.clear();
  for (const jid of junctions) {
    const card = document.createElement("div");
    card.className = "sig-card";
    card.dataset.jid = jid;
    card.title = `Click to focus ${jid} (or press ${jid.replace("J", "")})`;

    const head = document.createElement("div");
    head.className = "sig-head";
    const title = document.createElement("span");
    title.textContent = jid;
    const dot = document.createElement("span");
    dot.className = "sig-dot";
    head.append(title, dot);

    const phaseEl = document.createElement("span");
    phaseEl.className = "sig-phase";
    phaseEl.textContent = "0: EW Thru+L";

    card.append(head, phaseEl);
    card.addEventListener("click", () => focusJunction(jid));
    signalsGrid.appendChild(card);
    junctionCards.set(jid, { card, dot, phaseEl });
  }
}

function applyQuality(preset: QualityPreset): void {
  currentQuality = preset;
  document.querySelectorAll<HTMLButtonElement>(".q-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.quality === preset);
  });

  if (preset === "low") {
    renderer.setPixelRatio(1);
    renderer.shadowMap.enabled = false;
    sunLight.castShadow = false;
  } else if (preset === "medium") {
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
    renderer.shadowMap.enabled = true;
    sunLight.castShadow = true;
    sunLight.shadow.mapSize.set(1024, 1024);
    sunLight.shadow.map?.dispose();
    sunLight.shadow.map = null;
  } else {
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    sunLight.castShadow = true;
    sunLight.shadow.mapSize.set(2048, 2048);
    sunLight.shadow.map?.dispose();
    sunLight.shadow.map = null;
  }
  city?.setQuality(preset);
}

function normalizeUiController(rawCtrl: string | undefined): ControllerName {
  if (!rawCtrl) return currentController;
  const key = rawCtrl.trim().toLowerCase();
  if (ACTIVE_TO_UI_CONTROLLER[key]) {
    return ACTIVE_TO_UI_CONTROLLER[key];
  }
  if (catalogById.has(key)) {
    return key as ControllerName;
  }
  return "fixed";
}

function getControllerDisplayLabel(rawCtrl: string | undefined): string {
  const canonical = normalizeUiController(rawCtrl);
  return (
    catalogById.get(canonical)?.label ??
    FALLBACK_CONTROLLER_LABELS[canonical] ??
    canonical
  );
}

function isControllerAvailable(ctrl: ControllerName): boolean {
  const entry = catalogById.get(ctrl);
  if (entry !== undefined) return Boolean(entry.available);
  return availableControllerSet.has(ctrl);
}

function populateControllerCatalog(status: StatusPayload): void {
  catalogById.clear();
  availableControllerSet = new Set(status.available_controllers ?? []);

  const catalog = status.controller_catalog ?? [];
  for (const entry of catalog) {
    catalogById.set(entry.id, entry);
  }
  if (catalog.length > 0) {
    latestCatalog = [...catalog];
  } else {
    latestCatalog = (status.controllers ?? []).map((cid) => {
      const canonical = normalizeUiController(cid);
      return {
        id: canonical,
        label: FALLBACK_CONTROLLER_LABELS[canonical] ?? canonical,
        category: "Controllers",
        available: availableControllerSet.has(canonical),
      };
    });
  }

  controllerSelect.innerHTML = "";

  if (catalog.length > 0) {
    const groups = new Map<string, ControllerCatalogEntry[]>();
    for (const entry of catalog) {
      const groupName = entry.category || entry.group || "Controllers";
      const list = groups.get(groupName);
      if (list) list.push(entry);
      else groups.set(groupName, [entry]);
    }
    for (const [groupName, entries] of groups.entries()) {
      const optGroup = document.createElement("optgroup");
      optGroup.label = groupName;
      for (const entry of entries) {
        const opt = document.createElement("option");
        opt.value = entry.id;
        opt.textContent = entry.available ? entry.label : `${entry.label} (unavailable)`;
        opt.disabled = !entry.available;
        optGroup.appendChild(opt);
      }
      controllerSelect.appendChild(optGroup);
    }
  } else {
    for (const cid of status.controllers ?? []) {
      const canonical = normalizeUiController(cid);
      const opt = document.createElement("option");
      opt.value = canonical;
      const avail = availableControllerSet.has(canonical);
      const label = FALLBACK_CONTROLLER_LABELS[canonical] ?? canonical;
      opt.textContent = avail ? label : `${label} (unavailable)`;
      opt.disabled = !avail;
      controllerSelect.appendChild(opt);
    }
  }

  const quickBtns = Array.from(document.querySelectorAll<HTMLButtonElement>(".c-btn"));
  const isV2Mode = Boolean(catalogById.get("cond_prot_24p")?.available || catalogById.get("phase6_v2_preview")?.available);
  if (isV2Mode && quickBtns.length >= 4) {
    quickBtns[2].dataset.ctrl = "cond_prot_24p";
    quickBtns[3].dataset.ctrl = catalogById.get("phase6_v2_preview")?.available ? "phase6_v2_preview" : "blocker_aware_16p";
  }
  quickBtns.forEach((btn) => {
    const ctrl = btn.dataset.ctrl as ControllerName | undefined;
    if (!ctrl) return;
    const avail = isControllerAvailable(ctrl);
    btn.disabled = !avail;
    const label = getControllerDisplayLabel(ctrl);
    btn.textContent = label;
    btn.title = avail ? label : `${label} (required assets missing)`;
  });
}

function updateControllerUi(rawCtrl: string): void {
  const mapped = normalizeUiController(rawCtrl);
  currentController = mapped;
  document.querySelectorAll<HTMLButtonElement>(".c-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.ctrl === mapped);
  });
  const hasOption = Array.from(controllerSelect.options).some(
    (opt) => opt.value === mapped
  );
  if (hasOption) {
    controllerSelect.value = mapped;
  }
}

function requestControllerChange(ctrl: ControllerName): void {
  if (!isControllerAvailable(ctrl)) {
    updateControllerUi(lastConfirmedController);
    showToast(`${getControllerDisplayLabel(ctrl)} is unavailable (missing model assets).`);
    return;
  }
  pendingController = ctrl;
  updateControllerUi(ctrl);
  wsClient.send({ cmd: "set_controller", value: ctrl });
}

function extractJunctionIds(
  preempted: Array<PreemptedJunctionInfo | string> = []
): string[] {
  return preempted.map((item) =>
    typeof item === "string" ? item : item.junction_id
  );
}

function updatePreemptionBanner(
  preemptionEnabled: boolean,
  preempted: Array<PreemptedJunctionInfo | string> = [],
  ambulances: AmbulanceTelemetry[] = []
): void {
  lastPreemptionEnabled = preemptionEnabled;
  const jids = extractJunctionIds(preempted);
  lastPreemptedCount = preemptionEnabled ? jids.length : 0;

  if (preemptionEnabled && jids.length > 0) {
    const labels = preempted.map((item) => {
      if (typeof item === "string") return item;
      const parts = [item.junction_id];
      if (item.fsm_state) parts.push(item.fsm_state);
      if ((item.compatible_amb_ids?.length ?? 0) >= 2) {
        parts.push(`×${item.compatible_amb_ids!.length}`);
      }
      return parts.join(":");
    });
    preemptBanner.textContent = `Preemption ACTIVE: ${labels.join(", ")}`;
    preemptBanner.classList.remove("hidden", "neutral");
    preemptBanner.classList.add("active");
    return;
  }
  if (preemptionEnabled) {
    preemptBanner.textContent = "Preemption STANDBY";
    preemptBanner.classList.remove("hidden", "active", "neutral");
    return;
  }
  if (ambulances.length > 0) {
    preemptBanner.textContent = "No Preemption";
    preemptBanner.classList.remove("hidden", "active");
    preemptBanner.classList.add("neutral");
    return;
  }
  preemptBanner.classList.add("hidden");
  preemptBanner.classList.remove("active", "neutral");
}

function updateAmbulanceTelemetryUi(ambulances: AmbulanceTelemetry[] = []): void {
  if (ambulances.length === 0) {
    corridorPill.classList.add("hidden");
    corridorPill.classList.remove("stalled");
    return;
  }
  let totalTravel = 0.0;
  let maxTravel = 0.0;
  const blockedReasons: string[] = [];
  let waitingCount = 0;
  for (const amb of ambulances) {
    const trv = Number(amb.travel_sec ?? 0.0);
    totalTravel += trv;
    if (trv > maxTravel) maxTravel = trv;
    if (amb.is_stalled || amb.blocked) {
      blockedReasons.push(amb.blockage_reason || "blocked");
    }
    if (amb.waiting_for_priority) waitingCount += 1;
  }
  const avgTravel = totalTravel / ambulances.length;
  const waitText = waitingCount > 0 ? ` · WAIT(${waitingCount})` : "";
  const stalledText =
    blockedReasons.length > 0
      ? ` · BLOCKED(${blockedReasons.length}: ${[...new Set(blockedReasons)].join("/")})`
      : "";
  ambCorridorVal.textContent = `${ambulances.length} · Avg ${avgTravel.toFixed(1)}s / Max ${maxTravel.toFixed(1)}s${waitText}${stalledText}`;
  corridorPill.classList.toggle("stalled", blockedReasons.length > 0);
  corridorPill.classList.remove("hidden");
}

function buildClearanceBars(
  approaches: Record<string, ApproachClearanceForecast> | undefined
): HTMLDivElement | null {
  if (!approaches) return null;
  const rows: Array<{ dir: string; maxVal: number; text: string }> = [];
  for (const dir of APPROACH_ORDER) {
    const f = approaches[dir];
    if (!f) continue;
    const tl = Math.max(0, Number(f.through_left_s ?? 0));
    const rt = Math.max(0, Number(f.right_s ?? 0));
    const peak = Math.max(tl, rt);
    if (peak <= 0.05) continue;
    rows.push({
      dir,
      maxVal: peak,
      text: `${tl.toFixed(1)}s · R ${rt.toFixed(1)}s`,
    });
  }
  if (rows.length === 0) return null;

  const grid = document.createElement("div");
  grid.className = "clearance-grid";
  for (const r of rows) {
    const rowEl = document.createElement("div");
    rowEl.className = "clearance-row";

    const dirEl = document.createElement("span");
    dirEl.className = "clearance-dir";
    dirEl.textContent = r.dir;

    const track = document.createElement("div");
    track.className = "clearance-bar-track";
    const fill = document.createElement("div");
    fill.className = r.maxVal >= 15 ? "clearance-bar-fill high" : "clearance-bar-fill";
    fill.style.width = `${Math.min(100, Math.round((r.maxVal / 25) * 100))}%`;
    track.appendChild(fill);

    const valEl = document.createElement("span");
    valEl.className = "clearance-val";
    valEl.textContent = r.text;

    rowEl.append(dirEl, track, valEl);
    grid.appendChild(rowEl);
  }
  return grid;
}

function updateAiWatchUi(
  corridor: Record<string, CorridorJunctionDetail> = {},
  clearances: Record<string, Record<string, ApproachClearanceForecast>> = {},
  preempted: Array<PreemptedJunctionInfo | string> = []
): void {
  const preemptInfoByJid = new Map<string, PreemptedJunctionInfo | null>();
  for (const item of preempted) {
    if (typeof item === "string") {
      preemptInfoByJid.set(item, null);
    } else {
      preemptInfoByJid.set(item.junction_id, item);
    }
  }

  const orderedJids = [
    ...new Set([
      ...junctionOrder,
      ...Object.keys(corridor),
      ...Object.keys(clearances),
      ...preemptInfoByJid.keys(),
    ]),
  ];

  const cards: HTMLDivElement[] = [];
  let activeAlertCount = 0;

  for (const jid of orderedJids) {
    const detail = corridor[jid];
    const hasPreempt = preemptInfoByJid.has(jid);
    const preemptInfo = preemptInfoByJid.get(jid) ?? null;
    const isPriority = Boolean(detail?.direct) || hasPreempt;
    const forced = detail?.forced ?? null;
    const isPreClear = !isPriority && forced !== null;
    const isWatch = !isPriority && !isPreClear && (detail?.requests?.length ?? 0) > 0;
    const clearanceBars = buildClearanceBars(clearances[jid]);

    const sigCard = junctionCards.get(jid)?.card;
    if (sigCard) {
      sigCard.classList.toggle("mode-priority", isPriority);
      sigCard.classList.toggle("mode-pre-clear", isPreClear);
      sigCard.classList.toggle("mode-watch", isWatch);
    }

    if (!isPriority && !isPreClear && !isWatch && !clearanceBars) {
      continue;
    }

    if (isPriority || isPreClear || isWatch) {
      activeAlertCount += 1;
    }

    const card = document.createElement("div");
    card.className = "watch-card";
    card.title = `Click to focus ${jid} in 3D`;
    card.addEventListener("click", () => focusJunction(jid));

    const head = document.createElement("div");
    head.className = "watch-card-head";

    const titleWrap = document.createElement("div");
    const jidEl = document.createElement("span");
    jidEl.className = "watch-jid";
    jidEl.textContent = jid;
    titleWrap.appendChild(jidEl);

    const activePhase =
      detail?.action ??
      (isPreClear ? forced : null) ??
      preemptInfo?.phase_id ??
      null;
    if (activePhase !== null && PHASE_SHORT_NAMES[activePhase]) {
      const phaseSpan = document.createElement("span");
      phaseSpan.className = "watch-phase";
      phaseSpan.textContent = PHASE_SHORT_NAMES[activePhase];
      titleWrap.appendChild(phaseSpan);
    }

    const badge = document.createElement("span");
    if (isPriority) {
      badge.className = "watch-badge priority";
      badge.textContent = "PRIORITY";
    } else if (isPreClear) {
      badge.className = "watch-badge pre-clear";
      badge.textContent = "PRE-CLEAR";
    } else if (isWatch) {
      badge.className = "watch-badge watch";
      badge.textContent = "WATCH";
    } else {
      badge.className = "watch-badge clearance";
      badge.textContent = "CLEARANCE";
    }
    head.append(titleWrap, badge);
    card.appendChild(head);

    const msgEl = document.createElement("div");
    msgEl.className = "watch-msg";
    const req =
      detail?.requests?.find((x) => x.phase === forced) ?? detail?.requests?.[0];
    if (isPriority) {
      const targetPhase =
        forced !== null && PHASE_SHORT_NAMES[forced]
          ? PHASE_SHORT_NAMES[forced]
          : preemptInfo && PHASE_SHORT_NAMES[preemptInfo.phase_id]
          ? PHASE_SHORT_NAMES[preemptInfo.phase_id]
          : "Priority";
      if (req) {
        msgEl.textContent = `Holding ${targetPhase} green · Amb ETA ${req.eta.toFixed(1)}s vs Queue clear ${req.clear.toFixed(1)}s${req.blocked ? " · Blocked" : ""}`;
      } else if (preemptInfo) {
        const ambLabel = preemptInfo.target_amb_id || "ambulance";
        msgEl.textContent = `Holding ${targetPhase} green · ${ambLabel} (${preemptInfo.hold_elapsed_sec.toFixed(0)}s)`;
      } else {
        msgEl.textContent = `Direct emergency priority active on ${targetPhase}.`;
      }
      card.appendChild(msgEl);
    } else if (isPreClear) {
      const drainPhase =
        forced !== null && PHASE_SHORT_NAMES[forced]
          ? PHASE_SHORT_NAMES[forced]
          : "corridor";
      if (req) {
        msgEl.textContent = `Draining ${drainPhase} ahead of arrival · Amb ETA ${req.eta.toFixed(1)}s vs Clear ${req.clear.toFixed(1)}s`;
      } else {
        msgEl.textContent = `Early green draining ${drainPhase} queue for approaching ambulance.`;
      }
      card.appendChild(msgEl);
    } else if (isWatch && req) {
      const reqPhase = PHASE_SHORT_NAMES[req.phase] ?? "approach";
      msgEl.textContent = `Tracking ${req.hop}-hop upstream request (${reqPhase}) · ETA ${req.eta.toFixed(1)}s vs Clear ${req.clear.toFixed(1)}s`;
      card.appendChild(msgEl);
    } else {
      msgEl.textContent = "Predicted stop-line queue clearance times:";
      card.appendChild(msgEl);
    }

    if (clearanceBars) {
      card.appendChild(clearanceBars);
    }

    cards.push(card);
  }

  watchCountBadgeEl.textContent = String(activeAlertCount);
  watchCountBadgeEl.classList.toggle("active", activeAlertCount > 0);

  aiWatchListEl.innerHTML = "";
  if (cards.length === 0) {
    const empty = document.createElement("div");
    empty.className = "watch-empty";
    empty.textContent =
      "All junctions in normal policy mode — spawn an ambulance or wait for corridor demand.";
    aiWatchListEl.appendChild(empty);
    return;
  }

  if (activeAlertCount === 0) {
    const calmNote = document.createElement("div");
    calmNote.className = "watch-empty";
    calmNote.textContent =
      "No active ambulance reservations — live stop-line clearance forecasts below:";
    aiWatchListEl.appendChild(calmNote);
  }
  for (const c of cards) {
    aiWatchListEl.appendChild(c);
  }
}

function applyScenarioFocusTarget(target: string | undefined): void {
  if (!target) return;
  if (target === "overview") {
    setOverviewCamera(true);
    return;
  }
  if (target === "amb") {
    const ids = vehicleManager.getAmbulanceIds();
    if (ids.length > 0) {
      selectAmbulance(ids[0]);
      return;
    }
    focusJunction("J2");
    return;
  }
  if (junctionCards.has(target)) {
    focusJunction(target);
  }
}

function updateScenarioBannerUi(banner?: ScenarioDirectorInfo): void {
  if (!banner || !banner.title) {
    scenarioBanner.classList.add("hidden");
    scenarioBannerTitle.textContent = "";
    scenarioBannerSub.textContent = "";
    scenarioBannerMeta.textContent = "";
    return;
  }
  scenarioBanner.classList.remove("hidden");
  scenarioBannerTitle.textContent = banner.title;
  scenarioBannerSub.textContent = banner.subtitle;
  const parts = [`${banner.active_vehicles}/${banner.active_cap} veh`];
  if (banner.rain_mode) {
    parts.push(`${Math.round(banner.speed_factor * 100)}% speed`);
  }
  scenarioBannerMeta.textContent = parts.join(" · ");

  if (banner.transition_seq > lastAppliedTransitionSeq) {
    lastAppliedTransitionSeq = banner.transition_seq;
    applyScenarioFocusTarget(banner.recommended_focus);
  }
}

function updateStressOverlayUi(stressMap?: Record<string, JunctionStressInfo>): void {
  if (!stressMap) {
    stressOverlay.classList.add("hidden");
    return;
  }
  const items = Object.values(stressMap).sort((a, b) => b.stress_pct - a.stress_pct);
  const stressed = items.filter((s) => s.spillback || s.stress_pct >= 50);

  renderStressOverlay(
    stressOverlay,
    stressOverlaySummary,
    stressOverlayList,
    stressed,
    (jid) => focusJunction(jid)
  );
}

function renderEvalSuite(suite: EvaluationSuite): void {
  activeEvalSuiteId = suite.id;
  evalMeta.textContent = suite.meta;
  evalFootnote.textContent = suite.footnote;

  evalTheadRow.replaceChildren();
  const isBaseline = suite.id === "held_out_baseline";
  const headers = isBaseline
    ? ["Controller", "Pax wait", "Amb delay", "Queue"]
    : ["Controller", "Pax wait", "Amb delay", "Amb trip"];
  for (const h of headers) {
    const th = document.createElement("th");
    th.textContent = h;
    evalTheadRow.appendChild(th);
  }

  evalTbody.replaceChildren();
  for (const row of suite.rows) {
    const tr = document.createElement("tr");
    if (
      row.controller === "IPPO-coop" ||
      row.controller === "MAPPO+Preempt" ||
      row.controller === "MAPPO + Priority"
    ) {
      tr.className = "highlight";
    }
    const cName = document.createElement("td");
    cName.textContent = row.controller;
    const cPax = document.createElement("td");
    cPax.textContent = row.pax_wait !== null ? `${row.pax_wait.toFixed(1)}s` : "-";
    const cAmb = document.createElement("td");
    cAmb.textContent = row.amb_delay !== null ? `${row.amb_delay.toFixed(1)}s` : "-";
    const cLast = document.createElement("td");
    if (isBaseline) {
      cLast.textContent = row.queue !== null ? row.queue.toFixed(1) : "-";
    } else {
      cLast.textContent =
        row.corridor_time !== null && row.corridor_time !== undefined
          ? `${row.corridor_time.toFixed(1)}s`
          : "-";
    }
    tr.append(cName, cPax, cAmb, cLast);
    evalTbody.appendChild(tr);
  }

  evalTabs.querySelectorAll<HTMLButtonElement>(".eval-tab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.suiteId === suite.id);
  });
}

async function openEvalModal(): Promise<void> {
  evalModal.classList.remove("hidden");
  if (!evalCache) {
    try {
      const res = await fetch(`${apiBase}/evaluation`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      evalCache = (await res.json()) as EvaluationPayload;
      if (evalCache.default_suite_id) {
        activeEvalSuiteId = evalCache.default_suite_id;
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Failed to load evaluation metrics.");
      return;
    }
  }

  evalTabs.replaceChildren();
  for (const s of evalCache.suites) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "eval-tab-btn";
    btn.dataset.suiteId = s.id;
    btn.textContent = s.label;
    btn.addEventListener("click", () => renderEvalSuite(s));
    evalTabs.appendChild(btn);
  }

  const chosen =
    evalCache.suites.find((s) => s.id === activeEvalSuiteId) ?? evalCache.suites[0];
  if (chosen) {
    renderEvalSuite(chosen);
  }
}

function updateSpillbackUi(
  outgoingOcc: Record<string, number> = {},
  spillEdges: string[] = []
): void {
  const worst = Object.entries(outgoingOcc).sort((a, b) => b[1] - a[1])[0];
  spillbackStatusEl.textContent = spillEdges.length
    ? `SPILLBACK ACTIVE · ${spillEdges.length} link${spillEdges.length === 1 ? "" : "s"} full · worst ${worst?.[0] ?? "link"} ${((worst?.[1] ?? 0) * 100).toFixed(0)}%`
    : `Spillback monitor · ${worst ? `worst ${worst[0]} ${(worst[1] * 100).toFixed(0)}%` : "no blocked links"}`;
  spillbackStatusEl.classList.toggle("active", spillEdges.length > 0);
}

function updatePauseUi(paused: boolean): void {
  isPaused = paused;
  btnPause.textContent = paused ? "Resume" : "Pause";
}

function updateSpeedUi(speed: number): void {
  currentSpeed = speed;
  speedSlider.value = String(speed);
  speedValEl.textContent = `${speed.toFixed(1)}x`;
}

function updateKpis(kpis: KpiState): void {
  kpiEls.paxWait.textContent = Number(kpis.avg_passenger_wait ?? 0).toFixed(1);
  kpiEls.ambDelay.textContent = Number(kpis.ambulance_delay ?? 0).toFixed(1);
  kpiEls.corridor.textContent = Number(kpis.corridor_time ?? 0).toFixed(1);
  kpiEls.queue.textContent = String(kpis.queue ?? 0);
  kpiEls.queueStats.textContent = `${Number(kpis.avg_queue ?? 0).toFixed(1)}/${kpis.max_queue ?? 0}`;
  kpiEls.throughput.textContent = String(kpis.throughput ?? 0);
  kpiEls.backlog.textContent = String(kpis.backlog ?? 0);
  kpiEls.teleports.textContent = String(kpis.teleports ?? 0);
}

function updateSignalCards(signals: Record<string, SignalState>): void {
  for (const [jid, sig] of Object.entries(signals)) {
    const card = junctionCards.get(jid);
    if (!card) continue;
    const phaseLabel = PHASE_SHORT_NAMES[sig.phase] ?? `Signal ${sig.phase}`;
    card.phaseEl.textContent = `${sig.phase}: ${phaseLabel}`;
    card.dot.classList.remove("yellow", "allred");
    if (sig.state.includes("y") || sig.state.includes("Y")) {
      card.dot.classList.add("yellow");
    } else if (!sig.state.includes("G") && !sig.state.includes("g")) {
      card.dot.classList.add("allred");
    }
  }
}

function setConnectionUi(state: ConnectionState): void {
  if (state === "connected") {
    connBadge.textContent = "Live";
    connBadge.className = "badge badge-ok";
  } else if (state === "reconnecting") {
    connBadge.textContent = "Reconnecting";
    connBadge.className = "badge badge-warn";
  } else {
    connBadge.textContent = "Connecting";
    connBadge.className = "badge badge-warn";
  }
}

function handleAuthoritativeController(
  msgEpoch: number | undefined,
  rawController: string | undefined,
  rawActiveController: string | undefined,
  preemptionEnabled: boolean,
  preempted: Array<PreemptedJunctionInfo | string>,
  ambulances: AmbulanceTelemetry[]
): boolean {
  const epoch = msgEpoch ?? lastControlEpoch;
  if (epoch < lastControlEpoch) {
    return false;
  }
  lastControlEpoch = epoch;

  const targetUi = normalizeUiController(rawActiveController ?? rawController);
  if (pendingController !== null) {
    if (targetUi === pendingController && epoch > 0) {
      pendingController = null;
    } else {
      return false;
    }
  }

  lastConfirmedController = targetUi;
  activeControllerLabel = String(rawActiveController ?? rawController ?? targetUi);
  updateControllerUi(targetUi);
  updatePreemptionBanner(preemptionEnabled, preempted, ambulances);
  return true;
}

const wsClient = new SimWsClient({
  onConnectionChange: setConnectionUi,
  onMessage: (msg: ServerMessage) => {
    if (msg.type === "controller_ack") {
      if (msg.control_epoch < lastControlEpoch) return;
      lastControlEpoch = msg.control_epoch;
      pendingController = null;
      const canonical = normalizeUiController(
        String(msg.active_controller ?? msg.controller)
      );
      lastConfirmedController = canonical;
      activeControllerLabel = String(msg.active_controller ?? msg.controller);
      updateControllerUi(canonical);
      updatePreemptionBanner(
        Boolean(msg.preemption_enabled),
        msg.preempted_junctions ?? [],
        []
      );
      city?.updateCorridorVisuals({}, []);
      city?.updateAmbulanceRoutes({}, false);
      updateAiWatchUi({}, {}, []);
      return;
    }

    if (msg.type === "tick") {
      const ambulances = msg.ambulances ?? [];
      const preempted = msg.preempted_junctions ?? [];
      const preemptionEnabled = Boolean(msg.preemption_enabled);
      const accepted = handleAuthoritativeController(
        msg.control_epoch,
        String(msg.controller),
        msg.active_controller ? String(msg.active_controller) : undefined,
        preemptionEnabled,
        preempted,
        ambulances
      );
      if (!accepted) return;

      simTimeEl.textContent = msg.t.toFixed(1);
      updateAmbulanceTelemetryUi(ambulances);

      const corridor = msg.corridor ?? {};
      const clearances = msg.clearances ?? {};
      updateAiWatchUi(corridor, clearances, preempted);

      vehicleManager.pushTick(msg.t, msg.vehicles);
      pedestrianManager.pushTick(msg.t, msg.pedestrians);
      city?.updateSignals(msg.signals);
      city?.updatePedestrianCrossings?.(msg.pedestrian_crossings);
      city?.updateCorridorVisuals(corridor, preempted);
      city?.updateSpillback(msg.outgoing_occ ?? {}, msg.spillback_edges ?? []);
      updateSpillbackUi(msg.outgoing_occ ?? {}, msg.spillback_edges ?? []);

      const showAmbRoutes = preemptionEnabled && preempted.length > 0;
      city?.updateAmbulanceRoutes(msg.ambulance_routes ?? {}, showAmbRoutes);

      if (msg.scenario) {
        if (pendingScenarioSelect === msg.scenario) {
          pendingScenarioSelect = null;
        }
        if (pendingScenarioSelect === null) {
          scenarioSelect.value = msg.scenario;
        }
      }
      updateScenarioBannerUi(msg.scenario_director);
      updateStressOverlayUi(msg.junction_stress);

      updateSignalCards(msg.signals);
      updateKpis(msg.kpis);
      kpiChart.push(
        msg.t,
        getControllerDisplayLabel(String(msg.active_controller ?? msg.controller)),
        Number(msg.kpis.avg_passenger_wait ?? 0),
        Number(msg.kpis.queue ?? 0)
      );
    } else if (msg.type === "scenario_switched") {
      if (msg.scenario) {
        pendingScenarioSelect = null;
        scenarioSelect.value = msg.scenario;
      }
      updateScenarioBannerUi(msg.scenario_director);
    } else if (msg.type === "status") {
      const ambulances = msg.ambulances ?? [];
      const preempted = msg.preempted_junctions ?? [];
      const preemptionEnabled = Boolean(msg.preemption_enabled);
      const accepted = handleAuthoritativeController(
        msg.control_epoch,
        String(msg.controller),
        msg.active_controller ? String(msg.active_controller) : undefined,
        preemptionEnabled,
        preempted,
        ambulances
      );
      if (!accepted) return;

      updateAmbulanceTelemetryUi(ambulances);
      updatePauseUi(msg.paused);
      updateSpeedUi(msg.speed);
      if (pendingScenarioSelect === msg.scenario) {
        pendingScenarioSelect = null;
      }
      if (pendingScenarioSelect === null && msg.scenario) {
        scenarioSelect.value = msg.scenario;
      }
      seedInput.value = String(msg.seed);
      updateScenarioBannerUi(msg.scenario_director);
      updateStressOverlayUi(msg.junction_stress);
    } else if (msg.type === "reset_done") {
      if (msg.control_epoch !== undefined && msg.control_epoch < lastControlEpoch) {
        return;
      }
      if (msg.control_epoch !== undefined) {
        lastControlEpoch = msg.control_epoch;
      }
      trackedAmbulanceId = null;
      lastTrackedAmbPos = null;
      updateFollowBtnUi();
      vehicleManager.clear();
      pedestrianManager.clear();
      corridorPill.classList.add("hidden");
      corridorPill.classList.remove("stalled");
      updatePreemptionBanner(Boolean(msg.preemption_enabled), [], []);
      city?.updateCorridorVisuals({}, []);
      city?.updateAmbulanceRoutes({}, false);
      updateAiWatchUi({}, {}, []);
      updateSpillbackUi({}, []);
      updateStressOverlayUi(undefined);
      scenarioBanner.classList.add("hidden");
      lastAppliedTransitionSeq = -1;
      pendingScenarioSelect = null;
      kpiChart.clear();
      updatePauseUi(false);
      simTimeEl.textContent = "0.0";
      if (msg.scenario) scenarioSelect.value = msg.scenario;
      if (msg.seed !== undefined) seedInput.value = String(msg.seed);
    } else if (msg.type === "error") {
      pendingController = null;
      updateControllerUi(lastConfirmedController);
      showToast(msg.message);
    }
  },
});

async function bootstrap(): Promise<void> {
  const [netRes, statusRes] = await Promise.all([
    fetch(`${apiBase}/network`),
    fetch(`${apiBase}/status`),
  ]);
  if (!netRes.ok || !statusRes.ok) {
    throw new Error("Failed to load /network or /status from backend.");
  }
  const network = (await netRes.json()) as NetworkPayload;
  const status = (await statusRes.json()) as StatusPayload;

  networkCenter = new THREE.Vector3(
    network.bounds.center[0],
    0,
    -network.bounds.center[1]
  );
  sunLight.target.position.copy(networkCenter);
  sunLight.position.copy(networkCenter).add(SUN_OFFSET);

  city = buildCityScene(network, renderer.capabilities.getMaxAnisotropy());
  scene.add(city.root);
  replayCtrl = new JudgeReplayController(network);
  duelCtrl = new LiveDuelController(network, showToast);
  buildJunctionCards(network.junctions_order);
  applyQuality(currentQuality);
  setOverviewCamera(false);

  populateControllerCatalog(status);

  if (status.control_epoch !== undefined) {
    lastControlEpoch = status.control_epoch;
  }
  const initialCanonical = normalizeUiController(
    String(status.active_controller ?? status.controller)
  );
  lastConfirmedController = initialCanonical;
  activeControllerLabel = String(status.active_controller ?? status.controller);
  updateControllerUi(initialCanonical);
  updatePreemptionBanner(
    Boolean(status.preemption_enabled),
    status.preempted_junctions ?? [],
    status.ambulances ?? []
  );
  updateAmbulanceTelemetryUi(status.ambulances ?? []);
  updateAiWatchUi(
    status.corridor ?? {},
    status.clearances ?? {},
    status.preempted_junctions ?? []
  );
  city.updateCorridorVisuals(
    status.corridor ?? {},
    status.preempted_junctions ?? []
  );
  updatePauseUi(status.paused);
  updateSpeedUi(status.speed);
  scenarioSelect.value = status.scenario;
  seedInput.value = String(status.seed);
  if (status.scenario_director) {
    lastAppliedTransitionSeq = status.scenario_director.transition_seq;
    updateScenarioBannerUi(status.scenario_director);
  }
  updateStressOverlayUi(status.junction_stress);

  wsClient.connect();

  const params = new URLSearchParams(window.location.search);
  if (params.get("duel") === "1") {
    openDuelMode(
      params.get("left") ?? undefined,
      params.get("right") ?? undefined,
      params.get("scenario") ?? undefined
    );
  }
}

document.querySelectorAll<HTMLButtonElement>(".panel-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab;
    if (tab) switchSidebarTab(tab);
  });
});

btnToggleDrawer.addEventListener("click", () => {
  setDrawerOpen(!leftPanel.classList.contains("drawer-open"));
});

document.querySelectorAll<HTMLButtonElement>(".q-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const q = btn.dataset.quality as QualityPreset;
    if (q) applyQuality(q);
  });
});

document.querySelectorAll<HTMLButtonElement>(".c-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const ctrl = btn.dataset.ctrl as ControllerName | undefined;
    if (ctrl && !btn.disabled) {
      requestControllerChange(ctrl);
    }
  });
});

controllerSelect.addEventListener("change", () => {
  const ctrl = controllerSelect.value as ControllerName;
  if (ctrl) {
    requestControllerChange(ctrl);
  }
});

btnPause.addEventListener("click", () => {
  wsClient.send({ cmd: "pause", value: !isPaused });
});

speedSlider.addEventListener("input", () => {
  const val = Number(speedSlider.value);
  updateSpeedUi(val);
  wsClient.send({ cmd: "set_speed", value: val });
});

btnReset.addEventListener("click", () => {
  const scenario = scenarioSelect.value;
  const seed = Math.max(0, Number.parseInt(seedInput.value || "0", 10) || 0);
  pendingScenarioSelect = scenario;
  wsClient.send({ cmd: "reset", scenario, seed });
});

scenarioSelect.addEventListener("change", () => {
  const scenario = scenarioSelect.value;
  if (!scenario) return;
  pendingScenarioSelect = scenario;
  wsClient.send({ cmd: "switch_scenario", scenario });
});

btnEvalMetrics.addEventListener("click", () => {
  openEvalModal().catch(() => {});
});

btnHideEval.addEventListener("click", () => {
  evalModal.classList.add("hidden");
});

evalModal.addEventListener("click", (ev: MouseEvent) => {
  if (ev.target === evalModal) {
    evalModal.classList.add("hidden");
  }
});

btnSpawnAmb.addEventListener("click", () => {
  wsClient.send({ cmd: "spawn_ambulance" });
});

btnOverview.addEventListener("click", () => {
  setOverviewCamera(true);
});

btnFollowAmb.addEventListener("click", () => {
  const ids = vehicleManager.getAmbulanceIds();
  if (ids.length === 0) {
    releaseCameraLocks();
    showToast("No active ambulance yet — click 'Spawn Ambulance' or wait for one.");
    return;
  }
  const curIdx = trackedAmbulanceId ? ids.indexOf(trackedAmbulanceId) : -1;
  const nextId = ids[(curIdx + 1) % ids.length];
  selectAmbulance(nextId);
});

btnToggleChart.addEventListener("click", () => {
  const collapsed = chartBody.classList.toggle("hidden");
  btnToggleChart.textContent = collapsed ? "Show" : "Hide";
});

function openDuelMode(
  preferredLeft?: string,
  preferredRight?: string,
  preferredScenario?: string
): void {
  if (!duelCtrl) {
    showToast("3D viewer is still initializing.");
    return;
  }
  if (replayCtrl?.isActive()) {
    replayCtrl.close();
  }
  setDrawerOpen(false);
  leftPanel.classList.add("hidden");
  chartPanel.classList.add("hidden");
  kpiDock.classList.add("hidden");
  duelCtrl.open(latestCatalog, preferredLeft, preferredRight, preferredScenario);
}

function closeDuelMode(): void {
  duelCtrl?.close();
  leftPanel.classList.remove("hidden");
  chartPanel.classList.remove("hidden");
  kpiDock.classList.remove("hidden");
}

btnDuelMode.addEventListener("click", () => {
  openDuelMode();
});

btnExitDuel.addEventListener("click", () => {
  closeDuelMode();
});

btnReplayMode.addEventListener("click", () => {
  if (!replayCtrl) return;
  setDrawerOpen(false);
  leftPanel.classList.add("hidden");
  chartPanel.classList.add("hidden");
  kpiDock.classList.add("hidden");
  replayCtrl.open(apiBase).catch((err) => {
    leftPanel.classList.remove("hidden");
    chartPanel.classList.remove("hidden");
    kpiDock.classList.remove("hidden");
    showToast(err instanceof Error ? err.message : "Failed to open replay.");
  });
});

btnExitReplay.addEventListener("click", () => {
  replayCtrl?.close();
  leftPanel.classList.remove("hidden");
  chartPanel.classList.remove("hidden");
  kpiDock.classList.remove("hidden");
});

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  replayCtrl?.resize();
  duelCtrl?.resize();
  if (window.innerWidth > 980 && leftPanel.classList.contains("drawer-open")) {
    setDrawerOpen(false);
  }
});

window.addEventListener("beforeunload", () => {
  duelCtrl?.dispose();
  replayCtrl?.dispose();
  wsClient.dispose();
});

let frameCount = 0;
let lastFpsSample = performance.now();

function animate(): void {
  requestAnimationFrame(animate);

  if (duelCtrl?.isActive()) {
    duelCtrl.tickRender();
    return;
  }

  if (replayCtrl?.isActive()) {
    replayCtrl.tickRender();
    return;
  }

  const now = performance.now();
  vehicleManager.update(currentSpeed, isPaused);
  pedestrianManager.update(currentSpeed, isPaused);
  city?.pulseEffects(now);

  if (activeTransition) {
    const rawT = (now - activeTransition.startTime) / activeTransition.durationMs;
    const t = Math.min(1, Math.max(0, rawT));
    const e = easeInOutCubic(t);
    camera.position.lerpVectors(activeTransition.startPos, activeTransition.endPos, e);
    controls.target.lerpVectors(activeTransition.startTarget, activeTransition.endTarget, e);
    if (t >= 1) {
      activeTransition = null;
    }
  } else if (trackedAmbulanceId) {
    const pos = vehicleManager.getAmbulancePositionById(trackedAmbulanceId);
    if (!pos) {
      const remaining = vehicleManager.getAmbulanceIds();
      if (remaining.length > 0) {
        selectAmbulance(remaining[0]);
      } else {
        trackedAmbulanceId = null;
        lastTrackedAmbPos = null;
        updateFollowBtnUi();
      }
    } else {
      if (lastTrackedAmbPos) {
        const dx = pos.x - lastTrackedAmbPos.x;
        const dz = pos.z - lastTrackedAmbPos.z;
        controls.target.x += dx;
        controls.target.z += dz;
        camera.position.x += dx;
        camera.position.z += dz;
      }
      lastTrackedAmbPos = pos.clone();
      updateFollowBtnUi();
    }
  }

  controls.update();
  controls.target.y = Math.max(0.0, controls.target.y);
  camera.position.y = Math.max(2.5, camera.position.y);

  sunLight.target.position.set(
    Math.round(controls.target.x / 4) * 4,
    0,
    Math.round(controls.target.z / 4) * 4
  );
  sunLight.position.copy(sunLight.target.position).add(SUN_OFFSET);
  sunLight.target.updateMatrixWorld();

  renderer.render(scene, camera);

  frameCount += 1;
  if (now - lastFpsSample >= 500) {
    const fps = Math.round((frameCount * 1000) / (now - lastFpsSample));
    fpsValEl.textContent = String(fps);
    frameCount = 0;
    lastFpsSample = now;
  }
}

bootstrap().catch((err) => {
  showToast(err instanceof Error ? err.message : "Failed to initialize 3D viewer.");
});
animate();

(window as unknown as Record<string, unknown>).__aicuxoraDebug = {
  setCamera: (
    px: number,
    py: number,
    pz: number,
    tx: number,
    ty: number,
    tz: number
  ) => {
    releaseCameraLocks();
    camera.position.set(px, Math.max(2.5, py), pz);
    controls.target.set(tx, Math.max(0.0, ty), tz);
    controls.update();
    renderer.render(scene, camera);
  },
  focusJunction: (jid: string) => focusJunction(jid),
  selectAmbulance: (vid: string) => selectAmbulance(vid),
  getCameraState: () => ({
    position: [camera.position.x, camera.position.y, camera.position.z],
    target: [controls.target.x, controls.target.y, controls.target.z],
    focusedJunctionId,
    trackedAmbulanceId,
    ambulanceIds: vehicleManager.getAmbulanceIds(),
  }),
  getStats: () => ({
    fps: Number(fpsValEl.textContent || "0"),
    drawCalls: renderer.info.render.calls,
    triangles: renderer.info.render.triangles,
    quality: currentQuality,
    simTime: simTimeEl.textContent,
    controlEpoch: lastControlEpoch,
    activeController: activeControllerLabel,
    preemptionEnabled: lastPreemptionEnabled,
    preemptedCount: lastPreemptedCount,
    vehicleGlbStatus: vehicleManager.getGlbLoadStatus(),
  }),
  setQuality: (q: QualityPreset) => applyQuality(q),
};
