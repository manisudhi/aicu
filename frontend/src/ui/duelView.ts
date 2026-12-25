import * as THREE from "three";
import type {
  ApproachClearanceForecast,
  ControllerCatalogEntry,
  CorridorJunctionDetail,
  DuelErrorMessage,
  DuelFrame,
  DuelScenarioSwitchedMessage,
  DuelSubframe,
  DuelTickPair,
  JunctionStressInfo,
  KpiState,
  NetworkPayload,
  PreemptedJunctionInfo,
  ScenarioDirectorInfo,
} from "../types";
import {
  type CityPaneInstance,
  createSyncedCityPane,
  disposeSyncedCityPane,
  focusJunctionPane,
  focusOverview,
  followAmbulance,
  resizeCityPane,
  syncPaneCameras,
  updateCityPaneControls,
} from "./cityPane";
import { renderStressOverlay } from "./stressOverlay";

const SIGNAL_SHORT_NAMES: Record<number, string> = {
  0: "EW Thru+L",
  1: "NS Thru+L",
  2: "EW Right",
  3: "NS Right",
  4: "N ALL",
  5: "E ALL",
  6: "S ALL",
  7: "W ALL",
};

const DUEL_CONTROLLER_ALIASES: Record<string, string> = {
  fixed_time: "fixed",
  max_pressure: "maxpressure",
  mappo_preempt_live: "mappo_preempt",
  mappo_live: "mappo_preempt",
  p3_ippo: "corridor",
  p3_ippo_live: "corridor",
};

function resolveDuelControllerAlias(raw: string | undefined): string | undefined {
  if (!raw) return undefined;
  const key = raw.trim().toLowerCase();
  if (!key) return undefined;
  return DUEL_CONTROLLER_ALIASES[key] ?? key;
}

const APPROACH_ORDER = ["N", "E", "S", "W"] as const;

const SCENARIO_DEFAULT_SEEDS: Record<string, number> = {
  amb_multi_junction: 0,
  amb_conflicting: 0,
  amb_compatible: 0,
  amb_three_plus: 0,
  amb_spillback: 0,
  amb_bus_blocked: 0,
  peak: 200,
  cars_light: 100,
  mixed: 100,
  rush_asymmetric: 100,
  spillback_stress: 100,
  ambulance_frequent: 100,
  bus_stop: 300,
  surge: 300,
  motorcycles: 300,
  rain: 300,
};

const SCENARIO_LABELS: Record<string, string> = {
  amb_multi_junction: "Multiple Junctions",
  amb_conflicting: "Conflicting Ambulances",
  amb_compatible: "Compatible EW Ambulances",
  amb_three_plus: "Three+ Converging Ambulances",
  amb_spillback: "Spillback Recovery",
  amb_bus_blocked: "Bus Obstruction Priority",
  peak: "Peak Hour",
  mixed: "Mixed Traffic",
  cars_light: "Light Traffic",
  rush_asymmetric: "Asymmetric Rush",
  spillback_stress: "Spillback Stress",
  ambulance_frequent: "Frequent Ambulances",
  bus_stop: "Bus Stop Obstruction",
  surge: "Demand Surge",
  motorcycles: "Motorcycle Surge",
  rain: "Rain (Reduced Speed)",
};

interface QueuedSubframePair {
  left: DuelSubframe;
  right: DuelSubframe;
  leftMeta: DuelFrame;
  rightMeta: DuelFrame;
}

interface PendingResetConfig {
  left: string;
  right: string;
  scenario: string;
  seed: number;
}

interface PaneUiRefs {
  select: HTMLSelectElement;
  aiBtn: HTMLButtonElement;
  metricsEl: HTMLDivElement;
  aiDrawer: HTMLDivElement;
  canvas: HTMLCanvasElement;
}

function resolveCompareWsUrl(): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const isViteDev = Boolean(
    (import.meta as unknown as { env?: { DEV?: boolean } }).env?.DEV
  );
  if (
    isViteDev ||
    window.location.port === "5173" ||
    window.location.port === "8000"
  ) {
    return `${proto}//${window.location.host}/ws/compare`;
  }
  return "ws://localhost:8000/ws/compare";
}

function frameToSubframe(frame: DuelFrame): DuelSubframe {
  return {
    t: frame.t,
    vehicles: frame.vehicles,
    signals: frame.signals,
    kpis: frame.metrics,
    ambulances: frame.ambulances,
    ambulance_routes: frame.ambulance_routes,
    preemption_enabled: frame.preemption_enabled,
    preempted_junctions: frame.preempted_junctions,
    corridor: frame.corridor,
    clearances: frame.clearances,
  };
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
    fill.className =
      r.maxVal >= 15 ? "clearance-bar-fill high" : "clearance-bar-fill";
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

export class LiveDuelController {
  private readonly network: NetworkPayload;
  private readonly onToast?: (msg: string) => void;

  private leftPane: CityPaneInstance | null = null;
  private rightPane: CityPaneInstance | null = null;
  private unsyncCameras: (() => void) | null = null;

  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  private retryCount = 0;

  private active = false;
  private playing = true;
  private speed = 1.0;
  private sessionDone = false;
  private socketError = false;
  private awaitingStepResponse = false;
  private hasAppliedFirstSubframe = false;
  private lastSubframeWallMs = 0;

  private catalog: ControllerCatalogEntry[] = [];
  private availableById = new Map<string, boolean>();
  private leftId = "fixed";
  private rightId = "corridor";
  private scenarioId = "amb_multi_junction";
  private seed = 0;

  private subframeQueue: QueuedSubframePair[] = [];
  private pendingReset: PendingResetConfig | null = null;
  private pendingDispatch: "dispatch" | "pair" | null = null;

  private trackedAmbId: string | null = null;
  private lastTrackedAmbPos: THREE.Vector3 | null = null;
  private lastTrackedSide: "left" | "right" | null = null;
  private leftAiOpen = false;
  private rightAiOpen = false;
  private currentSimTime = 0;
  private latestLeftSub: DuelSubframe | null = null;
  private latestRightSub: DuelSubframe | null = null;
  private lastAppliedTransitionSeq = -1;
  private pointerDownPos: { x: number; y: number } | null = null;
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointerNdc = new THREE.Vector2();

  private readonly overlayEl = document.getElementById("duel-overlay") as HTMLDivElement;
  private readonly statusBadgeEl = document.getElementById("duel-status-badge") as HTMLSpanElement;
  private readonly clockEl = document.getElementById("duel-clock") as HTMLElement;
  private readonly scenarioSelect = document.getElementById("duel-scenario-select") as HTMLSelectElement;
  private readonly seedInput = document.getElementById("duel-seed-input") as HTMLInputElement;
  private readonly resetBtn = document.getElementById("duel-reset-btn") as HTMLButtonElement;
  private readonly playBtn = document.getElementById("duel-play-btn") as HTMLButtonElement;
  private readonly speedSlider = document.getElementById("duel-speed") as HTMLInputElement;
  private readonly speedValEl = document.getElementById("duel-speed-val") as HTMLElement;
  private readonly overviewBtn = document.getElementById("duel-overview-btn") as HTMLButtonElement;
  private readonly followAmbBtn = document.getElementById("duel-follow-amb-btn") as HTMLButtonElement;
  private readonly dispatchBtn = document.getElementById("duel-dispatch-btn") as HTMLButtonElement;
  private readonly pairBtn = document.getElementById("duel-pair-btn") as HTMLButtonElement;
  private readonly summaryBar = document.getElementById("duel-summary-bar") as HTMLDivElement;
  private readonly junctionBtns = Array.from(
    document.querySelectorAll<HTMLButtonElement>("#duel-junction-bar .duel-j-btn")
  );
  private readonly bannerEl = document.getElementById("duel-scenario-banner") as HTMLDivElement;
  private readonly bannerTitleEl = document.getElementById("duel-banner-title") as HTMLElement;
  private readonly bannerSubEl = document.getElementById("duel-banner-sub") as HTMLElement;
  private readonly bannerMetaEl = document.getElementById("duel-banner-meta") as HTMLDivElement;
  private readonly stressOverlayEl = document.getElementById("duel-stress-overlay") as HTMLDivElement;
  private readonly stressSummaryEl = document.getElementById("duel-stress-summary") as HTMLElement;
  private readonly stressListEl = document.getElementById("duel-stress-list") as HTMLDivElement;

  private readonly leftRefs: PaneUiRefs = {
    select: document.getElementById("duel-left-select") as HTMLSelectElement,
    aiBtn: document.getElementById("duel-left-ai-btn") as HTMLButtonElement,
    metricsEl: document.getElementById("duel-left-metrics") as HTMLDivElement,
    aiDrawer: document.getElementById("duel-left-ai-drawer") as HTMLDivElement,
    canvas: document.getElementById("duel-canvas-left") as HTMLCanvasElement,
  };

  private readonly rightRefs: PaneUiRefs = {
    select: document.getElementById("duel-right-select") as HTMLSelectElement,
    aiBtn: document.getElementById("duel-right-ai-btn") as HTMLButtonElement,
    metricsEl: document.getElementById("duel-right-metrics") as HTMLDivElement,
    aiDrawer: document.getElementById("duel-right-ai-drawer") as HTMLDivElement,
    canvas: document.getElementById("duel-canvas-right") as HTMLCanvasElement,
  };

  constructor(network: NetworkPayload, onToast?: (msg: string) => void) {
    this.network = network;
    this.onToast = onToast;

    this.leftRefs.select.addEventListener("change", () => {
      const next = this.leftRefs.select.value;
      if (!next || next === this.rightId || !this.availableById.get(next)) {
        this.syncMutualExclusion();
        return;
      }
      this.leftId = next;
      this.syncMutualExclusion();
      this.restartRun();
    });

    this.rightRefs.select.addEventListener("change", () => {
      const next = this.rightRefs.select.value;
      if (!next || next === this.leftId || !this.availableById.get(next)) {
        this.syncMutualExclusion();
        return;
      }
      this.rightId = next;
      this.syncMutualExclusion();
      this.restartRun();
    });

    this.scenarioSelect.addEventListener("change", () => {
      const nextScenario = this.scenarioSelect.value;
      if (!nextScenario) return;
      this.scenarioId = nextScenario;
      if (
        this.ws &&
        this.ws.readyState === WebSocket.OPEN &&
        !this.sessionDone &&
        this.pendingReset === null
      ) {
        this.ws.send(
          JSON.stringify({
            cmd: "switch_scenario",
            scenario: nextScenario,
          })
        );
      } else {
        const defaultSeed = SCENARIO_DEFAULT_SEEDS[nextScenario] ?? 0;
        this.seed = defaultSeed;
        this.seedInput.value = String(defaultSeed);
        this.restartRun();
      }
    });

    this.seedInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        this.applySeedAndRestart();
      }
    });

    this.resetBtn.addEventListener("click", () => {
      this.applySeedAndRestart();
    });

    this.playBtn.addEventListener("click", () => {
      if (this.sessionDone && this.subframeQueue.length === 0) {
        this.restartRun();
        return;
      }
      this.playing = !this.playing;
      this.updatePlayBtnUi();
      this.lastSubframeWallMs = performance.now();
      if (this.playing) {
        this.maybePrefetchStep();
      }
    });

    this.speedSlider.addEventListener("input", () => {
      this.speed = Math.min(5.0, Math.max(0.5, Number(this.speedSlider.value) || 1.0));
      this.speedValEl.textContent = `${this.speed.toFixed(1)}x`;
    });

    this.overviewBtn.addEventListener("click", () => {
      this.releaseAmbulanceTracking();
      this.setFocusedJunction(null);
      if (this.leftPane) {
        focusOverview(this.leftPane, this.rightPane);
      }
    });

    for (const btn of this.junctionBtns) {
      btn.addEventListener("click", () => {
        const jid = btn.dataset.jid;
        if (jid) {
          this.focusJunctionSynced(jid);
        }
      });
    }

    const bindCanvasClick = (canvasEl: HTMLCanvasElement, getPane: () => CityPaneInstance | null) => {
      canvasEl.addEventListener("pointerdown", (ev: PointerEvent) => {
        this.pointerDownPos = { x: ev.clientX, y: ev.clientY };
      });
      canvasEl.addEventListener("pointerup", (ev: PointerEvent) => {
        if (!this.active || !this.pointerDownPos) return;
        const dist = Math.hypot(
          ev.clientX - this.pointerDownPos.x,
          ev.clientY - this.pointerDownPos.y
        );
        this.pointerDownPos = null;
        if (dist >= 5) return;
        const pane = getPane();
        if (!pane) return;
        const rect = canvasEl.getBoundingClientRect();
        this.pointerNdc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
        this.pointerNdc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
        this.raycaster.setFromCamera(this.pointerNdc, pane.camera);

        const ambTargets = pane.vehicles.getAmbulanceRaycastTargets();
        if (ambTargets.length > 0) {
          const hits = this.raycaster.intersectObjects(ambTargets, false);
          if (hits.length > 0) {
            const ambId = String(hits[0].object.userData.ambulanceId ?? "");
            if (ambId) {
              this.setFocusedJunction(null);
              this.trackedAmbId = ambId;
              this.lastTrackedAmbPos = null;
              this.updateFollowTracking();
              return;
            }
          }
        }

        const jTargets = pane.city.getJunctionRaycastTargets();
        if (jTargets.length > 0) {
          const jHits = this.raycaster.intersectObjects(jTargets, false);
          if (jHits.length > 0) {
            const jid = String(jHits[0].object.userData.junctionId ?? "");
            if (jid) {
              this.focusJunctionSynced(jid);
            }
          }
        }
      });
    };

    bindCanvasClick(this.leftRefs.canvas, () => this.leftPane);
    bindCanvasClick(this.rightRefs.canvas, () => this.rightPane);

    window.addEventListener("keydown", (ev: KeyboardEvent) => {
      if (!this.active) return;
      const tag = (ev.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (ev.key >= "1" && ev.key <= "6") {
        this.focusJunctionSynced(`J${ev.key}`);
      } else if (ev.key === "0" || ev.key === "o" || ev.key === "O") {
        this.releaseAmbulanceTracking();
        this.setFocusedJunction(null);
        if (this.leftPane) focusOverview(this.leftPane, this.rightPane);
      } else if (ev.key === "Escape") {
        this.releaseAmbulanceTracking();
        this.setFocusedJunction(null);
      }
    });

    this.followAmbBtn.addEventListener("click", () => {
      this.cycleAmbulanceFollow();
    });

    this.dispatchBtn.addEventListener("click", () => {
      this.enqueueDispatch("dispatch");
    });

    this.pairBtn.addEventListener("click", () => {
      this.enqueueDispatch("pair");
    });

    this.leftRefs.aiBtn.addEventListener("click", () => {
      this.leftAiOpen = !this.leftAiOpen;
      this.leftRefs.aiBtn.classList.toggle("active", this.leftAiOpen);
      this.leftRefs.aiDrawer.classList.toggle("hidden", !this.leftAiOpen);
    });

    this.rightRefs.aiBtn.addEventListener("click", () => {
      this.rightAiOpen = !this.rightAiOpen;
      this.rightRefs.aiBtn.classList.toggle("active", this.rightAiOpen);
      this.rightRefs.aiDrawer.classList.toggle("hidden", !this.rightAiOpen);
    });
  }

  open(
    catalog: ControllerCatalogEntry[],
    preferredLeft?: string,
    preferredRight?: string,
    preferredScenario?: string
  ): void {
    this.catalog = catalog;
    this.populateSelects(catalog, preferredLeft, preferredRight);

    if (
      preferredScenario &&
      Object.prototype.hasOwnProperty.call(SCENARIO_DEFAULT_SEEDS, preferredScenario)
    ) {
      this.scenarioId = preferredScenario;
      this.scenarioSelect.value = preferredScenario;
      this.seed = SCENARIO_DEFAULT_SEEDS[preferredScenario] ?? 0;
      this.seedInput.value = String(this.seed);
    } else {
      this.scenarioId = this.scenarioSelect.value || "amb_multi_junction";
      this.seed = Math.max(
        0,
        Number.parseInt(this.seedInput.value || "0", 10) || 0
      );
    }

    this.overlayEl.classList.remove("hidden");
    this.active = true;
    this.playing = true;
    this.updatePlayBtnUi();

    this.disposePanes();
    this.leftPane = createSyncedCityPane(this.leftRefs.canvas, this.network);
    this.rightPane = createSyncedCityPane(this.rightRefs.canvas, this.network);
    this.unsyncCameras = syncPaneCameras(this.leftPane, this.rightPane);
    this.resize();
    focusOverview(this.leftPane, this.rightPane);

    const availableCount = Array.from(this.availableById.values()).filter(Boolean).length;
    if (availableCount < 2) {
      this.setStatus("Unavailable", "warn");
      const msg = "At least two available controllers are required for Live 3D Duel.";
      this.summaryBar.textContent = msg;
      this.onToast?.(msg);
      return;
    }

    this.resetVisualState();
    this.connectSocket();
  }

  close(): void {
    this.active = false;
    this.overlayEl.classList.add("hidden");
    this.closeSocket();
    this.clearQueues();
    this.releaseAmbulanceTracking();
    this.disposePanes();
  }

  dispose(): void {
    this.close();
  }

  isActive(): boolean {
    return this.active;
  }

  resize(): void {
    if (!this.active) return;
    if (this.leftPane) resizeCityPane(this.leftPane);
    if (this.rightPane) resizeCityPane(this.rightPane);
  }

  tickRender(): void {
    if (!this.active || !this.leftPane || !this.rightPane) return;

    const now = performance.now();
    if (this.playing) {
      const intervalMs = 1000.0 / Math.max(0.5, this.speed);
      if (
        this.subframeQueue.length > 0 &&
        now - this.lastSubframeWallMs >= intervalMs
      ) {
        const nextPair = this.subframeQueue.shift()!;
        this.lastSubframeWallMs = now;
        this.applySubframePair(nextPair);
      }

      this.maybePrefetchStep();

      if (this.sessionDone && this.subframeQueue.length === 0) {
        this.playing = false;
        this.updatePlayBtnUi();
        this.setStatus("Completed", "ok");
        this.updateSummaryBar(
          this.latestLeftSub,
          this.latestRightSub,
          "Episode complete — click Restart or switch models/scenario to duel again."
        );
      }
    }

    const animPaused = !this.playing || !this.hasAppliedFirstSubframe;

    this.leftPane.vehicles.update(this.speed, animPaused);
    this.rightPane.vehicles.update(this.speed, animPaused);
    this.leftPane.pedestrians.update(this.speed, animPaused);
    this.rightPane.pedestrians.update(this.speed, animPaused);
    this.leftPane.city.pulseEffects(now);
    this.rightPane.city.pulseEffects(now);

    this.updateFollowTracking();

    updateCityPaneControls(this.leftPane);
    updateCityPaneControls(this.rightPane);
    this.leftPane.renderer.render(this.leftPane.scene, this.leftPane.camera);
    this.rightPane.renderer.render(this.rightPane.scene, this.rightPane.camera);
  }

  private disposePanes(): void {
    this.unsyncCameras?.();
    this.unsyncCameras = null;
    if (this.leftPane) {
      disposeSyncedCityPane(this.leftPane);
      this.leftPane = null;
    }
    if (this.rightPane) {
      disposeSyncedCityPane(this.rightPane);
      this.rightPane = null;
    }
  }

  private populateSelects(
    catalog: ControllerCatalogEntry[],
    preferredLeft?: string,
    preferredRight?: string
  ): void {
    this.availableById.clear();
    for (const entry of catalog) {
      this.availableById.set(entry.id, Boolean(entry.available));
    }

    const buildOptions = (selectEl: HTMLSelectElement) => {
      selectEl.innerHTML = "";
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
          opt.textContent = entry.available
            ? entry.label
            : `${entry.label} (unavailable)`;
          opt.disabled = !entry.available;
          optGroup.appendChild(opt);
        }
        selectEl.appendChild(optGroup);
      }
    };

    buildOptions(this.leftRefs.select);
    buildOptions(this.rightRefs.select);

    const availIds = catalog.filter((e) => e.available).map((e) => e.id);
    if (availIds.length === 0) return;

    const normLeft = resolveDuelControllerAlias(preferredLeft);
    const normRight = resolveDuelControllerAlias(preferredRight);
    const validLeft = normLeft && this.availableById.get(normLeft) ? normLeft : undefined;
    const validRight = normRight && this.availableById.get(normRight) ? normRight : undefined;

    const pickValid = (candidate: string | undefined, fallbackList: string[]) => {
      if (candidate && this.availableById.get(candidate)) return candidate;
      for (const f of fallbackList) {
        if (this.availableById.get(f)) return f;
      }
      return availIds[0];
    };

    const leftFallbacks = ["fixed", "actuated", "maxpressure", ...availIds].filter(
      (id) => !validRight || id !== validRight
    );
    this.leftId = pickValid(validLeft, leftFallbacks);
    this.rightId = pickValid(
      validRight && validRight !== this.leftId ? validRight : undefined,
      ["corridor", "mappo_preempt", "p3_mappo", "p2_mappo_live", ...availIds].filter(
        (id) => id !== this.leftId
      )
    );
    if (this.rightId === this.leftId) {
      const alt = availIds.find((id) => id !== this.leftId);
      if (alt) this.rightId = alt;
    }

    this.syncMutualExclusion();
  }

  private syncMutualExclusion(): void {
    for (const opt of Array.from(this.leftRefs.select.options)) {
      const baseAvail = Boolean(this.availableById.get(opt.value));
      opt.disabled = !baseAvail || opt.value === this.rightId;
    }
    for (const opt of Array.from(this.rightRefs.select.options)) {
      const baseAvail = Boolean(this.availableById.get(opt.value));
      opt.disabled = !baseAvail || opt.value === this.leftId;
    }
    this.leftRefs.select.value = this.leftId;
    this.rightRefs.select.value = this.rightId;
  }

  private getControllerLabel(id: string): string {
    return this.catalog.find((c) => c.id === id)?.label ?? id;
  }

  private applySeedAndRestart(): void {
    const parsed = Number.parseInt(this.seedInput.value || "0", 10);
    this.seed = Number.isFinite(parsed) && parsed >= 0 ? parsed : 0;
    this.seedInput.value = String(this.seed);
    this.restartRun();
  }

  private restartRun(): void {
    if (!this.active) return;
    if (this.leftId === this.rightId) {
      this.onToast?.("Left and right models must be different.");
      return;
    }

    this.playing = true;
    this.updatePlayBtnUi();
    this.resetVisualState();

    const cfg: PendingResetConfig = {
      left: this.leftId,
      right: this.rightId,
      scenario: this.scenarioId,
      seed: this.seed,
    };

    if (this.ws && this.ws.readyState === WebSocket.OPEN && !this.sessionDone) {
      if (this.awaitingStepResponse) {
        this.pendingReset = cfg;
        this.setStatus("Switching…", "warn");
      } else {
        this.sendJsonResetAndFirstStep(cfg);
      }
    } else {
      this.closeSocket();
      this.connectSocket();
    }
  }

  private sendJsonResetAndFirstStep(cfg: PendingResetConfig): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    this.socketError = false;
    this.pendingReset = null;
    this.pendingDispatch = null;
    this.sessionDone = false;
    this.setStatus("Starting…", "warn");
    this.ws.send(
      JSON.stringify({
        cmd: "reset",
        left: cfg.left,
        right: cfg.right,
        scenario: cfg.scenario,
        seed: cfg.seed,
      })
    );
    this.sendStepCommand("step");
  }

  private clearQueues(): void {
    this.subframeQueue = [];
    this.awaitingStepResponse = false;
    this.pendingReset = null;
    this.pendingDispatch = null;
    this.sessionDone = false;
    this.hasAppliedFirstSubframe = false;
  }

  private resetVisualState(): void {
    this.subframeQueue = [];
    this.pendingDispatch = null;
    this.sessionDone = false;
    this.hasAppliedFirstSubframe = false;
    this.currentSimTime = 0;
    this.latestLeftSub = null;
    this.latestRightSub = null;
    this.lastAppliedTransitionSeq = -1;
    this.setFocusedJunction(null);
    this.bannerEl.classList.add("hidden");
    this.bannerTitleEl.textContent = "";
    this.bannerSubEl.textContent = "";
    this.bannerMetaEl.textContent = "";
    this.stressOverlayEl.classList.add("hidden");
    this.clockEl.textContent = "0.0";
    this.releaseAmbulanceTracking();

    for (const pane of [this.leftPane, this.rightPane]) {
      if (!pane) continue;
      pane.vehicles.clear();
      pane.pedestrians.clear();
      pane.city.updateCorridorVisuals({}, []);
      pane.city.updateAmbulanceRoutes({}, false);
    }

    this.renderMetricsStrip(this.leftRefs.metricsEl, null, null);
    this.renderMetricsStrip(this.rightRefs.metricsEl, null, null);
    this.updateAiDrawer(this.leftRefs, {}, {}, [], 0);
    this.updateAiDrawer(this.rightRefs, {}, {}, [], 0);
    this.updateSummaryBar(null, null, "Starting lockstep duel simulations…");
  }

  private connectSocket(): void {
    this.closeSocket();
    if (!this.active) return;

    this.socketError = false;
    this.setStatus("Connecting", "warn");
    const socket = new WebSocket(resolveCompareWsUrl());
    this.ws = socket;

    socket.onopen = () => {
      if (this.ws !== socket || !this.active) return;
      this.retryCount = 0;
      this.sessionDone = false;
      this.awaitingStepResponse = false;
      this.setStatus("Starting…", "warn");
      socket.send(
        JSON.stringify({
          left: this.leftId,
          right: this.rightId,
          scenario: this.scenarioId,
          seed: this.seed,
        })
      );
      this.sendStepCommand("step");
    };

    socket.onmessage = (event) => {
      if (this.ws !== socket || !this.active) return;
      let parsed: DuelTickPair | DuelErrorMessage | DuelScenarioSwitchedMessage;
      try {
        parsed = JSON.parse(String(event.data)) as
          | DuelTickPair
          | DuelErrorMessage
          | DuelScenarioSwitchedMessage;
      } catch {
        return;
      }

      if (!Array.isArray(parsed) && parsed.type === "scenario_switched") {
        this.scenarioId = parsed.scenario;
        this.scenarioSelect.value = parsed.scenario;
        this.updateDuelBannerUi(parsed.scenario_director);
        return;
      }

      if (!Array.isArray(parsed) && parsed.type === "error") {
        this.socketError = true;
        this.awaitingStepResponse = false;
        this.pendingReset = null;
        this.playing = false;
        this.updatePlayBtnUi();
        this.setStatus("Error", "warn");
        this.summaryBar.textContent = parsed.message;
        this.onToast?.(parsed.message);
        return;
      }

      if (!Array.isArray(parsed) || parsed.length !== 2) return;
      this.awaitingStepResponse = false;

      const [leftFrame, rightFrame] = parsed;
      const frameDone = Boolean(leftFrame.done || rightFrame.done);

      if (this.pendingReset) {
        const nextCfg = this.pendingReset;
        this.pendingReset = null;
        this.subframeQueue = [];
        if (frameDone) {
          this.pendingDispatch = null;
          this.sessionDone = false;
          this.connectSocket();
        } else {
          this.sendJsonResetAndFirstStep(nextCfg);
        }
        return;
      }

      this.sessionDone = frameDone;

      const lSubs =
        leftFrame.subframes?.length > 0
          ? leftFrame.subframes
          : [frameToSubframe(leftFrame)];
      const rSubs =
        rightFrame.subframes?.length > 0
          ? rightFrame.subframes
          : [frameToSubframe(rightFrame)];
      const count = Math.max(lSubs.length, rSubs.length);

      for (let i = 0; i < count; i++) {
        this.subframeQueue.push({
          left: lSubs[Math.min(i, lSubs.length - 1)],
          right: rSubs[Math.min(i, rSubs.length - 1)],
          leftMeta: leftFrame,
          rightMeta: rightFrame,
        });
      }

      if (!this.hasAppliedFirstSubframe && this.subframeQueue.length > 0) {
        const first = this.subframeQueue.shift()!;
        this.lastSubframeWallMs = performance.now();
        this.applySubframePair(first);
      }

      if (!this.sessionDone) {
        this.setStatus("Live", "ok");
      }
      this.maybePrefetchStep();
    };

    socket.onerror = () => {
      // Handled in onclose
    };

    socket.onclose = (ev) => {
      if (this.ws !== socket) return;
      this.ws = null;
      this.awaitingStepResponse = false;
      if (!this.active) return;

      if (
        (ev.code === 1013 || (ev.code === 1006 && !this.hasAppliedFirstSubframe)) &&
        this.retryCount < 4 &&
        !this.socketError
      ) {
        this.retryCount += 1;
        this.setStatus("Busy — retrying", "warn");
        this.reconnectTimer = window.setTimeout(() => {
          this.connectSocket();
        }, 500 * this.retryCount);
        return;
      }

      if (!this.sessionDone && !this.socketError) {
        this.setStatus("Disconnected", "warn");
      }
    };
  }

  private closeSocket(): void {
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      const sock = this.ws;
      this.ws = null;
      if (sock.readyState === WebSocket.OPEN) {
        try {
          sock.send("end");
        } catch {
          // Ignore send failure during close
        }
      }
      try {
        sock.close();
      } catch {
        // Ignore close failure
      }
    }
    this.awaitingStepResponse = false;
  }

  private sendStepCommand(cmd: "step" | "dispatch" | "pair"): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    if (this.awaitingStepResponse || this.sessionDone) return;
    this.awaitingStepResponse = true;
    this.ws.send(cmd);
  }

  private maybePrefetchStep(): void {
    if (
      !this.active ||
      !this.playing ||
      this.sessionDone ||
      this.awaitingStepResponse ||
      this.pendingReset ||
      !this.ws ||
      this.ws.readyState !== WebSocket.OPEN
    ) {
      return;
    }

    if (this.pendingDispatch) {
      const cmd = this.pendingDispatch;
      this.pendingDispatch = null;
      this.sendStepCommand(cmd);
      return;
    }

    if (this.subframeQueue.length <= 3) {
      this.sendStepCommand("step");
    }
  }

  private enqueueDispatch(cmd: "dispatch" | "pair"): void {
    if (!this.active) return;
    if (this.sessionDone) {
      this.onToast?.("Episode has ended — click Restart to dispatch ambulances.");
      return;
    }
    if (this.pendingReset !== null) {
      this.onToast?.("Wait for restart to complete before dispatching.");
      return;
    }
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      this.onToast?.("Duel connection is not ready yet.");
      return;
    }
    if (!this.awaitingStepResponse) {
      this.sendStepCommand(cmd);
      this.onToast?.(
        cmd === "dispatch"
          ? "Dispatched West → East ambulance in both cities."
          : "Dispatched 2 seeded ambulances in both cities."
      );
    } else {
      this.pendingDispatch = cmd;
      this.onToast?.(
        cmd === "dispatch"
          ? "Queued West → East ambulance dispatch for next step."
          : "Queued 2-ambulance dispatch for next step."
      );
    }
  }

  private applySubframePair(pair: QueuedSubframePair): void {
    if (!this.leftPane || !this.rightPane) return;
    this.hasAppliedFirstSubframe = true;
    this.latestLeftSub = pair.left;
    this.latestRightSub = pair.right;
    this.currentSimTime = Number(pair.left.t ?? pair.right.t ?? 0);
    this.clockEl.textContent = this.currentSimTime.toFixed(1);

    this.applySideSubframe(this.leftPane, this.leftRefs, pair.left);
    this.applySideSubframe(this.rightPane, this.rightRefs, pair.right);

    this.renderMetricsStrip(
      this.leftRefs.metricsEl,
      pair.left.kpis,
      pair.right.kpis
    );
    this.renderMetricsStrip(
      this.rightRefs.metricsEl,
      pair.right.kpis,
      pair.left.kpis
    );
    const directorBanner = pair.left.scenario_director ?? pair.leftMeta.scenario_director;
    this.updateDuelBannerUi(directorBanner);
    this.updateDuelStressUi(pair.left.junction_stress, pair.right.junction_stress);
    this.updateSummaryBar(pair.left, pair.right);
  }

  private applySideSubframe(
    pane: CityPaneInstance,
    refs: PaneUiRefs,
    sub: DuelSubframe
  ): void {
    pane.vehicles.pushTick(sub.t, sub.vehicles);
    pane.pedestrians.pushTick(sub.t, sub.pedestrians);
    pane.city.updateSignals(sub.signals);
    pane.city.updateSpillback(sub.outgoing_occ ?? {}, sub.spillback_edges ?? []);

    const corridor = sub.corridor ?? {};
    const clearances = sub.clearances ?? {};
    const preempted = sub.preempted_junctions ?? [];
    pane.city.updateCorridorVisuals(corridor, preempted);

    const showAmbRoutes =
      Boolean(sub.preemption_enabled) && preempted.length > 0;
    pane.city.updateAmbulanceRoutes(sub.ambulance_routes ?? {}, showAmbRoutes);

    this.updateAiDrawer(
      refs,
      corridor,
      clearances,
      preempted,
      sub.ambulances?.length ?? 0
    );
  }

  private renderMetricsStrip(
    container: HTMLDivElement,
    mine: KpiState | null,
    other: KpiState | null
  ): void {
    container.replaceChildren();
    if (!mine) {
      const placeholder = document.createElement("span");
      placeholder.className = "duel-metric-pill";
      placeholder.textContent = "Waiting for telemetry…";
      container.appendChild(placeholder);
      return;
    }

    const waitVal = Number(mine.avg_passenger_wait ?? 0);
    const ambVal = Number(mine.ambulance_delay ?? 0);
    const qVal = Number(mine.queue ?? 0);
    const thruVal = Number(mine.throughput ?? 0);

    const makePill = (label: string, value: string) => {
      const span = document.createElement("span");
      span.className = "duel-metric-pill";
      span.append(document.createTextNode(`${label}: `));
      const strong = document.createElement("strong");
      strong.textContent = value;
      span.appendChild(strong);
      return span;
    };

    container.append(
      makePill("Wait", `${waitVal.toFixed(1)}s`),
      makePill("Amb", `${ambVal.toFixed(1)}s`),
      makePill("Q", String(qVal)),
      makePill("Thru", String(thruVal))
    );

    if (other) {
      const otherWait = Number(other.avg_passenger_wait ?? 0);
      if (waitVal + 0.05 < otherWait) {
        const diff = otherWait - waitVal;
        const pct = otherWait > 0 ? (diff / otherWait) * 100 : 0;
        const delta = document.createElement("span");
        delta.className = "duel-delta-pill";
        delta.textContent = `-${diff.toFixed(1)}s Wait (-${pct.toFixed(0)}%)`;
        container.appendChild(delta);
      }

      const otherAmb = Number(other.ambulance_delay ?? 0);
      if (ambVal + 0.05 < otherAmb) {
        const diff = otherAmb - ambVal;
        const pct = otherAmb > 0 ? (diff / otherAmb) * 100 : 0;
        const delta = document.createElement("span");
        delta.className = "duel-delta-pill";
        delta.textContent = `-${diff.toFixed(1)}s Amb (-${pct.toFixed(0)}%)`;
        container.appendChild(delta);
      }
    }
  }

  private updateAiDrawer(
    refs: PaneUiRefs,
    corridor: Record<string, CorridorJunctionDetail>,
    clearances: Record<string, Record<string, ApproachClearanceForecast>>,
    preempted: Array<PreemptedJunctionInfo | string>,
    ambCount: number
  ): void {
    const preemptByJid = new Map<string, PreemptedJunctionInfo | null>();
    for (const item of preempted) {
      if (typeof item === "string") preemptByJid.set(item, null);
      else preemptByJid.set(item.junction_id, item);
    }

    const orderedJids = [
      ...new Set([
        ...this.network.junctions_order,
        ...Object.keys(corridor),
        ...Object.keys(clearances),
        ...preemptByJid.keys(),
      ]),
    ];

    const cards: HTMLDivElement[] = [];
    let alertCount = 0;

    for (const jid of orderedJids) {
      const detail = corridor[jid];
      const hasPreempt = preemptByJid.has(jid);
      const preemptInfo = preemptByJid.get(jid) ?? null;
      const isPriority = Boolean(detail?.direct) || hasPreempt;
      const forced = detail?.forced ?? null;
      const isPreClear = !isPriority && forced !== null;
      const isWatch =
        !isPriority && !isPreClear && (detail?.requests?.length ?? 0) > 0;
      const clearanceBars = buildClearanceBars(clearances[jid]);

      if (!isPriority && !isPreClear && !isWatch && !clearanceBars) {
        continue;
      }
      if (isPriority || isPreClear || isWatch) {
        alertCount += 1;
      }

      const card = document.createElement("div");
      card.className = "watch-card";
      card.title = `Click to focus ${jid} in both 3D viewports`;
      card.addEventListener("click", () => this.focusJunctionSynced(jid));

      const head = document.createElement("div");
      head.className = "watch-card-head";

      const titleWrap = document.createElement("div");
      const jidEl = document.createElement("span");
      jidEl.className = "watch-jid";
      jidEl.textContent = jid;
      titleWrap.appendChild(jidEl);

      const activeSig =
        detail?.action ??
        (isPreClear ? forced : null) ??
        preemptInfo?.phase_id ??
        null;
      if (activeSig !== null && SIGNAL_SHORT_NAMES[activeSig]) {
        const sigSpan = document.createElement("span");
        sigSpan.className = "watch-phase";
        sigSpan.textContent = SIGNAL_SHORT_NAMES[activeSig];
        titleWrap.appendChild(sigSpan);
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
        detail?.requests?.find((x) => x.phase === forced) ??
        detail?.requests?.[0];
      if (isPriority) {
        const targetMove =
          forced !== null && SIGNAL_SHORT_NAMES[forced]
            ? SIGNAL_SHORT_NAMES[forced]
            : preemptInfo && SIGNAL_SHORT_NAMES[preemptInfo.phase_id]
            ? SIGNAL_SHORT_NAMES[preemptInfo.phase_id]
            : "Priority";
        if (req) {
          msgEl.textContent = `Holding ${targetMove} green · ETA ${req.eta.toFixed(1)}s vs Clear ${req.clear.toFixed(1)}s${req.blocked ? " · Blocked" : ""}`;
        } else if (preemptInfo) {
          msgEl.textContent = `Holding ${targetMove} green · ${preemptInfo.target_amb_id || "ambulance"} (${preemptInfo.hold_elapsed_sec.toFixed(0)}s)`;
        } else {
          msgEl.textContent = `Direct emergency priority active on ${targetMove}.`;
        }
      } else if (isPreClear) {
        const drainMove =
          forced !== null && SIGNAL_SHORT_NAMES[forced]
            ? SIGNAL_SHORT_NAMES[forced]
            : "corridor";
        if (req) {
          msgEl.textContent = `Draining ${drainMove} · ETA ${req.eta.toFixed(1)}s vs Clear ${req.clear.toFixed(1)}s`;
        } else {
          msgEl.textContent = `Early green draining ${drainMove} queue ahead of ambulance.`;
        }
      } else if (isWatch && req) {
        const reqMove = SIGNAL_SHORT_NAMES[req.phase] ?? "approach";
        msgEl.textContent = `Tracking ${req.hop}-hop request (${reqMove}) · ETA ${req.eta.toFixed(1)}s vs Clear ${req.clear.toFixed(1)}s`;
      } else {
        msgEl.textContent = "Predicted stop-line clearance times:";
      }
      card.appendChild(msgEl);

      if (clearanceBars) {
        card.appendChild(clearanceBars);
      }
      cards.push(card);
    }

    refs.aiBtn.textContent = `AI Watch (${alertCount})`;
    refs.aiBtn.classList.toggle("has-alerts", alertCount > 0);

    refs.aiDrawer.replaceChildren();
    if (cards.length === 0) {
      const empty = document.createElement("div");
      empty.className = "watch-empty";
      empty.textContent =
        ambCount > 0
          ? `Tracking ${ambCount} ambulance${ambCount === 1 ? "" : "s"} — no priority reservations active on this side.`
          : "All junctions in normal policy mode — dispatch an ambulance or wait for corridor demand.";
      refs.aiDrawer.appendChild(empty);
      return;
    }

    const grid = document.createElement("div");
    grid.className = "duel-ai-grid";
    for (const c of cards) {
      grid.appendChild(c);
    }
    refs.aiDrawer.appendChild(grid);
  }

  private updateSummaryBar(
    leftSub: DuelSubframe | null,
    rightSub: DuelSubframe | null,
    statusNote?: string
  ): void {
    this.summaryBar.replaceChildren();
    const scLabel = SCENARIO_LABELS[this.scenarioId] ?? this.scenarioId;

    const addSeg = (parts: Array<string | [string, boolean]>) => {
      const span = document.createElement("span");
      for (const part of parts) {
        if (typeof part === "string") {
          span.append(document.createTextNode(part));
        } else {
          const strong = document.createElement("strong");
          strong.textContent = part[0];
          span.appendChild(strong);
        }
      }
      this.summaryBar.appendChild(span);
    };

    addSeg([
      [`${scLabel} · Seed ${this.seed}:`, true],
      ` ${this.getControllerLabel(this.leftId)} vs ${this.getControllerLabel(this.rightId)}`,
    ]);

    if (leftSub && rightSub) {
      const lw = Number(leftSub.kpis.avg_passenger_wait ?? 0);
      const rw = Number(rightSub.kpis.avg_passenger_wait ?? 0);
      const la = Number(leftSub.kpis.ambulance_delay ?? 0);
      const ra = Number(rightSub.kpis.ambulance_delay ?? 0);
      const waitLeader =
        Math.abs(lw - rw) < 0.05
          ? "Tied"
          : lw < rw
          ? `${this.getControllerLabel(this.leftId)} leads`
          : `${this.getControllerLabel(this.rightId)} leads`;
      const ambLeader =
        Math.abs(la - ra) < 0.05
          ? "Tied"
          : la < ra
          ? `${this.getControllerLabel(this.leftId)} leads`
          : `${this.getControllerLabel(this.rightId)} leads`;

      addSeg([
        "Pax Wait: ",
        [`${lw.toFixed(1)}s vs ${rw.toFixed(1)}s`, true],
        ` (${waitLeader})`,
      ]);
      addSeg([
        "Amb Delay: ",
        [`${la.toFixed(1)}s vs ${ra.toFixed(1)}s`, true],
        ` (${ambLeader})`,
      ]);
      addSeg([
        "Active Amb: ",
        [
          `${leftSub.ambulances?.length ?? 0} / ${rightSub.ambulances?.length ?? 0}`,
          true,
        ],
      ]);
    } else if (statusNote) {
      addSeg([statusNote]);
    }

    if (statusNote && leftSub && rightSub) {
      addSeg([[statusNote, true]]);
    }
  }

  private setFocusedJunction(jid: string | null): void {
    for (const btn of this.junctionBtns) {
      btn.classList.toggle("active", btn.dataset.jid === jid);
    }
  }

  private applyScenarioFocus(target: string | undefined): void {
    if (!target) return;
    if (target === "overview") {
      this.releaseAmbulanceTracking();
      this.setFocusedJunction(null);
      if (this.leftPane) focusOverview(this.leftPane, this.rightPane);
      return;
    }
    if (target === "amb") {
      const ids = this.getUnionAmbulanceIds();
      if (ids.length > 0) {
        this.trackedAmbId = ids[0];
        this.lastTrackedAmbPos = null;
        this.setFocusedJunction(null);
        this.updateFollowTracking();
        return;
      }
      this.focusJunctionSynced("J2");
      return;
    }
    this.focusJunctionSynced(target);
  }

  private updateDuelBannerUi(banner?: ScenarioDirectorInfo): void {
    if (!banner || !banner.title || (!banner.dynamic_mode && banner.transition_seq === 0)) {
      this.bannerEl.classList.add("hidden");
      this.bannerTitleEl.textContent = "";
      this.bannerSubEl.textContent = "";
      this.bannerMetaEl.textContent = "";
      return;
    }
    this.bannerEl.classList.remove("hidden");
    this.bannerTitleEl.textContent = banner.title;
    this.bannerSubEl.textContent = banner.subtitle;
    const meta = [`${banner.active_vehicles}/${banner.active_cap} veh`];
    if (banner.rain_mode) {
      meta.push(`${Math.round(banner.speed_factor * 100)}% speed`);
    }
    this.bannerMetaEl.textContent = meta.join(" · ");

    if (banner.transition_seq > this.lastAppliedTransitionSeq) {
      this.lastAppliedTransitionSeq = banner.transition_seq;
      this.applyScenarioFocus(banner.recommended_focus);
    }
  }

  private updateDuelStressUi(
    leftStress?: Record<string, JunctionStressInfo>,
    rightStress?: Record<string, JunctionStressInfo>
  ): void {
    const merged = new Map<string, JunctionStressInfo>();
    for (const sMap of [leftStress, rightStress]) {
      if (!sMap) continue;
      for (const [jid, item] of Object.entries(sMap)) {
        const cur = merged.get(jid);
        if (!cur || item.stress_pct > cur.stress_pct) {
          merged.set(jid, item);
        }
      }
    }
    const items = Array.from(merged.values()).sort((a, b) => b.stress_pct - a.stress_pct);
    const stressed = items.filter((s) => s.spillback || s.stress_pct >= 50);

    renderStressOverlay(
      this.stressOverlayEl,
      this.stressSummaryEl,
      this.stressListEl,
      stressed,
      (jid) => this.focusJunctionSynced(jid)
    );
  }

  private focusJunctionSynced(jid: string): void {
    if (!this.leftPane || !this.rightPane) return;
    this.releaseAmbulanceTracking();
    if (focusJunctionPane(this.leftPane, jid, this.rightPane)) {
      this.setFocusedJunction(jid);
    }
  }

  private getUnionAmbulanceIds(): string[] {
    const leftIds = this.leftPane?.vehicles.getAmbulanceIds() ?? [];
    const rightIds = this.rightPane?.vehicles.getAmbulanceIds() ?? [];
    return [...new Set([...leftIds, ...rightIds])].sort();
  }

  private cycleAmbulanceFollow(): void {
    const ids = this.getUnionAmbulanceIds();
    if (ids.length === 0) {
      this.releaseAmbulanceTracking();
      this.onToast?.(
        "No active ambulance yet — click 'Dispatch W→E' or 'Dispatch Two'."
      );
      return;
    }
    const curIdx = this.trackedAmbId ? ids.indexOf(this.trackedAmbId) : -1;
    const nextId = ids[(curIdx + 1) % ids.length];
    this.trackedAmbId = nextId;
    this.lastTrackedAmbPos = null;
    this.updateFollowTracking();
  }

  private updateFollowTracking(): void {
    if (!this.trackedAmbId || !this.leftPane || !this.rightPane) {
      this.updateFollowBtnUi(0);
      return;
    }
    const unionIds = this.getUnionAmbulanceIds();
    if (unionIds.length === 0) {
      this.releaseAmbulanceTracking();
      return;
    }

    let leftHas = this.leftPane.vehicles.getAmbulancePositionById(
      this.trackedAmbId
    );
    let rightHas = this.rightPane.vehicles.getAmbulancePositionById(
      this.trackedAmbId
    );

    if (!leftHas && !rightHas) {
      this.trackedAmbId = unionIds[0];
      this.lastTrackedAmbPos = null;
      leftHas = this.leftPane.vehicles.getAmbulancePositionById(
        this.trackedAmbId
      );
      rightHas = this.rightPane.vehicles.getAmbulancePositionById(
        this.trackedAmbId
      );
    }

    const nextSide: "left" | "right" = leftHas ? "left" : "right";
    if (this.lastTrackedSide !== nextSide) {
      this.lastTrackedAmbPos = null;
      this.lastTrackedSide = nextSide;
    }

    const primary = leftHas ? this.leftPane : this.rightPane;
    const mirror = leftHas ? this.rightPane : this.leftPane;
    const res = followAmbulance(
      primary,
      this.trackedAmbId,
      this.lastTrackedAmbPos,
      mirror
    );
    this.trackedAmbId = res.activeId;
    this.lastTrackedAmbPos = res.lastPos;
    this.updateFollowBtnUi(unionIds.length, unionIds);
  }

  private releaseAmbulanceTracking(): void {
    this.trackedAmbId = null;
    this.lastTrackedAmbPos = null;
    this.lastTrackedSide = null;
    this.updateFollowBtnUi(0);
  }

  private updateFollowBtnUi(total: number, ids: string[] = []): void {
    if (!this.trackedAmbId || total === 0) {
      this.followAmbBtn.textContent = "Follow Amb";
      this.followAmbBtn.classList.remove("active");
      return;
    }
    const idx = ids.indexOf(this.trackedAmbId);
    this.followAmbBtn.textContent =
      idx >= 0 ? `Amb #${idx + 1}/${total}` : this.trackedAmbId;
    this.followAmbBtn.classList.add("active");
  }

  private updatePlayBtnUi(): void {
    this.playBtn.textContent = this.playing ? "Pause" : "Play";
  }

  private setStatus(text: string, tone: "ok" | "warn"): void {
    this.statusBadgeEl.textContent = text;
    this.statusBadgeEl.className =
      tone === "ok" ? "badge badge-ok" : "badge badge-warn";
  }
}
