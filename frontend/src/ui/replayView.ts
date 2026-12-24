import type {
  CompactReplayFrame,
  NetworkPayload,
  ReplayPayload,
  SignalState,
  VehicleState,
} from "../types";
import {
  type CityPaneInstance,
  createSyncedCityPane,
  disposeSyncedCityPane,
  resizeCityPane,
  syncPaneCameras,
  updateCityPaneControls,
} from "./cityPane";

function decodeVehicles(
  frame: CompactReplayFrame,
  vtypes: string[]
): VehicleState[] {
  return frame.v.map(([id, typeIdx, x, y, angle, length]) => ({
    id,
    type: vtypes[typeIdx] ?? "car",
    x,
    y,
    angle,
    length,
  }));
}

function decodeSignals(frame: CompactReplayFrame): Record<string, SignalState> {
  const out: Record<string, SignalState> = {};
  for (const [jid, [phase, state]] of Object.entries(frame.s)) {
    out[jid] = { phase, state };
  }
  return out;
}

export class JudgeReplayController {
  private readonly network: NetworkPayload;
  private payload: ReplayPayload | null = null;
  private leftPane: CityPaneInstance | null = null;
  private rightPane: CityPaneInstance | null = null;
  private unsyncCameras: (() => void) | null = null;
  private active = false;
  private playing = true;
  private speed = 2.0;
  private clockSec = 0.0;
  private lastWallMs = 0;
  private lastFrameIdx = -1;

  private readonly overlayEl = document.getElementById("replay-overlay") as HTMLDivElement;
  private readonly labelEl = document.getElementById("replay-label") as HTMLElement;
  private readonly playBtn = document.getElementById("replay-play-btn") as HTMLButtonElement;
  private readonly speedInput = document.getElementById("replay-speed") as HTMLInputElement;
  private readonly speedVal = document.getElementById("replay-speed-val") as HTMLElement;
  private readonly scrubber = document.getElementById("replay-scrubber") as HTMLInputElement;
  private readonly clockEl = document.getElementById("replay-clock") as HTMLElement;
  private readonly fixedKpisEl = document.getElementById("replay-fixed-kpis") as HTMLElement;
  private readonly mappoKpisEl = document.getElementById("replay-mappo-kpis") as HTMLElement;
  private readonly summaryBar = document.getElementById("replay-summary-bar") as HTMLDivElement;

  constructor(network: NetworkPayload) {
    this.network = network;

    this.playBtn.addEventListener("click", () => {
      this.playing = !this.playing;
      this.playBtn.textContent = this.playing ? "Pause" : "Play";
      this.lastWallMs = performance.now();
    });

    this.speedInput.addEventListener("input", () => {
      this.speed = Number(this.speedInput.value);
      this.speedVal.textContent = `${this.speed.toFixed(1)}x`;
    });

    this.scrubber.addEventListener("input", () => {
      this.clockSec = Number(this.scrubber.value);
      this.lastFrameIdx = -1;
      this.applyFrameAtClock(true);
    });
  }

  async open(apiBase: string): Promise<void> {
    if (!this.payload) {
      const res = await fetch(`${apiBase}/replay`);
      if (!res.ok) {
        throw new Error("Replay file not available (run scripts/record_replay.py).");
      }
      this.payload = (await res.json()) as ReplayPayload;
    }

    this.overlayEl.classList.remove("hidden");
    this.active = true;

    if (!this.leftPane || !this.rightPane) {
      const leftCanvas = document.getElementById("replay-canvas-fixed") as HTMLCanvasElement;
      const rightCanvas = document.getElementById("replay-canvas-mappo") as HTMLCanvasElement;
      this.leftPane = createSyncedCityPane(leftCanvas, this.network);
      this.rightPane = createSyncedCityPane(rightCanvas, this.network);
      this.unsyncCameras?.();
      this.unsyncCameras = syncPaneCameras(this.leftPane, this.rightPane);
    }

    this.resize();
    this.populateHeaderAndSummary();
    this.clockSec = 0.0;
    this.lastFrameIdx = -1;
    this.playing = true;
    this.playBtn.textContent = "Pause";
    this.lastWallMs = performance.now();
    this.applyFrameAtClock(true);
  }

  close(): void {
    this.active = false;
    this.overlayEl.classList.add("hidden");
  }

  dispose(): void {
    this.close();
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

  isActive(): boolean {
    return this.active;
  }

  resize(): void {
    if (!this.active) return;
    for (const pane of [this.leftPane, this.rightPane]) {
      if (pane) resizeCityPane(pane);
    }
  }

  private populateHeaderAndSummary(): void {
    if (!this.payload) return;
    const p = this.payload;
    this.labelEl.textContent = `Scenario: ${p.scenario} · Seed: ${p.seed} (${p.split}) · Horizon: ${p.horizon}s`;
    this.scrubber.max = String(p.horizon);

    const fs = p.fixed.summary;
    const ms = p.mappo.summary;
    const paxDelta =
      fs.avg_passenger_wait > 0
        ? (((ms.avg_passenger_wait - fs.avg_passenger_wait) / fs.avg_passenger_wait) * 100).toFixed(1)
        : "0.0";
    const ambDelta =
      fs.ambulance_delay > 0
        ? (((ms.ambulance_delay - fs.ambulance_delay) / fs.ambulance_delay) * 100).toFixed(1)
        : "0.0";

    this.summaryBar.replaceChildren();
    const makeSegment = (parts: Array<string | [string, boolean]>) => {
      const span = document.createElement("span");
      for (const part of parts) {
        if (typeof part === "string") {
          span.append(document.createTextNode(part));
        } else {
          const strong = document.createElement("strong");
          strong.textContent = part[0];
          span.append(strong);
        }
      }
      return span;
    };

    this.summaryBar.append(
      makeSegment([[`Episode Totals (${p.scenario}, ${p.split} seed ${p.seed}):`, true]]),
      makeSegment([
        "Fixed Pax delay: ",
        [`${fs.avg_passenger_wait.toFixed(1)} s`, true],
        " vs MAPPO: ",
        [`${ms.avg_passenger_wait.toFixed(1)} s`, true],
        ` (${paxDelta}%)`,
      ]),
      makeSegment([
        "Fixed AmbDelay: ",
        [`${fs.ambulance_delay.toFixed(1)} s`, true],
        " vs MAPPO: ",
        [`${ms.ambulance_delay.toFixed(1)} s`, true],
        ` (${ambDelta}%)`,
      ]),
      makeSegment([
        "Fixed AvgQ: ",
        [Number(fs.avg_queue ?? 0).toFixed(1), true],
        " vs MAPPO: ",
        [Number(ms.avg_queue ?? 0).toFixed(1), true],
      ]),
      makeSegment([
        "Throughput: ",
        [String(fs.throughput), true],
        " vs ",
        [String(ms.throughput), true],
      ])
    );
  }

  private findFrameIndex(frames: CompactReplayFrame[], clockSec: number): number {
    let lo = 0;
    let hi = frames.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (frames[mid].t <= clockSec) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  private applyFrameAtClock(forceReset: boolean): void {
    if (!this.payload || !this.leftPane || !this.rightPane) return;
    if (this.payload.fixed.frames.length === 0 || this.payload.mappo.frames.length === 0) return;

    const fIdx = this.findFrameIndex(this.payload.fixed.frames, this.clockSec);
    const mIdx = this.findFrameIndex(this.payload.mappo.frames, this.clockSec);
    const idxKey = fIdx * 100000 + mIdx;
    if (idxKey !== this.lastFrameIdx || forceReset) {
      if (forceReset) {
        this.leftPane.vehicles.clear();
        this.rightPane.vehicles.clear();
      }
      const fFrame = this.payload.fixed.frames[fIdx];
      const mFrame = this.payload.mappo.frames[mIdx];

      this.leftPane.vehicles.pushTick(
        fFrame.t,
        decodeVehicles(fFrame, this.payload.vehicle_types)
      );
      this.leftPane.city.updateSignals(decodeSignals(fFrame));

      this.rightPane.vehicles.pushTick(
        mFrame.t,
        decodeVehicles(mFrame, this.payload.vehicle_types)
      );
      this.rightPane.city.updateSignals(decodeSignals(mFrame));

      this.fixedKpisEl.textContent = `Pax delay: ${fFrame.k.avg_passenger_wait.toFixed(1)} s | Amb: ${fFrame.k.ambulance_delay.toFixed(1)} s | Q: ${fFrame.k.queue} | Thru: ${fFrame.k.throughput}`;
      this.mappoKpisEl.textContent = `Pax delay: ${mFrame.k.avg_passenger_wait.toFixed(1)} s | Amb: ${mFrame.k.ambulance_delay.toFixed(1)} s | Q: ${mFrame.k.queue} | Thru: ${mFrame.k.throughput}`;

      this.lastFrameIdx = idxKey;
    }

    this.scrubber.value = String(Math.floor(this.clockSec));
    this.clockEl.textContent = `${this.clockSec.toFixed(1)} / ${this.payload.horizon.toFixed(1)} s`;
  }

  tickRender(): void {
    if (!this.active || !this.payload || !this.leftPane || !this.rightPane) return;

    const now = performance.now();
    if (this.playing) {
      const dt = Math.min(0.1, Math.max(0, (now - this.lastWallMs) / 1000.0));
      this.clockSec += dt * this.speed;
      if (this.clockSec >= this.payload.horizon) {
        this.clockSec = 0.0;
        this.lastFrameIdx = -1;
        this.leftPane.vehicles.clear();
        this.rightPane.vehicles.clear();
      }
      this.applyFrameAtClock(false);
    }
    this.lastWallMs = now;

    this.leftPane.vehicles.update(this.speed, !this.playing);
    this.rightPane.vehicles.update(this.speed, !this.playing);
    this.leftPane.city.pulseEffects(now);
    this.rightPane.city.pulseEffects(now);
    updateCityPaneControls(this.leftPane);
    updateCityPaneControls(this.rightPane);
    this.leftPane.renderer.render(this.leftPane.scene, this.leftPane.camera);
    this.rightPane.renderer.render(this.rightPane.scene, this.rightPane.camera);
  }
}
