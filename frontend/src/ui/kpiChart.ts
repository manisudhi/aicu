interface KpiPoint {
  t: number;
  paxWait: number;
  queue: number;
}

interface SwitchMarker {
  t: number;
  label: string;
}

const MAX_POINTS = 600;
const SHORT_CTRL_LABELS: Record<string, string> = {
  fixed: "fixed",
  actuated: "actuated",
  maxpressure: "max-p",
  mappo: "mappo",
  mappo_preempt: "preempt",
};

export class KpiHistoryChart {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private points: KpiPoint[] = [];
  private markers: SwitchMarker[] = [];
  private lastController: string | null = null;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const context = canvas.getContext("2d");
    if (!context) throw new Error("Failed to acquire 2D canvas context.");
    this.ctx = context;
  }

  clear(): void {
    this.points = [];
    this.markers = [];
    this.lastController = null;
    this.draw();
  }

  push(t: number, controller: string, paxWait: number, queue: number): void {
    const last = this.points[this.points.length - 1];
    if (last && t < last.t) {
      this.clear();
    }
    if (this.lastController !== null && controller !== this.lastController) {
      this.markers.push({ t, label: SHORT_CTRL_LABELS[controller] ?? controller });
    }
    this.lastController = controller;
    if (last && t === last.t) {
      last.paxWait = paxWait;
      last.queue = queue;
    } else {
      this.points.push({ t, paxWait, queue });
    }
    if (this.points.length > MAX_POINTS) {
      this.points.shift();
      const minT = this.points[0].t;
      this.markers = this.markers.filter((m) => m.t >= minT);
    }
    this.draw();
  }

  draw(): void {
    const w = this.canvas.width;
    const h = this.canvas.height;
    const ctx = this.ctx;
    ctx.clearRect(0, 0, w, h);

    const padL = 24;
    const padR = 8;
    const padT = 14;
    const padB = 16;
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);

    // Gridlines
    ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 2; i++) {
      const y = padT + (plotH * i) / 2;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
    }

    if (this.points.length < 2) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "10px system-ui, sans-serif";
      ctx.fillText("Waiting for stream...", padL + 8, padT + plotH * 0.5);
      return;
    }

    const minT = this.points[0].t;
    const maxT = Math.max(minT + 1, this.points[this.points.length - 1].t);
    const maxVal = Math.max(
      20,
      ...this.points.map((p) => Math.max(p.paxWait, p.queue))
    );

    const xOf = (t: number) => padL + ((t - minT) / (maxT - minT)) * plotW;
    const yOf = (v: number) => padT + plotH - (v / maxVal) * plotH;

    // Y-axis max label
    ctx.fillStyle = "#94a3b8";
    ctx.font = "9px system-ui, sans-serif";
    ctx.fillText(String(Math.round(maxVal)), 2, padT + 6);
    ctx.fillText("0", 10, padT + plotH);

    // Controller-switch vertical markers
    for (const m of this.markers) {
      const x = xOf(m.t);
      ctx.save();
      ctx.strokeStyle = "rgba(248, 250, 252, 0.55)";
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = "#e2e8f0";
      ctx.font = "9px system-ui, sans-serif";
      ctx.fillText(m.label, Math.min(w - 48, x + 2), padT + 9);
    }

    // Avg Pax Delay series (#38bdf8)
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    this.points.forEach((p, idx) => {
      const x = xOf(p.t);
      const y = yOf(p.paxWait);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Queue series (#f59e0b)
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    this.points.forEach((p, idx) => {
      const x = xOf(p.t);
      const y = yOf(p.queue);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Time range footer
    ctx.fillStyle = "#64748b";
    ctx.font = "9px system-ui, sans-serif";
    ctx.fillText(`${minT.toFixed(0)}s`, padL, h - 3);
    ctx.fillText(`${maxT.toFixed(0)}s`, w - padR - 26, h - 3);
  }
}
