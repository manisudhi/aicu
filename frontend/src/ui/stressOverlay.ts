import type { JunctionStressInfo } from "../types";

export function renderStressOverlay(
  container: HTMLElement,
  summaryEl: HTMLElement,
  listEl: HTMLElement,
  stressed: JunctionStressInfo[],
  onFocusJunction: (jid: string) => void
): void {
  if (stressed.length === 0) {
    container.classList.add("hidden");
    return;
  }

  container.classList.remove("hidden");
  summaryEl.textContent =
    stressed.length === 1
      ? "1 junction congested"
      : `${stressed.length} junctions congested`;
  listEl.replaceChildren();

  for (const s of stressed) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "stress-row-btn";
    btn.title = `Click to focus ${s.junction_id}`;
    btn.addEventListener("click", () => onFocusJunction(s.junction_id));

    const topRow = document.createElement("div");
    topRow.className = "stress-row-top";
    const jEl = document.createElement("span");
    jEl.textContent = s.junction_id;
    const pEl = document.createElement("span");
    pEl.className = s.stress_pct >= 75 ? "stress-row-pct critical" : "stress-row-pct";
    pEl.textContent = `${Math.round(s.stress_pct)}%`;
    topRow.append(jEl, pEl);

    const track = document.createElement("div");
    track.className = "stress-bar-track";
    const fill = document.createElement("div");
    fill.className = "stress-bar-fill";
    fill.style.width = `${Math.min(100, Math.round(s.stress_pct))}%`;
    track.appendChild(fill);

    const sub = document.createElement("div");
    sub.className = "stress-row-sub";
    sub.textContent = `${s.halted_count} halted · ${Math.round(s.max_out_occ * 100)}% link`;

    btn.append(topRow, track, sub);
    listEl.appendChild(btn);
  }
}
