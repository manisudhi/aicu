"""Unified episode metrics tracker (used by live demo and offline evaluation)."""

from __future__ import annotations

from dataclasses import dataclass, field

from env.config import DEFAULT_PASSENGERS, FREE_SPEED_DEFAULT, HALT_SPEED_THRESHOLD


@dataclass
class MetricsTracker:
    """Tracks delay, queue, throughput, backlog, teleports, and ambulance metrics.

    All delay metrics include finished, active (unfinished), and pending (uninserted)
    vehicles so gridlock cannot artificially lower delay.
    """

    pax_by_vtype: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_PASSENGERS))
    veh_meta: dict[str, tuple[float, str, str]] = field(default_factory=dict)  # vid -> (depart_t, vtype, entry_edge)
    veh_stopped: dict[str, float] = field(default_factory=dict)
    veh_delay: dict[str, float] = field(default_factory=dict)
    veh_pax: dict[str, float] = field(default_factory=dict)
    veh_type: dict[str, str] = field(default_factory=dict)
    veh_depart: dict[str, float] = field(default_factory=dict)
    veh_arrived_t: dict[str, float] = field(default_factory=dict)

    steps: int = 0
    current_queue: int = 0
    queue_sum: int = 0
    max_queue: int = 0
    throughput: int = 0
    backlog: int = 0
    teleports: int = 0

    def reset(
        self,
        pax_by_vtype: dict[str, float] | None = None,
        veh_meta: dict[str, tuple[float, str, str]] | None = None,
    ) -> None:
        self.pax_by_vtype = dict(pax_by_vtype or DEFAULT_PASSENGERS)
        self.veh_meta = dict(veh_meta or {})
        self.veh_stopped.clear()
        self.veh_delay.clear()
        self.veh_pax.clear()
        self.veh_type.clear()
        self.veh_depart.clear()
        self.veh_arrived_t.clear()
        self.steps = 0
        self.current_queue = 0
        self.queue_sum = 0
        self.max_queue = 0
        self.throughput = 0
        self.backlog = 0
        self.teleports = 0

    def register_vehicle_meta(
        self, vid: str, depart_t: float, vtype: str, entry_edge: str
    ) -> None:
        self.veh_meta[vid] = (depart_t, vtype, entry_edge)

    def _ensure_vehicle(self, vid: str, vtype: str, sim_time: float) -> None:
        if vid not in self.veh_delay:
            self.veh_stopped[vid] = 0.0
            self.veh_delay[vid] = 0.0
            self.veh_type[vid] = vtype
            self.veh_pax[vid] = float(self.pax_by_vtype.get(vtype, 1.0))
            meta = self.veh_meta.get(vid)
            self.veh_depart[vid] = float(meta[0]) if meta is not None else sim_time

    def record_step(
        self,
        sim_time: float,
        dt: float,
        active_vehicles: dict[str, tuple[str, float, float]],
        pending_ids: tuple[str, ...] | list[str],
        arrived_ids: tuple[str, ...] | list[str],
        new_teleports: int,
    ) -> None:
        """Update metrics after one SUMO simulation step.

        Args:
            sim_time: Current SUMO simulation time (s).
            dt: Step length (s).
            active_vehicles: vid -> (vtype, speed, free_speed).
            pending_ids: Vehicle IDs waiting to be inserted.
            arrived_ids: Vehicle IDs that completed their route on this step.
            new_teleports: Number of teleports started on this step.
        """
        self.steps += 1
        self.throughput += len(arrived_ids)
        self.teleports += int(new_teleports)

        for vid in arrived_ids:
            if vid not in self.veh_arrived_t:
                self.veh_arrived_t[vid] = sim_time

        halted_count = 0
        for vid, (vtype, speed, free_speed) in active_vehicles.items():
            self._ensure_vehicle(vid, vtype, sim_time)
            fs = max(free_speed, FREE_SPEED_DEFAULT * 0.1)
            loss = 1.0 - (speed / fs)
            if loss < 0.0:
                loss = 0.0
            elif loss > 1.0:
                loss = 1.0
            self.veh_delay[vid] += loss * dt
            if speed < HALT_SPEED_THRESHOLD:
                halted_count += 1
                self.veh_stopped[vid] += dt

        # Count uninserted pending vehicles at full delay rate (speed = 0).
        self.backlog = len(pending_ids)
        for vid in pending_ids:
            meta = self.veh_meta.get(vid)
            vtype = meta[1] if meta is not None else "car"
            self._ensure_vehicle(vid, vtype, sim_time)
            self.veh_stopped[vid] += dt
            self.veh_delay[vid] += dt

        self.current_queue = halted_count
        self.queue_sum += halted_count
        if halted_count > self.max_queue:
            self.max_queue = halted_count

    def get_metrics(self, sim_time: float) -> dict[str, float | int]:
        """Return the canonical metrics dict for both live demo and evaluation CSV."""
        total_pax = 0.0
        total_pax_delay = 0.0
        amb_count = 0
        amb_delay_sum = 0.0
        amb_corridor_sum = 0.0

        for vid, delay in self.veh_delay.items():
            pax = self.veh_pax[vid]
            total_pax += pax
            total_pax_delay += pax * delay
            if self.veh_type[vid] == "ambulance":
                amb_count += 1
                amb_delay_sum += delay
                end_t = self.veh_arrived_t.get(vid, sim_time)
                amb_corridor_sum += max(0.0, end_t - self.veh_depart[vid])

        avg_pax_wait = (total_pax_delay / total_pax) if total_pax > 0.0 else 0.0
        amb_delay = (amb_delay_sum / amb_count) if amb_count > 0 else 0.0
        corridor_time = (amb_corridor_sum / amb_count) if amb_count > 0 else 0.0
        avg_queue = (self.queue_sum / self.steps) if self.steps > 0 else 0.0

        return {
            "avg_passenger_wait": round(avg_pax_wait, 4),
            "ambulance_delay": round(amb_delay, 4),
            "corridor_time": round(corridor_time, 4),
            "avg_queue": round(avg_queue, 4),
            "max_queue": int(self.max_queue),
            "queue": int(self.current_queue),
            "throughput": int(self.throughput),
            "backlog": int(self.backlog),
            "teleports": int(self.teleports),
        }
