from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any

from env.config import JUNCTIONS, PCU_PER_METER_PER_LANE

ALL_LIVE_SCENARIOS: tuple[str, ...] = (
    "amb_multi_junction",
    "amb_conflicting",
    "amb_compatible",
    "amb_three_plus",
    "amb_spillback",
    "amb_bus_blocked",
    "peak",
    "mixed",
    "cars_light",
    "rush_asymmetric",
    "spillback_stress",
    "ambulance_frequent",
    "bus_stop",
    "surge",
    "motorcycles",
    "rain",
    "ped_station",
    "ped_school",
    "ped_market",
    "ped_random",
)


@dataclass(frozen=True)
class ScenarioProfile:
    id: str
    title: str
    subtitle: str
    interval_sec: float
    burst_count: int
    active_cap: int
    speed_factor: float
    accel_factor: float
    default_focus: str
    weights: tuple[tuple[str, float], ...]
    corridor_bias: str | None = None
    amb_guarantee: int = 0
    bus_stop_prob: float = 0.0
    rain_mode: bool = False


SCENARIO_PROFILES: dict[str, ScenarioProfile] = {
    "spillback_stress": ScenarioProfile(
        id="spillback_stress",
        title="Spillback Stress",
        subtitle="5 vehicles / 20s across entry edges up to 500 active",
        interval_sec=20.0,
        burst_count=5,
        active_cap=500,
        speed_factor=1.0,
        accel_factor=1.0,
        default_focus="J5",
        weights=(
            ("two_wheeler", 0.35),
            ("auto_rickshaw", 0.25),
            ("car", 0.28),
            ("bus", 0.12),
        ),
    ),
    "peak": ScenarioProfile(
        id="peak",
        title="Peak Hour",
        subtitle="Sustained mixed arterial inflow (cap 300)",
        interval_sec=5.0,
        burst_count=8,
        active_cap=300,
        speed_factor=1.0,
        accel_factor=1.0,
        default_focus="J2",
        weights=(
            ("two_wheeler", 0.40),
            ("auto_rickshaw", 0.22),
            ("car", 0.28),
            ("bus", 0.08),
            ("ambulance", 0.02),
        ),
    ),
    "mixed": ScenarioProfile(
        id="mixed",
        title="Mixed Traffic",
        subtitle="Balanced multi-class Indian arterial flow (cap 200)",
        interval_sec=5.0,
        burst_count=5,
        active_cap=200,
        speed_factor=1.0,
        accel_factor=1.0,
        default_focus="J2",
        weights=(
            ("two_wheeler", 0.42),
            ("auto_rickshaw", 0.20),
            ("car", 0.28),
            ("bus", 0.08),
            ("ambulance", 0.02),
        ),
    ),
    "cars_light": ScenarioProfile(
        id="cars_light",
        title="Light Traffic",
        subtitle="Low inflow easing queues toward free-flow (cap 100)",
        interval_sec=10.0,
        burst_count=2,
        active_cap=100,
        speed_factor=1.0,
        accel_factor=1.0,
        default_focus="overview",
        weights=(
            ("car", 0.78),
            ("two_wheeler", 0.12),
            ("auto_rickshaw", 0.06),
            ("bus", 0.04),
        ),
    ),
    "rush_asymmetric": ScenarioProfile(
        id="rush_asymmetric",
        title="Asymmetric Rush",
        subtitle="Heavy East-West tidal arterial load (cap 650)",
        interval_sec=5.0,
        burst_count=8,
        active_cap=650,
        speed_factor=1.0,
        accel_factor=1.0,
        default_focus="J3",
        weights=(
            ("two_wheeler", 0.38),
            ("auto_rickshaw", 0.22),
            ("car", 0.30),
            ("bus", 0.08),
            ("ambulance", 0.02),
        ),
        corridor_bias="ew",
    ),
    "ambulance_frequent": ScenarioProfile(
        id="ambulance_frequent",
        title="Frequent Ambulances",
        subtitle="Repeated priority dispatches across corridors",
        interval_sec=10.0,
        burst_count=5,
        active_cap=500,
        speed_factor=1.0,
        accel_factor=1.0,
        default_focus="amb",
        weights=(
            ("ambulance", 0.28),
            ("two_wheeler", 0.30),
            ("auto_rickshaw", 0.18),
            ("car", 0.18),
            ("bus", 0.06),
        ),
        amb_guarantee=1,
    ),
    "bus_stop": ScenarioProfile(
        id="bus_stop",
        title="Bus Stop Obstruction",
        subtitle="Timed curb bus halts creating arterial bottlenecks",
        interval_sec=5.0,
        burst_count=6,
        active_cap=550,
        speed_factor=1.0,
        accel_factor=1.0,
        default_focus="J4",
        weights=(
            ("bus", 0.32),
            ("two_wheeler", 0.30),
            ("auto_rickshaw", 0.18),
            ("car", 0.20),
        ),
        bus_stop_prob=0.85,
    ),
    "surge": ScenarioProfile(
        id="surge",
        title="Demand Surge",
        subtitle="High-rate shockwave surge (12 vehicles / 5s, cap 950)",
        interval_sec=5.0,
        burst_count=12,
        active_cap=950,
        speed_factor=1.0,
        accel_factor=1.0,
        default_focus="J1",
        weights=(
            ("two_wheeler", 0.44),
            ("auto_rickshaw", 0.26),
            ("car", 0.22),
            ("bus", 0.08),
        ),
    ),
    "motorcycles": ScenarioProfile(
        id="motorcycles",
        title="Motorcycle Surge",
        subtitle="Dense two-wheeler sublane weaving stream (cap 850)",
        interval_sec=5.0,
        burst_count=12,
        active_cap=850,
        speed_factor=1.0,
        accel_factor=1.0,
        default_focus="J6",
        weights=(
            ("two_wheeler", 0.78),
            ("auto_rickshaw", 0.14),
            ("car", 0.06),
            ("bus", 0.02),
        ),
    ),
    "rain": ScenarioProfile(
        id="rain",
        title="Rain (Reduced Speed)",
        subtitle="Wet braking dynamics: 0.65x max speed, 0.70x accel",
        interval_sec=5.0,
        burst_count=6,
        active_cap=550,
        speed_factor=0.65,
        accel_factor=0.70,
        default_focus="overview",
        weights=(
            ("car", 0.42),
            ("auto_rickshaw", 0.24),
            ("two_wheeler", 0.24),
            ("bus", 0.08),
            ("ambulance", 0.02),
        ),
        rain_mode=True,
    ),
    "amb_multi_junction": ScenarioProfile(
        id="amb_multi_junction",
        title="Multiple Junctions",
        subtitle="Multi-intersection emergency ambulance routing",
        interval_sec=10.0,
        burst_count=4,
        active_cap=450,
        speed_factor=1.0,
        accel_factor=1.0,
        default_focus="amb",
        weights=(
            ("two_wheeler", 0.40),
            ("auto_rickshaw", 0.22),
            ("car", 0.28),
            ("bus", 0.10),
        ),
        amb_guarantee=1,
    ),
    "amb_conflicting": ScenarioProfile(
        id="amb_conflicting",
        title="Conflicting Ambulances",
        subtitle="Orthogonal NS vs EW ambulance arrivals at J2/J5",
        interval_sec=10.0,
        burst_count=4,
        active_cap=450,
        speed_factor=1.0,
        accel_factor=1.0,
        default_focus="J2",
        weights=(
            ("two_wheeler", 0.38),
            ("auto_rickshaw", 0.22),
            ("car", 0.30),
            ("bus", 0.10),
        ),
        corridor_bias="conflicting",
        amb_guarantee=2,
    ),
    "amb_compatible": ScenarioProfile(
        id="amb_compatible",
        title="Compatible EW Ambulances",
        subtitle="Simultaneous East-West corridor ambulances",
        interval_sec=10.0,
        burst_count=4,
        active_cap=450,
        speed_factor=1.0,
        accel_factor=1.0,
        default_focus="J3",
        weights=(
            ("two_wheeler", 0.38),
            ("auto_rickshaw", 0.22),
            ("car", 0.30),
            ("bus", 0.10),
        ),
        corridor_bias="ew",
        amb_guarantee=2,
    ),
    "amb_three_plus": ScenarioProfile(
        id="amb_three_plus",
        title="Three+ Converging Ambulances",
        subtitle="Three concurrent emergency waves converging across grid",
        interval_sec=15.0,
        burst_count=5,
        active_cap=550,
        speed_factor=1.0,
        accel_factor=1.0,
        default_focus="J5",
        weights=(
            ("two_wheeler", 0.40),
            ("auto_rickshaw", 0.22),
            ("car", 0.28),
            ("bus", 0.10),
        ),
        amb_guarantee=3,
    ),
    "amb_spillback": ScenarioProfile(
        id="amb_spillback",
        title="Spillback Recovery",
        subtitle="Heavy downstream queues with priority corridor recovery",
        interval_sec=5.0,
        burst_count=9,
        active_cap=850,
        speed_factor=1.0,
        accel_factor=1.0,
        default_focus="J5",
        weights=(
            ("two_wheeler", 0.36),
            ("auto_rickshaw", 0.24),
            ("car", 0.28),
            ("bus", 0.12),
        ),
        amb_guarantee=1,
    ),
    "amb_bus_blocked": ScenarioProfile(
        id="amb_bus_blocked",
        title="Bus Obstruction Priority",
        subtitle="Slow halted buses ahead of oncoming ambulances (cap 600)",
        interval_sec=5.0,
        burst_count=7,
        active_cap=600,
        speed_factor=1.0,
        accel_factor=1.0,
        default_focus="J4",
        weights=(
            ("bus", 0.30),
            ("two_wheeler", 0.32),
            ("auto_rickshaw", 0.18),
            ("car", 0.20),
        ),
        amb_guarantee=1,
        bus_stop_prob=0.75,
    ),
    "ped_station": ScenarioProfile(
        id="ped_station",
        title="Station Pedestrian Crowd",
        subtitle="Heavy station crosswalk surges + mixed vehicles (cap 350)",
        interval_sec=8.0,
        burst_count=5,
        active_cap=350,
        speed_factor=1.0,
        accel_factor=1.0,
        default_focus="J2",
        weights=(
            ("two_wheeler", 0.42),
            ("auto_rickshaw", 0.26),
            ("car", 0.22),
            ("bus", 0.08),
            ("ambulance", 0.02),
        ),
    ),
    "ped_school": ScenarioProfile(
        id="ped_school",
        title="School Zone Crossings",
        subtitle="Scheduled school pedestrian waves + mixed traffic (cap 250)",
        interval_sec=10.0,
        burst_count=4,
        active_cap=250,
        speed_factor=1.0,
        accel_factor=1.0,
        default_focus="J1",
        weights=(
            ("two_wheeler", 0.38),
            ("auto_rickshaw", 0.24),
            ("car", 0.28),
            ("bus", 0.08),
            ("ambulance", 0.02),
        ),
    ),
    "ped_market": ScenarioProfile(
        id="ped_market",
        title="Market Pedestrian Flow",
        subtitle="Dense market footpaths & turning traffic (cap 300)",
        interval_sec=8.0,
        burst_count=5,
        active_cap=300,
        speed_factor=1.0,
        accel_factor=1.0,
        default_focus="J5",
        weights=(
            ("two_wheeler", 0.44),
            ("auto_rickshaw", 0.26),
            ("car", 0.20),
            ("bus", 0.08),
            ("ambulance", 0.02),
        ),
    ),
    "ped_random": ScenarioProfile(
        id="ped_random",
        title="Random Pedestrian Arrivals",
        subtitle="Stochastic pedestrian crosswalk arrivals across grid (cap 250)",
        interval_sec=10.0,
        burst_count=4,
        active_cap=250,
        speed_factor=1.0,
        accel_factor=1.0,
        default_focus="overview",
        weights=(
            ("two_wheeler", 0.42),
            ("auto_rickshaw", 0.22),
            ("car", 0.26),
            ("bus", 0.08),
            ("ambulance", 0.02),
        ),
    ),
}


def compute_junction_stress(env: Any) -> dict[str, dict[str, Any]]:
    approaches = getattr(env, "_junction_approaches", {})
    out_edges = getattr(env, "_junction_out_edges", {})
    out_occ_map = getattr(env, "_last_outgoing_occ", {})
    vehicles = getattr(env, "_last_vehicles", [])

    edge_halted_count: dict[str, int] = {}
    edge_halted_pcu: dict[str, float] = {}
    edge_active_count: dict[str, int] = {}
    edge_total_pcu: dict[str, float] = {}

    for v in vehicles:
        eid = str(getattr(v, "edge_id", ""))
        if not eid:
            continue
        pcu = float(getattr(v, "pcu", 1.0))
        spd = float(getattr(v, "speed", 0.0))
        edge_active_count[eid] = edge_active_count.get(eid, 0) + 1
        edge_total_pcu[eid] = edge_total_pcu.get(eid, 0.0) + pcu
        if spd <= 0.5:
            edge_halted_count[eid] = edge_halted_count.get(eid, 0) + 1
            edge_halted_pcu[eid] = edge_halted_pcu.get(eid, 0.0) + pcu

    stress: dict[str, dict[str, Any]] = {}
    for jid in JUNCTIONS:
        seen_in: set[str] = set()
        total_cap = 0.0
        halted_count = 0
        halted_pcu = 0.0
        active_count = 0
        total_pcu = 0.0
        peak_app_score = 0.0

        for app in approaches.get(jid, {}).values():
            main_len = float(app.get("main_len", 200.0))
            main_lanes = int(app.get("main_lanes", 3))
            pocket_len = float(app.get("pocket_len", 0.0))
            pocket_lanes = int(app.get("pocket_lanes", 0))
            app_cap = max(
                1.0,
                (main_len * main_lanes + pocket_len * pocket_lanes)
                * PCU_PER_METER_PER_LANE,
            )
            total_cap += app_cap
            app_halted = 0.0
            app_pcu = 0.0
            for k in ("main_edge", "pocket_edge"):
                eid = str(app.get(k, ""))
                if not eid or eid in seen_in:
                    continue
                seen_in.add(eid)
                app_halted += edge_halted_pcu.get(eid, 0.0)
                app_pcu += edge_total_pcu.get(eid, 0.0)
                halted_count += edge_halted_count.get(eid, 0)
                halted_pcu += edge_halted_pcu.get(eid, 0.0)
                active_count += edge_active_count.get(eid, 0)
                total_pcu += edge_total_pcu.get(eid, 0.0)

            app_occ_s = min(1.0, app_pcu / max(12.0, app_cap * 0.28))
            app_halt_s = min(1.0, app_halted / max(8.0, app_cap * 0.20))
            peak_app_score = max(peak_app_score, 0.55 * app_occ_s + 0.45 * app_halt_s)

        max_out_occ = 0.0
        worst_edge = ""
        for oid in out_edges.get(jid, {}).values():
            occ = float(out_occ_map.get(oid, 0.0))
            if occ > max_out_occ:
                max_out_occ = occ
                worst_edge = oid

        cap = max(1.0, total_cap)
        occ_score = min(1.0, total_pcu / (cap * 0.35))
        halted_score = min(1.0, halted_pcu / (cap * 0.25))
        out_score = min(1.0, max_out_occ / 0.80)
        raw = max(
            0.70 * peak_app_score + 0.30 * (0.5 * occ_score + 0.5 * halted_score),
            0.62 * out_score + 0.38 * halted_score,
        )
        stress_pct = round(min(100.0, max(0.0, raw * 100.0)), 1)
        is_spillback = bool(max_out_occ >= 0.85 or stress_pct >= 62.0)

        stress[jid] = {
            "junction_id": jid,
            "stress_pct": stress_pct,
            "halted_count": halted_count,
            "active_count": active_count,
            "max_out_occ": round(max_out_occ, 3),
            "spillback": is_spillback,
            "worst_edge": worst_edge,
        }
    return stress


def _scenario_seed_hash(scenario: str, seed: int) -> int:
    digest = hashlib.sha256(f"director:{scenario}:{seed}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


class ScenarioDirector:
    def __init__(self, initial_scenario: str = "peak", seed: int = 0) -> None:
        self.scenario = (
            initial_scenario if initial_scenario in SCENARIO_PROFILES else "peak"
        )
        self.seed = int(seed)
        self._rng = random.Random(_scenario_seed_hash(self.scenario, self.seed))
        self.transition_seq = 0
        self.switched_at = 0.0
        self.last_burst_at = -999.0
        self.spawn_counter = 0
        self.dynamic_mode = self.scenario == "spillback_stress"
        self.spillback_stage = "accumulate" if self.dynamic_mode else "idle"
        self.spillback_peak = 0
        self.weather: tuple[float, float] = (
            SCENARIO_PROFILES[self.scenario].speed_factor,
            SCENARIO_PROFILES[self.scenario].accel_factor,
        )

    def reset(self, scenario: str, seed: int, dynamic_mode: bool | None = None) -> None:
        self.scenario = scenario if scenario in SCENARIO_PROFILES else "peak"
        self.seed = int(seed)
        self._rng = random.Random(_scenario_seed_hash(self.scenario, self.seed))
        self.transition_seq = 0
        self.switched_at = 0.0
        self.last_burst_at = -999.0
        self.spawn_counter = 0
        self.dynamic_mode = (self.scenario == "spillback_stress") if dynamic_mode is None else bool(dynamic_mode)
        self.spillback_stage = "accumulate" if self.dynamic_mode else "idle"
        self.spillback_peak = 0
        prof = SCENARIO_PROFILES[self.scenario]
        self.weather = (prof.speed_factor, prof.accel_factor)

    def switch(self, scenario: str, sim_time: float) -> dict[str, Any]:
        target = scenario if scenario in SCENARIO_PROFILES else "peak"
        self.scenario = target
        self.transition_seq += 1
        self.switched_at = float(sim_time)
        self.last_burst_at = -999.0
        # Only Spillback Stress uses the synthetic burst injector.  Switching
        # from it must not leave the injector enabled for Peak/Mixed/Light.
        self.dynamic_mode = target == "spillback_stress"
        self.spillback_stage = "accumulate" if self.dynamic_mode else "idle"
        self.spillback_peak = 0
        self._rng.seed(
            _scenario_seed_hash(target, self.seed + self.transition_seq * 131)
        )
        prof = SCENARIO_PROFILES[target]
        self.weather = (prof.speed_factor, prof.accel_factor)
        return self.banner_payload(0, prof.default_focus)

    def banner_payload(
        self,
        active_vehicles: int,
        recommended_focus: str | None = None,
    ) -> dict[str, Any]:
        prof = SCENARIO_PROFILES[self.scenario]
        return {
            "scenario": self.scenario,
            "title": prof.title,
            "subtitle": prof.subtitle,
            "transition_seq": self.transition_seq,
            "dynamic_mode": self.dynamic_mode,
            "spillback_stage": self.spillback_stage,
            "spillback_peak": int(self.spillback_peak),
            "active_cap": prof.active_cap,
            "active_vehicles": int(active_vehicles),
            "burst_count": prof.burst_count,
            "interval_sec": prof.interval_sec,
            "speed_factor": self.weather[0],
            "accel_factor": self.weather[1],
            "rain_mode": prof.rain_mode,
            "recommended_focus": recommended_focus or prof.default_focus,
        }

    def _pick_vtype(self, prof: ScenarioProfile) -> str:
        r = self._rng.random()
        acc = 0.0
        for vtype, weight in prof.weights:
            acc += weight
            if r <= acc:
                return vtype
        return prof.weights[-1][0]

    def _pick_route(
        self,
        prof: ScenarioProfile,
        route_table: dict[str, list[str]],
        route_keys: list[str],
        by_entry: dict[str, list[str]],
        entry_edges: list[str],
        slot_index: int,
    ) -> list[str]:
        if prof.corridor_bias == "ew" and self._rng.random() < 0.7:
            ew_keys = [
                k for k in route_keys
                if route_table[k]
                and (route_table[k][0].startswith("W") or route_table[k][0].startswith("E"))
            ]
            if ew_keys:
                return list(route_table[self._rng.choice(ew_keys)])

        if prof.corridor_bias == "conflicting" and slot_index < 2:
            prefix = "N" if slot_index % 2 == 0 else "W"
            dir_keys = [
                k for k in route_keys
                if route_table[k] and route_table[k][0].startswith(prefix)
            ]
            if dir_keys:
                return list(route_table[self._rng.choice(dir_keys)])

        if entry_edges:
            edge = entry_edges[(self.spawn_counter + slot_index) % len(entry_edges)]
            candidates = by_entry.get(edge, [])
            if candidates:
                return list(route_table[self._rng.choice(candidates)])

        return list(route_table[self._rng.choice(route_keys)])

    def plan_step(
        self,
        sim_time: float,
        active_vehicles: int,
        route_table: dict[str, list[str]],
        pending_insertions: int = 0,
    ) -> tuple[list[dict[str, Any]], tuple[float, float], dict[str, Any]]:
        prof = SCENARIO_PROFILES[self.scenario]
        spawns: list[dict[str, Any]] = []
        effective_active = int(active_vehicles) + max(0, int(pending_insertions))

        if self.dynamic_mode:
            if self.spillback_stage == "idle":
                self.spillback_stage = "accumulate"
            if int(active_vehicles) > self.spillback_peak:
                self.spillback_peak = int(active_vehicles)
            if self.spillback_stage == "accumulate" and effective_active >= prof.active_cap:
                self.spillback_stage = "clearing"
            elif self.spillback_stage == "clearing" and effective_active == 0:
                self.spillback_stage = "cleared"

        allow_spawn = (
            self.dynamic_mode
            and bool(route_table)
            and effective_active < prof.active_cap
            and self.spillback_stage not in ("clearing", "cleared")
        )
        if allow_spawn:
            if (float(sim_time) - self.last_burst_at) >= prof.interval_sec - 0.05:
                self.last_burst_at = float(sim_time)
                route_keys = sorted(route_table.keys())
                by_entry: dict[str, list[str]] = {}
                for k in route_keys:
                    edges = route_table[k]
                    if edges:
                        by_entry.setdefault(edges[0], []).append(k)
                entry_edges = sorted(by_entry.keys())
                if entry_edges:
                    shift = self._rng.randrange(len(entry_edges))
                    entry_edges = entry_edges[shift:] + entry_edges[:shift]

                remaining_headroom = max(0, prof.active_cap - effective_active)
                count = min(prof.burst_count, remaining_headroom)
                amb_needed = prof.amb_guarantee if self.scenario.startswith("amb") else 0

                for i in range(count):
                    route = self._pick_route(
                        prof, route_table, route_keys, by_entry, entry_edges, i
                    )
                    if not route:
                        continue
                    vtype = "ambulance" if i < amb_needed else self._pick_vtype(prof)
                    self.spawn_counter += 1
                    vid = f"dyn_{self.scenario}_{self.transition_seq}_{self.spawn_counter}"
                    spec: dict[str, Any] = {
                        "id": vid,
                        "type": vtype,
                        "route": route,
                        "depart_lane": "best",
                        "depart_speed": "desired",
                    }
                    if (
                        vtype == "bus"
                        and prof.bus_stop_prob > 0.0
                        and self._rng.random() < prof.bus_stop_prob
                    ):
                        spec["stop"] = {
                            "edge": route[0],
                            "end_pos": 140.0,
                            "duration": 35.0,
                        }
                    spawns.append(spec)

        return spawns, self.weather, self.banner_payload(active_vehicles, prof.default_focus)
