export type QualityPreset = "low" | "medium" | "high";

export type ControllerName =
  | "fixed"
  | "actuated"
  | "maxpressure"
  | "ippo"
  | "ippo_coop"
  | "mappo"
  | "ippo_live"
  | "ippo_coop_live"
  | "mappo_preempt"
  | "p2_ippo_live"
  | "p2_ippo_coop_live"
  | "p2_mappo_live"
  | "corridor"
  | "p3_ippo_coop"
  | "p3_mappo"
  | "p4_mappo"
  | "p5_ippo"
  | "max_pressure_16p"
  | "blocker_aware_16p"
  | "cond_prot_24p"
  | "phase6_v2_preview";

export type ActiveControllerName =
  | ControllerName
  | "fixed_time"
  | "max_pressure";

export interface ControllerCatalogEntry {
  id: string;
  label: string;
  category: string;
  group?: string;
  available: boolean;
  preemption?: boolean;
  corridor?: boolean;
  clearance?: boolean;
  supports_preemption?: boolean;
  supports_corridor?: boolean;
  supports_clearance?: boolean;
  sublane_mode?: boolean | string;
}

export interface CorridorRequest {
  id: string;
  hop: number;
  phase: number;
  eta: number;
  clear: number;
  slack: number;
  blocked: boolean;
  rank: number;
}

export interface CorridorJunctionDetail {
  action: number;
  direct: boolean;
  forced: number | null;
  requests: CorridorRequest[];
}

export interface ApproachClearanceForecast {
  through_left_s: number;
  right_s: number;
}

export type VehicleType =
  | "two_wheeler"
  | "auto_rickshaw"
  | "car"
  | "bus"
  | "ambulance";

export interface PreemptedJunctionInfo {
  junction_id: string;
  phase_id: number;
  target_amb_id: string;
  compatible_amb_ids?: string[];
  waiting_amb_ids?: string[];
  fsm_state?: string;
  hold_elapsed_sec: number;
  reason: string;
}

export interface AmbulanceTelemetry {
  id: string;
  edge_id: string;
  lane_id: string;
  next_junction?: string;
  approach?: string;
  movement?: string;
  required_phase?: number | null;
  eta?: number;
  dist_to_stop?: number;
  speed: number;
  wait_sec: number;
  travel_sec: number;
  is_preempted: boolean;
  waiting_for_priority?: boolean;
  is_stalled: boolean;
  blocked?: boolean;
  blockage_reason?: string;
  blocking_vehicle_id?: string;
  blocking_vehicle_type?: string;
  crossed_junction?: boolean;
  emergency_status?: string;
  status: string;
}

export interface NetworkBounds {
  min_x: number;
  min_y: number;
  max_x: number;
  max_y: number;
  center: [number, number];
}

export interface NetworkLane {
  id: string;
  edge_id: string;
  index: number;
  width: number;
  length: number;
  shape: [number, number][];
  from_node: string;
  to_node: string;
  is_pocket: boolean;
  is_sidewalk?: boolean;
  is_incoming_to_tls: boolean;
  dirs: string[];
}

export interface NetworkJunction {
  id: string;
  type: string;
  is_tls: boolean;
  coord: [number, number];
  shape: [number, number][];
}

export interface TlsLinkInfo {
  index: number;
  from_lane: string;
  to_lane: string;
  direction: "l" | "s" | "r" | string;
  axis: "EW" | "NS" | string;
  stop_pos: [number, number];
  dir_vec: [number, number];
  lane_width: number;
}

export interface PedestrianCrossingNetworkItem {
  arm: string;
  index: number;
  crossing_edge: string;
  width_m: number;
  length_m: number;
  shape: [number, number][];
}

export interface PedestrianCrossingState {
  mode?: "WALK" | "CLEARANCE" | "DONT_WALK" | string;
  occupied?: boolean;
  waiting_count?: number;
}

export interface NetworkPayload {
  bounds: NetworkBounds;
  junctions_order: string[];
  lanes: NetworkLane[];
  junctions: NetworkJunction[];
  tls_links: Record<string, TlsLinkInfo[]>;
  pedestrian_crossings?: Record<string, PedestrianCrossingNetworkItem[]>;
  phase_names: Record<string, string>;
}

export interface StatusPayload {
  controllers: (ControllerName | string)[];
  available_controllers: (ControllerName | string)[];
  controller_catalog?: ControllerCatalogEntry[];
  scenarios: string[];
  checkpoint_exists: boolean;
  control_epoch?: number;
  controller: ControllerName | string;
  active_controller?: ActiveControllerName | string;
  preemption_enabled?: boolean;
  preempted_junctions?: PreemptedJunctionInfo[] | string[];
  ambulances?: AmbulanceTelemetry[];
  corridor?: Record<string, CorridorJunctionDetail>;
  clearances?: Record<string, Record<string, ApproachClearanceForecast>>;
  junction_stress?: Record<string, JunctionStressInfo>;
  scenario_director?: ScenarioDirectorInfo;
  scenario: string;
  seed: number;
  speed: number;
  paused: boolean;
  sim_time: number;
}

export interface PedestrianState {
  id: string;
  x: number;
  y: number;
  angle: number;
  speed: number;
  edge_id?: string;
  crossing?: string;
}

export interface VehicleState {
  id: string;
  type: VehicleType | string;
  x: number;
  y: number;
  angle: number;
  length: number;
  ind?: "l" | "r" | "" | string;
}

export interface SignalState {
  phase: number;
  state: string;
}

export interface JunctionStressInfo {
  junction_id: string;
  stress_pct: number;
  halted_count: number;
  active_count: number;
  max_out_occ: number;
  spillback: boolean;
  worst_edge: string;
}

export interface ScenarioDirectorInfo {
  scenario: string;
  title: string;
  subtitle: string;
  transition_seq: number;
  dynamic_mode: boolean;
  spillback_stage?: "idle" | "accumulate" | "clearing" | "cleared" | string;
  spillback_peak?: number;
  active_cap: number;
  active_vehicles: number;
  burst_count: number;
  interval_sec: number;
  speed_factor: number;
  accel_factor: number;
  rain_mode: boolean;
  recommended_focus: string;
}

export interface EvaluationRow {
  controller: string;
  pax_wait: number | null;
  pax_wait_std?: number | null;
  raw_wait?: number | null;
  amb_delay: number | null;
  amb_delay_std?: number | null;
  queue: number | null;
  queue_std?: number | null;
  corridor_time?: number | null;
  max_queue?: number | null;
  throughput?: number | null;
  arrived?: string;
}

export interface EvaluationSuite {
  id: string;
  label: string;
  title: string;
  meta: string;
  footnote: string;
  rows: EvaluationRow[];
}

export interface EvaluationPayload {
  default_suite_id: string;
  suites: EvaluationSuite[];
}

export interface KpiState {
  avg_passenger_wait: number;
  passenger_stopped_s?: number;
  ambulance_delay: number;
  corridor_time?: number;
  avg_queue?: number;
  max_queue?: number;
  queue: number;
  throughput: number;
  backlog: number;
  teleports: number;
}

export interface TickMessage {
  corridor?: Record<string, CorridorJunctionDetail>;
  clearances?: Record<string, Record<string, ApproachClearanceForecast>>;
  type: "tick";
  control_epoch?: number;
  t: number;
  controller: ControllerName | string;
  active_controller?: ActiveControllerName | string;
  preemption_enabled?: boolean;
  preempted_junctions?: PreemptedJunctionInfo[] | string[];
  ambulances?: AmbulanceTelemetry[];
  vehicles: VehicleState[];
  pedestrians?: PedestrianState[];
  pedestrian_crossings?: Record<string, Record<string, PedestrianCrossingState>>;
  signals: Record<string, SignalState>;
  kpis: KpiState;
  outgoing_occ?: Record<string, number>;
  spillback_edges?: string[];
  junction_stress?: Record<string, JunctionStressInfo>;
  active_vehicles?: number;
  scenario_director?: ScenarioDirectorInfo;
  scenario?: string;
  ambulance_routes?: Record<string, string[]>;
}

export interface StatusMessage {
  type: "status";
  control_epoch?: number;
  controller: ControllerName | string;
  active_controller?: ActiveControllerName | string;
  preemption_enabled?: boolean;
  preempted_junctions?: PreemptedJunctionInfo[] | string[];
  ambulances?: AmbulanceTelemetry[];
  junction_stress?: Record<string, JunctionStressInfo>;
  scenario_director?: ScenarioDirectorInfo;
  scenario: string;
  seed: number;
  speed: number;
  paused: boolean;
  sim_time: number;
}

export interface ScenarioSwitchedMessage {
  type: "scenario_switched";
  scenario: string;
  control_epoch?: number;
  scenario_director?: ScenarioDirectorInfo;
}

export interface ControllerAckMessage {
  type: "controller_ack";
  control_epoch: number;
  controller: ControllerName | string;
  active_controller: ActiveControllerName | string;
  preemption_enabled: boolean;
  preempted_junctions: PreemptedJunctionInfo[];
}

export interface ResetDoneMessage {
  type: "reset_done";
  control_epoch?: number;
  controller?: ControllerName | string;
  active_controller?: ActiveControllerName | string;
  preemption_enabled?: boolean;
  preempted_junctions?: PreemptedJunctionInfo[];
  scenario?: string;
  seed?: number;
}

export interface ErrorMessage {
  type: "error";
  message: string;
}

export type ServerMessage =
  | TickMessage
  | StatusMessage
  | ControllerAckMessage
  | ResetDoneMessage
  | ScenarioSwitchedMessage
  | ErrorMessage;

export interface CompactReplayFrame {
  t: number;
  v: [string, number, number, number, number, number][];
  s: Record<string, [number, string]>;
  k: KpiState;
}

export interface ReplaySideData {
  summary: KpiState;
  frames: CompactReplayFrame[];
}

export interface ReplayPayload {
  scenario: string;
  seed: number;
  split: string;
  horizon: number;
  vehicle_types: VehicleType[];
  junctions: string[];
  route_file: string;
  route_sha256: string;
  fixed: ReplaySideData;
  mappo: ReplaySideData;
}

export interface DuelSubframe {
  t: number;
  vehicles: VehicleState[];
  pedestrians?: PedestrianState[];
  pedestrian_crossings?: Record<string, Record<string, PedestrianCrossingState>>;
  signals: Record<string, SignalState>;
  kpis: KpiState;
  outgoing_occ?: Record<string, number>;
  spillback_edges?: string[];
  junction_stress?: Record<string, JunctionStressInfo>;
  active_vehicles?: number;
  scenario_director?: ScenarioDirectorInfo;
  ambulances: AmbulanceTelemetry[];
  ambulance_routes: Record<string, string[]>;
  preemption_enabled?: boolean;
  preempted_junctions: PreemptedJunctionInfo[];
  corridor: Record<string, CorridorJunctionDetail>;
  clearances: Record<string, Record<string, ApproachClearanceForecast>>;
}

export interface DuelFrame {
  t: number;
  controller: string;
  label: string;
  label_short: string;
  vehicles: VehicleState[];
  signals: Record<string, SignalState>;
  metrics: KpiState;
  wait: number;
  outgoing_occ?: Record<string, number>;
  spillback_edges?: string[];
  junction_stress?: Record<string, JunctionStressInfo>;
  active_vehicles?: number;
  scenario_director?: ScenarioDirectorInfo;
  preemption_enabled: boolean;
  preempted_junctions: PreemptedJunctionInfo[];
  ambulances: AmbulanceTelemetry[];
  ambulance_routes: Record<string, string[]>;
  corridor: Record<string, CorridorJunctionDetail>;
  clearances: Record<string, Record<string, ApproachClearanceForecast>>;
  subframes: DuelSubframe[];
  done: boolean;
}

export type DuelTickPair = [DuelFrame, DuelFrame];

export interface DuelScenarioSwitchedMessage {
  type: "scenario_switched";
  scenario: string;
  scenario_director: ScenarioDirectorInfo;
}

export interface DuelErrorMessage {
  type: "error";
  message: string;
}
