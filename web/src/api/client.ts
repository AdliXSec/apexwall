/**
 * Typed API Client for ApexWall FastAPI V4 PINN ONNX Backend.
 * Uses Vite dev proxy (/api -> http://127.0.0.1:8090) in dev and Nginx proxy (/api -> apexwall-backend:8090) in Docker/VPS.
 */

import type {
  RacePayload,
  RacesIndexPayload,
  TireCompound,
  ValidationMetricsPayload,
} from '../types/race';

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') ?? '';

export interface SimulationRequest {
  race_id: string;
  driver: string;
  rival: string;
  pit_lap: number;
  next_compound: TireCompound;
  rival_covers_next_lap?: boolean;
  safety_car_lap?: number | null;
  rain_override_lap?: number | null;
  car_pace_offset_sec?: number;
  tire_wear_multiplier?: number;
  pit_crew_time_sec?: number | null;
  track_temp_delta_c?: number;
  mc_iterations?: number;
}

export interface GhostLapPoint {
  lap: number;
  actual_lap_time: number;
  sim_lap_time: number;
  actual_cum_time: number;
  sim_cum_time: number;
  rival_cum_time: number;
  actual_pos: number;
  sim_pos: number;
  actual_compound: TireCompound;
  sim_compound: TireCompound;
  sim_tyre_life: number;
  gap_to_rival_actual: number;
  gap_to_rival_sim: number;
  delta_vs_actual: number;
  in_dirty_air: boolean;
  dirty_air_car: string | null;
  dirty_air_gap: number | null;
  is_pit_in: boolean;
  is_pit_out: boolean;
  is_rain: boolean;
  pinn_mu_delta: number;
  pinn_sigma: number;
}

export interface ReentrySnapshot {
  reentry_lap: number;
  reentry_pos: number;
  car_ahead: string | null;
  gap_ahead_sec: number;
  car_behind: string | null;
  gap_behind_sec: number;
  in_traffic: boolean;
  traffic_laps_total: number;
  traffic_risk_index: number;
}

export interface MonteCarloDistributionBin {
  pos: number;
  prob_pct: number;
}

export interface MonteCarloSummary {
  iterations: number;
  mc_undercut_prob_pct: number;
  onnx_undercut_prob_pct: number;
  blended_undercut_prob_pct: number;
  expected_finish_pos: number;
  actual_finish_pos: number;
  expected_pos_delta: number;
  p10_time_delta_sec: number;
  p50_time_delta_sec: number;
  p90_time_delta_sec: number;
  position_distribution: MonteCarloDistributionBin[];
}

export interface EngineerBrief {
  status: 'OPTIMAL' | 'WARNING' | 'DANGER';
  code: string;
  headline: string;
  verdict_action: string;
  reasons: string[];
  risk_note: string;
}

export interface SimulationResponse {
  race_id: string;
  driver: string;
  rival: string;
  model_version: string;
  engine_mode: string;
  inference_ms: number;
  actual_pit_lap: number;
  sim_pit_lap: number;
  rival_pit_lap: number;
  sim_compound: TireCompound;
  effective_pit_loss_sec: number;
  effective_pit_box_sec: number;
  actual_finish_pos: number;
  sim_finish_pos: number;
  pos_delta: number;
  total_time_delta_sec: number;
  check_lap: number;
  gap_before_pit_sec: number;
  gap_after_check_actual_sec: number;
  gap_after_check_sim_sec: number;
  undercut_net_gain_sec: number;
  undercut_success_deterministic: boolean;
  is_wet_crossover: boolean;
  reentry: ReentrySnapshot;
  monte_carlo: MonteCarloSummary;
  engineer_brief: EngineerBrief;
  rival_sim_cum_times: Record<string, number>;
  laps: GhostLapPoint[];
}

export interface OptimizeRequest {
  race_id: string;
  driver: string;
  rival: string;
  rival_covers_next_lap?: boolean;
  safety_car_lap?: number | null;
  rain_override_lap?: number | null;
  car_pace_offset_sec?: number;
  tire_wear_multiplier?: number;
  pit_crew_time_sec?: number | null;
  track_temp_delta_c?: number;
  min_lap?: number | null;
  max_lap?: number | null;
}

export interface HeatmapCell {
  pit_lap: number;
  compound: TireCompound;
  time_delta_sec: number;
  sim_finish_pos: number;
  pos_delta: number;
  blended_undercut_prob_pct: number;
  onnx_undercut_prob_pct: number;
  in_traffic: boolean;
  reentry_pos: number;
  composite_score: number;
}

export interface LapWindowBand {
  lap: number;
  best_compound: TireCompound;
  zone: 'optimal' | 'marginal' | 'traffic';
  best_time_delta_sec: number;
  best_undercut_prob_pct: number;
  in_traffic: boolean;
}

export interface OptimizeResponse {
  race_id: string;
  driver: string;
  rival: string;
  inference_ms: number;
  lap_range: number[];
  compounds: TireCompound[];
  best_pit_lap: number;
  best_compound: TireCompound;
  best_time_delta_sec: number;
  best_pos_delta: number;
  best_undercut_prob_pct: number;
  window_strip: LapWindowBand[];
  cells: HeatmapCell[];
}

export interface CustomZeroShotRequest {
  circuit_name: string;
  team_name: string;
  driver_pace_delta?: number;
  lap_number?: number;
  total_laps?: number;
  track_temp_c?: number;
  air_temp_c?: number;
  humidity_pct?: number;
  air_pressure_hpa?: number;
  wind_speed_ms?: number;
  rainfall?: boolean;
  gap_to_car_ahead_sec?: number;
  overtaking_difficulty?: number;
  is_street_circuit?: boolean;
  is_night_race?: boolean;
  is_2026_era?: boolean;
  duel_gap_before_sec?: number;
  duel_undercut_laps?: number;
  duel_defender_tyre_age?: number;
  duel_pit_crew_delta_sec?: number;
  duel_reentry_gap_sec?: number;
}

export interface CompoundSweepPoint {
  tyre_age: number;
  mu_delta_sec: number;
  sigma_sec: number;
}

export interface CustomZeroShotResponse {
  circuit_name: string;
  is_unseen_circuit_zero_shot: boolean;
  is_unseen_team_zero_shot: boolean;
  inference_ms: number;
  monotonic_verified: Record<string, boolean>;
  compound_sweeps: Record<string, CompoundSweepPoint[]>;
  dirty_air_penalty_est_sec: number;
  rain_mismatch_penalty_est_sec: number;
  undercut_prob_pct: number;
  summary_note: string;
}

export interface HealthResponse {
  status: string;
  pipeline_version: string;
  onnx_laptime_loaded: boolean;
  onnx_undercut_loaded: boolean;
  pinn_monotonic_verified: boolean;
  hero_races_loaded: number;
  available_race_ids: string[];
  data_dir: string;
  memory_rss_mb: number | null;
  extra: Record<string, unknown>;
}

export interface BlindAuditRaceRow {
  race: string;
  type: string;
  laps: number;
  v3_mae: number;
  v3_r2: number;
  v4_mae: number;
  v4_r2: number;
  v4_cov95: number;
  winner: string;
}

export interface BlindAuditV3VsV4 {
  description: string;
  total_unseen_laps: number;
  total_blind_undercut_duels: number;
  v3_overall: {
    mae_sec: number;
    rmse_sec: number;
    r2: number;
    cov_80pct: number;
    cov_95pct: number;
    monotonicity_pass: boolean;
  };
  v4_pinn_overall: {
    mae_sec: number;
    rmse_sec: number;
    r2: number;
    cov_80pct: number;
    cov_95pct: number;
    monotonicity_pass: boolean;
  };
  undercut_blind: {
    cases: number;
    accuracy: number;
    roc_auc: number;
  };
  by_blind_race: BlindAuditRaceRow[];
}

export interface ValidationApiResponse {
  validation: ValidationMetricsPayload & {
    blind_unseen_audit_v3_vs_v4?: BlindAuditV3VsV4;
  };
  audit_report: Record<string, unknown>;
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text().catch(() => '');
    throw new Error(`API ${res.status} (${url}): ${text || res.statusText}`);
  }
  return (await res.json()) as T;
}

export const apexApi = {
  health: () => requestJson<HealthResponse>('/api/health'),
  listRaces: () => requestJson<RacesIndexPayload>('/api/races'),
  getRace: (raceId: string) => requestJson<RacePayload>(`/api/races/${encodeURIComponent(raceId)}`),
  getValidation: () => requestJson<ValidationApiResponse>('/api/validation'),
  simulate: (payload: SimulationRequest, signal?: AbortSignal) =>
    requestJson<SimulationResponse>('/api/simulate', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),
  optimize: (payload: OptimizeRequest, signal?: AbortSignal) =>
    requestJson<OptimizeResponse>('/api/optimize', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),
  predictCustom: (payload: CustomZeroShotRequest, signal?: AbortSignal) =>
    requestJson<CustomZeroShotResponse>('/api/predict-custom', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),
};
