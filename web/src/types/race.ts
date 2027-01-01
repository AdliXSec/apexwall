export type TireCompound = 'SOFT' | 'MEDIUM' | 'HARD' | 'INTERMEDIATE' | 'WET';

export interface TrackPoint {
  x: number;
  y: number;
  s: number;
  t: number;
  v: number;
}

export interface PitLanePoint {
  x: number;
  y: number;
  p: number;
}

export interface DrsZone {
  start_s: number;
  end_s: number;
}

export interface TrackGeometry {
  points: TrackPoint[];
  pit_lane: PitLanePoint[];
  pit_entry_s: number;
  pit_exit_s: number;
  drs_zones: DrsZone[];
}

export interface EmpiricalDegPoint {
  age: number;
  delta_mean: number;
  delta_std: number;
  n: number;
}

export interface CompoundDegradationModel {
  compound: TireCompound;
  initial_offset: number;
  linear_slope: number;
  cliff_age: number;
  cliff_quad: number;
  sample_count: number;
  mae_sec: number | null;
  rmse_sec: number | null;
  r2: number | null;
  imputed: boolean;
  empirical_curve: EmpiricalDegPoint[];
}

export interface DriverLapRecord {
  lap: number;
  lap_time: number;
  cum_time: number;
  pos: number;
  compound: TireCompound;
  tyre_life: number;
  pit_in: boolean;
  pit_out: boolean;
  pit_duration?: number | null;
  rainfall?: boolean;
  track_status: string;
}

export interface DriverData {
  code: string;
  full_name: string;
  number: string;
  team: string;
  color: string;
  finish_pos: number;
  grid_pos: number;
  completed_laps: number;
  base_pace_delta: number;
  consistency_sigma: number;
  tire_wear_factor: number;
  pit_crew_avg: number;
  pit_laps: number[];
  laps: DriverLapRecord[];
}

export interface RaceMeta {
  id: string;
  name: string;
  circuit: string;
  country: string;
  year: number;
  total_laps: number;
  fuel_effect_per_lap: number;
  pit_loss_green: number;
  pit_loss_sc: number;
  pit_box_duration_avg: number;
  track_temp_avg: number;
  air_temp_avg: number;
  air_pressure_avg?: number;
  has_rain?: boolean;
  is_street_circuit?: boolean;
  is_night_race?: boolean;
  is_2026_era?: boolean;
  condition_tag?: string;
  overtaking_difficulty: number;
  dirty_air_penalty_per_lap: number;
  dirty_air_gap_threshold: number;
  highlight_tag: string;
}

export interface FeaturedPreset {
  label: string;
  description: string;
  driver: string;
  rival: string;
  actual_pit_lap: number;
  suggested_pit_lap: number;
  suggested_compound: TireCompound;
}

export interface RacePayload {
  meta: RaceMeta;
  track: TrackGeometry;
  degradation_models: Partial<Record<TireCompound, CompoundDegradationModel>> & {
    SOFT: CompoundDegradationModel;
    MEDIUM: CompoundDegradationModel;
    HARD: CompoundDegradationModel;
  };
  drivers: Record<string, DriverData>;
  featured_preset: FeaturedPreset;
}

export interface RaceIndexEntry {
  id: string;
  name: string;
  circuit: string;
  country: string;
  year: number;
  total_laps: number;
  pit_loss_green: number;
  pit_loss_sc: number;
  track_temp_avg: number;
  air_pressure_avg?: number;
  has_rain?: boolean;
  is_street_circuit?: boolean;
  is_2026_era?: boolean;
  condition_tag?: string;
  overtaking_difficulty: number;
  dirty_air_penalty_per_lap?: number;
  highlight_tag: string;
  file: string;
  preset: FeaturedPreset;
}

export interface RacesIndexPayload {
  generated_at: string;
  pipeline_version?: string;
  source: string;
  races: RaceIndexEntry[];
}

export interface LapTimeBenchmarkRow {
  model_id: string;
  description: string;
  mae_sec: number;
  rmse_sec: number;
  r2: number;
}

export interface StratifiedConditionRow {
  laps: number;
  xgb_mae_sec: number;
  xgb_r2: number;
  pytorch_onnx_mae_sec: number;
  pytorch_onnx_r2: number;
}

export interface FeatureImportanceRow {
  feature: string;
  importance_mae_sec: number;
  std: number;
  method?: string;
}

export interface LearnedPhysicsSummary {
  empirical_fuel_burn_sec_per_lap: number;
  empirical_dirty_air_penalty_sec_per_lap: number;
  empirical_rainfall_penalty_sec_per_lap?: number;
  empirical_wet_tyre_offset_sec_per_lap?: number;
  dirty_air_by_race?: Record<string, number>;
}

export interface PyTorchUncertaintyAudit {
  conformal_tau_cal?: number;
  raw_coverage_80pct?: number;
  mean_predicted_sigma_sec: number;
  coverage_80pct_actual: number;
  coverage_95pct_actual: number;
  sigma_clean_air_sec: number;
  sigma_dirty_air_sec: number;
  sigma_wet_rain_sec?: number;
  sigma_fresh_tyre_sec?: number;
  sigma_worn_tyre_18plus_sec?: number;
}

export interface CrossEraValidationLapTime {
  train_seasons: string;
  test_season: string;
  train_laps: number;
  test_laps: number;
  all_conditions_mae_sec: number;
  all_conditions_rmse_sec: number;
  all_conditions_r2: number;
  dry_only_2026_mae_sec: number | null;
}

export interface UndercutClassifierEval {
  accuracy: number;
  f1: number;
  roc_auc: number;
  brier_score: number;
  confusion_matrix: number[][];
}

export interface ExportedUndercutWeights {
  features: string[];
  mean: number[];
  scale: number[];
  coef: number[];
  intercept: number;
}

export interface TrackBUndercutML {
  total_cases: number;
  wet_crossover_cases?: number;
  street_circuit_cases?: number;
  era_2026_cases?: number;
  positive_cases?: number;
  positive_rate: number;
  physics_accuracy: number;
  physics_f1?: number;
  ml_logreg_cv: UndercutClassifierEval | null;
  ml_xgb_gpu_cv?: UndercutClassifierEval | null;
  ml_random_forest_cv: UndercutClassifierEval | null;
  ml_ensemble_cv?: UndercutClassifierEval | null;
  cross_era_to_2026?: {
    train_2023_2025_cases: number;
    test_2026_cases: number;
    logreg_2026: UndercutClassifierEval;
    xgb_2026: UndercutClassifierEval;
    ensemble_2026: UndercutClassifierEval;
  } | null;
  shap_importance?: Array<{ feature: string; mean_abs_shap: number }>;
  exported_weights: ExportedUndercutWeights | null;
}

export interface UndercutBacktestCase {
  race_id: string;
  race_name: string;
  year?: number;
  attacker: string;
  defender: string;
  attacker_pit_lap: number;
  defender_pit_lap: number;
  undercut_laps: number;
  gap_before_sec: number;
  defender_tyre_age: number;
  reentry_in_traffic: number;
  reentry_gap_sec: number;
  pace_diff_sec: number;
  pit_crew_delta_sec: number;
  is_wet_crossover?: number;
  is_street_circuit?: number;
  is_2026_era?: number;
  overtaking_difficulty: number;
  track_temp?: number;
  predicted_gain_sec: number;
  physics_margin_sec?: number;
  actual_gain_sec: number;
  physics_predicted_success: boolean;
  actual_success: boolean;
  ml_predicted_prob?: number;
  ml_predicted_success?: boolean;
  xgb_predicted_prob?: number;
  ensemble_predicted_prob?: number;
}

export interface ValidationRaceEntry {
  race_id: string;
  race_name: string;
  year: number;
  hero: boolean;
  has_rain?: boolean;
  air_pressure_hpa?: number;
  clean_laps: number;
  wet_laps?: number;
  mae_sec: number;
  rmse_sec: number;
  r2: number;
  pit_loss_green: number;
  track_temp_avg: number;
  undercut_duels: number;
  compounds: Partial<
    Record<
      TireCompound,
      {
        linear_slope: number;
        cliff_age: number;
        cliff_quad: number;
        sample_count: number;
        mae_sec: number | null;
        imputed: boolean;
      }
    >
  >;
}

export interface OnnxMetadataPayload {
  generated_at: string;
  pipeline_version: string;
  laptime_resnet: {
    file: string;
    size_kb: number;
    max_abs_diff_vs_pytorch: number;
    conformal_tau_cal: number;
    num_features: string[];
    circuit_vocab: Record<string, number>;
    team_vocab: Record<string, number>;
    compound_vocab: Record<string, number>;
  };
  undercut_clf: {
    file: string;
    size_kb: number;
    max_abs_diff_vs_sklearn: number;
    features: string[];
  } | null;
}

export interface ValidationMetricsPayload {
  generated_at: string;
  pipeline_version?: string;
  runtime_sec?: number;
  hardware?: {
    cuda_available: boolean;
    device: string;
    gpu_name: string;
    vram_gb: number;
  };
  onnx_models?: OnnxMetadataPayload;
  methodology: {
    corpus: string;
    cv_scheme: string;
    fuel_correction: string;
    degradation_model: string;
    undercut_model: string;
  };
  summary: {
    total_races_trained: number;
    hero_races_exported: number;
    total_clean_laps: number;
    wet_mixed_laps?: number;
    era_2026_laps?: number;
    champion_model: string;
    overall_mae_sec: number;
    overall_rmse_sec: number;
    overall_r2: number;
    undercut_backtest_cases: number;
    undercut_physics_accuracy: number;
    undercut_ml_accuracy: number;
    undercut_ml_roc_auc: number;
    undercut_ml_brier: number;
  };
  track_a_laptime_benchmarks: LapTimeBenchmarkRow[];
  stratified_by_condition?: Record<string, StratifiedConditionRow>;
  pytorch_uncertainty_audit?: PyTorchUncertaintyAudit;
  cross_era_validation_to_2026?: CrossEraValidationLapTime | null;
  feature_importance: FeatureImportanceRow[];
  learned_physics: LearnedPhysicsSummary;
  track_b_undercut_ml: TrackBUndercutML;
  by_race: ValidationRaceEntry[];
  undercut_backtest: UndercutBacktestCase[];
  failed_races?: Array<{ race_id: string; error: string }>;
}

/** Parameter interaktif dari UI (Utama + Advanced What-If Lab + Kondisi Cuaca!) */
export interface StrategySimParams {
  driverCode: string;
  rivalCode: string;
  targetPitLap: number;
  nextCompound: TireCompound;
  rivalCoversNextLap: boolean;
  safetyCarLap: number | null;
  // All-Conditions & Advanced What-If Lab overrides
  rainfallActive: boolean;
  carPaceOffsetSec: number;
  tireWearMultiplier: number;
  pitStopDurationSec: number;
}
