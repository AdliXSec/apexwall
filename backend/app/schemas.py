"""Pydantic v2 request and response schemas for ApexWall FastAPI ONNX Backend."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

TireCompound = Literal["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]


class SimulationRequest(BaseModel):
    race_id: str = Field(..., description="Hero GP ID, e.g. bahrain_2024, brazil_2026, madring_2026")
    driver: str = Field(..., description="Focus driver 3-letter code, e.g. PIA, HAM, NOR")
    rival: str = Field(..., description="Target rival 3-letter code, e.g. NOR, LEC, VER")
    pit_lap: int = Field(..., ge=2, le=80, description="Simulated pit stop lap")
    next_compound: TireCompound = Field("HARD", description="Tire compound fitted at simulated pit stop")
    rival_covers_next_lap: bool = Field(
        False, description="If true and attacker pits earlier than rival's actual stop, rival reacts 1 lap later"
    )
    safety_car_lap: Optional[int] = Field(
        None, ge=2, le=80, description="Optional Safety Car / VSC deployment lap reducing pit loss ~45%"
    )
    rain_override_lap: Optional[int] = Field(
        None, ge=2, le=80, description="Optional What-If rainstorm onset lap (overrides dry laps to wet)"
    )
    # Advanced What-If Lab overrides (defaults = empirical FIA baseline)
    car_pace_offset_sec: float = Field(0.0, ge=-1.5, le=1.5, description="Car pace upgrade/damage offset (s/lap)")
    tire_wear_multiplier: float = Field(1.0, ge=0.6, le=1.6, description="Tire degradation / asphalt wear multiplier")
    pit_crew_time_sec: Optional[float] = Field(
        None, ge=1.8, le=8.0, description="Override stationary pit box stop time (seconds)"
    )
    track_temp_delta_c: float = Field(0.0, ge=-20.0, le=20.0, description="What-If track temperature shift (°C)")
    mc_iterations: int = Field(500, ge=100, le=2000, description="Monte Carlo simulation trials")


class GhostLapPoint(BaseModel):
    lap: int
    actual_lap_time: float
    sim_lap_time: float
    actual_cum_time: float
    sim_cum_time: float
    rival_cum_time: float
    actual_pos: int
    sim_pos: int
    actual_compound: TireCompound
    sim_compound: TireCompound
    sim_tyre_life: int
    gap_to_rival_actual: float
    gap_to_rival_sim: float
    delta_vs_actual: float
    in_dirty_air: bool
    dirty_air_car: Optional[str] = None
    dirty_air_gap: Optional[float] = None
    is_pit_in: bool
    is_pit_out: bool
    is_rain: bool
    pinn_mu_delta: float
    pinn_sigma: float


class ReentrySnapshot(BaseModel):
    reentry_lap: int
    reentry_pos: int
    car_ahead: Optional[str] = None
    gap_ahead_sec: float
    car_behind: Optional[str] = None
    gap_behind_sec: float
    in_traffic: bool
    traffic_laps_total: int
    traffic_risk_index: int


class MonteCarloDistributionBin(BaseModel):
    pos: int
    prob_pct: float


class MonteCarloSummary(BaseModel):
    iterations: int
    mc_undercut_prob_pct: float
    onnx_undercut_prob_pct: float
    blended_undercut_prob_pct: float
    expected_finish_pos: float
    actual_finish_pos: int
    expected_pos_delta: float
    p10_time_delta_sec: float
    p50_time_delta_sec: float
    p90_time_delta_sec: float
    position_distribution: List[MonteCarloDistributionBin]


class EngineerBrief(BaseModel):
    status: Literal["OPTIMAL", "WARNING", "DANGER"]
    code: str
    headline: str
    verdict_action: str
    reasons: List[str]
    risk_note: str


class SimulationResponse(BaseModel):
    race_id: str
    driver: str
    rival: str
    model_version: str
    engine_mode: str
    inference_ms: float
    actual_pit_lap: int
    sim_pit_lap: int
    rival_pit_lap: int
    sim_compound: TireCompound
    effective_pit_loss_sec: float
    effective_pit_box_sec: float
    actual_finish_pos: int
    sim_finish_pos: int
    pos_delta: int
    total_time_delta_sec: float
    check_lap: int
    gap_before_pit_sec: float
    gap_after_check_actual_sec: float
    gap_after_check_sim_sec: float
    undercut_net_gain_sec: float
    undercut_success_deterministic: bool
    is_wet_crossover: bool
    reentry: ReentrySnapshot
    monte_carlo: MonteCarloSummary
    engineer_brief: EngineerBrief
    rival_sim_cum_times: Dict[int, float]
    laps: List[GhostLapPoint]


class OptimizeRequest(BaseModel):
    race_id: str
    driver: str
    rival: str
    rival_covers_next_lap: bool = False
    safety_car_lap: Optional[int] = Field(None, ge=2, le=80)
    rain_override_lap: Optional[int] = Field(None, ge=2, le=80)
    car_pace_offset_sec: float = Field(0.0, ge=-1.5, le=1.5)
    tire_wear_multiplier: float = Field(1.0, ge=0.6, le=1.6)
    pit_crew_time_sec: Optional[float] = Field(None, ge=1.8, le=8.0)
    track_temp_delta_c: float = Field(0.0, ge=-20.0, le=20.0)
    min_lap: Optional[int] = None
    max_lap: Optional[int] = None


class HeatmapCell(BaseModel):
    pit_lap: int
    compound: TireCompound
    time_delta_sec: float
    sim_finish_pos: int
    pos_delta: int
    blended_undercut_prob_pct: float
    onnx_undercut_prob_pct: float
    in_traffic: bool
    reentry_pos: int
    composite_score: float


class LapWindowBand(BaseModel):
    lap: int
    best_compound: TireCompound
    zone: Literal["optimal", "marginal", "traffic"]
    best_time_delta_sec: float
    best_undercut_prob_pct: float
    in_traffic: bool


class OptimizeResponse(BaseModel):
    race_id: str
    driver: str
    rival: str
    inference_ms: float
    lap_range: List[int]
    compounds: List[TireCompound]
    best_pit_lap: int
    best_compound: TireCompound
    best_time_delta_sec: float
    best_pos_delta: int
    best_undercut_prob_pct: float
    window_strip: List[LapWindowBand]
    cells: List[HeatmapCell]


class CustomZeroShotRequest(BaseModel):
    circuit_name: str = Field("Jakarta Street GP", description="Any known or brand-new circuit name (unknown -> <UNK>=0)")
    team_name: str = Field("McLaren", description="Known or fictional team name")
    driver_pace_delta: float = Field(-0.35, ge=-2.5, le=2.5)
    lap_number: int = Field(25, ge=2, le=78)
    total_laps: int = Field(57, ge=30, le=80)
    track_temp_c: float = Field(38.0, ge=8.0, le=65.0)
    air_temp_c: float = Field(28.0, ge=5.0, le=45.0)
    humidity_pct: float = Field(55.0, ge=10.0, le=100.0)
    air_pressure_hpa: float = Field(1010.0, ge=750.0, le=1040.0, description="e.g. 785 hPa for Mexico 2,200m altitude")
    wind_speed_ms: float = Field(2.5, ge=0.0, le=20.0)
    rainfall: bool = Field(False)
    gap_to_car_ahead_sec: float = Field(3.5, ge=0.1, le=10.0)
    overtaking_difficulty: float = Field(0.55, ge=0.2, le=1.0)
    is_street_circuit: bool = Field(True)
    is_night_race: bool = Field(False)
    is_2026_era: bool = Field(True)
    # Optional undercut duel check
    duel_gap_before_sec: float = Field(1.5, ge=0.1, le=6.0)
    duel_undercut_laps: int = Field(2, ge=1, le=5)
    duel_defender_tyre_age: int = Field(18, ge=1, le=45)
    duel_pit_crew_delta_sec: float = Field(0.2, ge=-4.0, le=4.0)
    duel_reentry_gap_sec: float = Field(4.0, ge=0.2, le=6.0)


class CompoundSweepPoint(BaseModel):
    tyre_age: int
    mu_delta_sec: float
    sigma_sec: float


class CustomZeroShotResponse(BaseModel):
    circuit_name: str
    is_unseen_circuit_zero_shot: bool
    is_unseen_team_zero_shot: bool
    inference_ms: float
    monotonic_verified: Dict[str, bool]
    compound_sweeps: Dict[str, List[CompoundSweepPoint]]
    dirty_air_penalty_est_sec: float
    rain_mismatch_penalty_est_sec: float
    undercut_prob_pct: float
    summary_note: str


class HealthResponse(BaseModel):
    status: str
    pipeline_version: str
    onnx_laptime_loaded: bool
    onnx_undercut_loaded: bool
    pinn_monotonic_verified: bool
    hero_races_loaded: int
    available_race_ids: List[str]
    data_dir: str
    memory_rss_mb: Optional[float] = None
    extra: Dict[str, Any] = Field(default_factory=dict)
