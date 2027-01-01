"""
ApexWall V4 Hybrid Physics + PINN ONNX Strategy Simulation Engine.

Combines:
  1. Circuit-Specific Piecewise Tire Degradation (captures sharp SOFT/MED/HARD cliffs per track)
  2. Global V4 PINN ONNX (`laptime_resnet.onnx`) for dynamic weather/rain/mismatch/temperature
     deltas, zero-shot new circuits (<UNK>=0), and calibrated conformal uncertainty sigma(l)
  3. Universal Undercut & Crossover ML (`undercut_clf.onnx`, blind ROC-AUC 0.815)
  4. Vectorized NumPy 500x Monte Carlo uncertainty engine + dynamic lap-by-lap Dirty Air radar
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .onnx_engine import ApexOnnxEngine, COMPOUND_RANK, WET_COMPOUNDS
from .schemas import (
    CompoundSweepPoint,
    CustomZeroShotRequest,
    CustomZeroShotResponse,
    EngineerBrief,
    GhostLapPoint,
    HeatmapCell,
    LapWindowBand,
    MonteCarloDistributionBin,
    MonteCarloSummary,
    OptimizeRequest,
    OptimizeResponse,
    ReentrySnapshot,
    SimulationRequest,
    SimulationResponse,
    TireCompound,
)

DRY_COMPOUNDS: List[TireCompound] = ["SOFT", "MEDIUM", "HARD"]


def eval_piecewise_deg(
    deg_models: Dict[str, Any],
    compound: str,
    tyre_age: float,
    wear_multiplier: float = 1.0,
) -> float:
    """Evaluate local circuit piecewise tire degradation curve (monotonically non-decreasing)."""
    m = deg_models.get(compound) or deg_models.get("MEDIUM") or deg_models.get("HARD") or deg_models.get("SOFT")
    if not m:
        return 0.06 * max(0.0, tyre_age - 1.0) * wear_multiplier

    eff_age = max(1.0, float(tyre_age)) * max(0.55, float(wear_multiplier))
    off = float(m.get("initial_offset", 0.0))
    slope = float(m.get("linear_slope", 0.065))
    cliff = float(m.get("cliff_age", 18.0))
    quad = float(m.get("cliff_quad", 0.004))

    excess = max(0.0, eff_age - cliff)
    # Cap extreme quadratic runaway on forced 40-lap soft stints to keep physical realism (< +12s/lap)
    deg = off + slope * eff_age + min(8.5, quad * (excess ** 2))
    return float(deg)


def _driver_clean_base_sec(drv: Dict[str, Any], fuel_eff: float) -> float:
    """Compute fuel-corrected clean baseline lap time at Lap 1 for a driver."""
    vals: List[float] = []
    for l in drv["laps"]:
        if (
            l["lap"] > 1
            and not l["pit_in"]
            and not l["pit_out"]
            and l["track_status"] == "1"
            and l["compound"] not in WET_COMPOUNDS
            and not l.get("rainfall", False)
        ):
            vals.append(float(l["lap_time"]) + fuel_eff * (l["lap"] - 1))
    if len(vals) < 4:
        vals = [
            float(l["lap_time"]) + fuel_eff * (l["lap"] - 1)
            for l in drv["laps"]
            if l["lap"] > 1 and not l["pit_in"] and not l["pit_out"]
        ]
    return float(np.percentile(vals, 30)) if vals else 95.0


def _pick_primary_pit_lap(
    race: Dict[str, Any],
    drv_code: str,
    drv: Dict[str, Any],
) -> int:
    preset = race.get("featured_preset") or {}
    normal_pits = [int(p) for p in drv.get("pit_laps", []) if int(p) >= 6]
    if preset.get("driver") == drv_code and int(preset.get("actual_pit_lap", 0)) in normal_pits:
        return int(preset["actual_pit_lap"])
    if normal_pits:
        return normal_pits[0]
    if drv.get("pit_laps"):
        return int(drv["pit_laps"][0])
    return max(8, int(race["meta"]["total_laps"] * 0.35))


def _pick_rival_pit_lap(
    rival: Dict[str, Any],
    ref_pit_lap: int,
    total_laps: int,
) -> int:
    pits = [int(p) for p in rival.get("pit_laps", []) if int(p) >= 6]
    if not pits:
        return min(total_laps - 3, ref_pit_lap + 2)
    return min(pits, key=lambda p: abs(p - ref_pit_lap))


def _build_pinn_row(
    meta: Dict[str, Any],
    circuit_key: str,
    drv: Dict[str, Any],
    lap: int,
    total_laps: int,
    compound: str,
    tyre_life: int,
    stint: int,
    stint_start_lap: int,
    is_rain: bool,
    rain_rolling: float,
    track_temp: float,
    gap_ahead: float,
    fresh: float = 1.0,
) -> Dict[str, Any]:
    is_wet = 1.0 if compound in WET_COMPOUNDS else 0.0
    rain_val = 1.0 if is_rain else 0.0
    wet_mismatch = 1.0 if ((is_wet == 0.0 and rain_val >= 0.5) or (is_wet == 1.0 and rain_val == 0.0 and rain_rolling < 0.15)) else 0.0
    air_pres = float(meta.get("air_pressure_avg") or 1012.0)
    air_temp = float(meta.get("air_temp_avg") or max(10.0, track_temp - 8.0))
    return {
        "CircuitKey": circuit_key,
        "Team": drv["team"],
        "Compound": compound,
        "DriverRacePace": float(drv.get("base_pace_delta", 0.0)),
        "FuelBurnedLaps": float(lap - 1),
        "TyreLife": float(tyre_life),
        "TyreLifeSq": float(tyre_life ** 2),
        "CompoundRank": COMPOUND_RANK.get(compound, 1.0),
        "IsWetCompound": is_wet,
        "Rainfall": rain_val,
        "RainRollingFrac": float(rain_rolling),
        "WetMismatch": wet_mismatch,
        "TyreLife_x_TrackTemp": float(tyre_life) * (track_temp / 35.0),
        "IsEarlyStint": 1.0 if tyre_life <= 2 else 0.0,
        "StintStartProgress": float(stint_start_lap) / float(max(total_laps, 1)),
        "InDirtyAir": 1.0 if gap_ahead < 1.2 else 0.0,
        "DirtyAirIntensity": max(0.0, 1.2 - gap_ahead),
        "TrackTemp": track_temp,
        "AirTemp": air_temp,
        "Humidity": 50.0,
        "AirPressure": air_pres,
        "WindSpeed": 2.2,
        "FreshTyreNum": fresh,
        "Stint": float(stint),
        "OvertakingDiff": float(meta.get("overtaking_difficulty", 0.5)),
        "IsStreetCircuit": 1.0 if meta.get("is_street_circuit") else 0.0,
        "IsNightRace": 1.0 if meta.get("is_night_race") else 0.0,
        "Is2026Era": 1.0 if meta.get("is_2026_era") or int(meta.get("year", 2024)) >= 2026 else 0.0,
        "HighAltitudeFlag": 1.0 if air_pres < 900.0 else 0.0,
    }


def _simulate_rival_cover(
    race: Dict[str, Any],
    rival: Dict[str, Any],
    rival_actual_pit: int,
    rival_new_pit: int,
    safety_car_lap: Optional[int],
) -> Dict[int, float]:
    """Shift rival's pit stop to rival_new_pit (e.g. covering attacker 1 lap later)."""
    meta = race["meta"]
    deg_models = race["degradation_models"]
    fuel_eff = float(meta["fuel_effect_per_lap"])
    riv_laps = {int(l["lap"]): l for l in rival["laps"]}
    max_lap = max(riv_laps.keys())
    clean_base = _driver_clean_base_sec(rival, fuel_eff)
    wear_f = float(rival.get("tire_wear_factor", 1.0))

    # Compound fitted at rival's actual stop
    after_rec = riv_laps.get(rival_actual_pit + 1) or riv_laps.get(rival_actual_pit)
    target_comp = after_rec["compound"] if after_rec else "HARD"

    out: Dict[int, float] = {}
    start_l = min(rival_actual_pit, rival_new_pit)
    other_pits = {int(p) for p in rival.get("pit_laps", []) if int(p) != rival_actual_pit and abs(int(p) - rival_new_pit) >= 7}

    prev_cum = 0.0
    cur_comp = "MEDIUM"
    cur_age = 1

    for l in range(1, max_lap + 1):
        rec = riv_laps.get(l)
        if not rec:
            continue
        if l < start_l:
            prev_cum = float(rec["cum_time"])
            cur_comp = rec["compound"]
            cur_age = int(rec["tyre_life"])
            out[l] = prev_cum
            continue

        is_sim_pit_in = (l == rival_new_pit) or (l in other_pits)
        is_sim_pit_out = (l == rival_new_pit + 1) or ((l - 1) in other_pits)

        if is_sim_pit_out:
            cur_comp = target_comp if l == rival_new_pit + 1 else rec["compound"]
            cur_age = 1
        else:
            cur_age += 1

        # Clean baseline anchor
        if not rec["pit_in"] and not rec["pit_out"] and rec["track_status"] == "1":
            deg_act = eval_piecewise_deg(deg_models, rec["compound"], rec["tyre_life"], wear_f)
            deg_sim = eval_piecewise_deg(deg_models, cur_comp, cur_age, wear_f)
            lt = float(rec["lap_time"]) + (deg_sim - deg_act)
        elif rec["track_status"] != "1" and not rec["pit_in"] and not rec["pit_out"]:
            lt = float(rec["lap_time"])
        else:
            deg_sim = eval_piecewise_deg(deg_models, cur_comp, cur_age, wear_f)
            lt = clean_base - fuel_eff * (l - 1) + deg_sim

        if is_sim_pit_in:
            is_sc = (safety_car_lap is not None and abs(l - safety_car_lap) <= 1) or (rec["track_status"] != "1")
            ploss = float(meta["pit_loss_sc"] if is_sc else meta["pit_loss_green"])
            lt += ploss * 0.65
        elif is_sim_pit_out:
            is_sc = (safety_car_lap is not None and abs((l - 1) - safety_car_lap) <= 1) or (rec["track_status"] != "1")
            ploss = float(meta["pit_loss_sc"] if is_sc else meta["pit_loss_green"])
            lt += ploss * 0.35

        prev_cum += lt
        out[l] = round(prev_cum, 3)

    return out


def _build_engineer_brief(
    req: SimulationRequest,
    driver_code: str,
    rival_code: str,
    actual_pit_lap: int,
    rival_pit_lap: int,
    reentry: ReentrySnapshot,
    mc: MonteCarloSummary,
    total_time_delta: float,
    pos_delta: int,
    is_wet_crossover: bool,
    cliff_exceeded_laps: int,
) -> EngineerBrief:
    prob = mc.blended_undercut_prob_pct
    gain_word = f"{abs(total_time_delta):.2f}s lebih cepat" if total_time_delta > 0 else f"{abs(total_time_delta):.2f}s lebih lambat"

    if reentry.in_traffic and prob < 52.0:
        status = "DANGER"
        code = "STAY_OUT_TRAFFIC"
        headline = f"TRAFFIC TRAP — KELUAR DI BELAKANG {reentry.car_ahead or 'MOBIL LAMBAT'}"
        verdict = f"HOLD / GESER LAP PIT (Hindari Lap {req.pit_lap})"
    elif cliff_exceeded_laps >= 5 and total_time_delta < -1.0:
        status = "DANGER"
        code = "OVERCOOKED_CLIFF"
        headline = f"TIRE CLIFF WARNING — BAN {req.next_compound} KEHABISAN GRIP"
        verdict = f"GANTI KOMPON LEBIH KERAS ATAU PIT LEBIH LAMBAT"
    elif is_wet_crossover and (prob >= 55.0 or total_time_delta > 1.5):
        status = "OPTIMAL"
        code = "BOX_CROSSOVER"
        headline = f"WET CROSSOVER OPTIMAL ({prob:.0f}% PELUANG)"
        verdict = f"BOX LAP {req.pit_lap} → PASANG {req.next_compound}"
    elif prob >= 60.0 or (total_time_delta >= 1.2 and not reentry.in_traffic):
        status = "OPTIMAL"
        code = "BOX_UNDERCUT"
        headline = f"UNDERCUT VIABLE ({prob:.0f}% PELUANG SUKSES)"
        verdict = f"BOX LAP {req.pit_lap} → GANTI KE {req.next_compound}"
    elif prob >= 42.0 or total_time_delta >= -0.6:
        status = "WARNING"
        code = "MARGINAL_HOLD"
        headline = f"MARGINAL STRATEGY ({prob:.0f}% PELUANG)"
        verdict = f"PERTIMBANGKAN BOX LAP {req.pit_lap} ({req.next_compound})"
    else:
        status = "DANGER"
        code = "STAY_OUT_LOSING"
        headline = f"STRATEGI RUGI ({prob:.0f}% PELUANG)"
        verdict = f"STAY OUT — JANGAN PIT DI LAP {req.pit_lap}"

    reasons: List[str] = []
    if reentry.in_traffic:
        reasons.append(
            f"Keluar pit di P{reentry.reentry_pos}, hanya +{reentry.gap_ahead_sec:.2f}s di belakang {reentry.car_ahead} — terjebak dirty air selama {reentry.traffic_laps_total} lap."
        )
    else:
        ahead_txt = f"+{reentry.gap_ahead_sec:.1f}s dari {reentry.car_ahead}" if reentry.car_ahead else "lintasan depan kosong"
        reasons.append(f"Keluar pit di P{reentry.reentry_pos} dengan CLEAN AIR ({ahead_txt}) sehingga ban baru {req.next_compound} langsung bekerja optimal.")

    if req.pit_lap < rival_pit_lap:
        reasons.append(
            f"Masuk {rival_pit_lap - req.pit_lap} lap lebih awal dari {rival_code} (Lap {rival_pit_lap}); proyeksi total waktu finis {gain_word} vs strategi aktual (Lap {actual_pit_lap})."
        )
    elif req.pit_lap > rival_pit_lap:
        reasons.append(
            f"Strategi Overcut (+{req.pit_lap - rival_pit_lap} lap lebih lama dari {rival_code}); proyeksi total waktu finis {gain_word} vs strategi aktual."
        )
    else:
        reasons.append(
            f"Masuk di lap yang sama dengan {rival_code} (Lap {req.pit_lap}); total waktu finis {gain_word} (Δ posisi {pos_delta:+d})."
        )

    if is_wet_crossover:
        reasons.append(
            f"V4 PINN mendeteksi transisi basah/kering — pindah ke {req.next_compound} di Lap {req.pit_lap} menghindari penalti salah ban (+3–5s/lap)."
        )
    elif cliff_exceeded_laps >= 4:
        reasons.append(
            f"Perhatian: stint akhir mendorong ban {req.next_compound} melewati zona Tire Cliff selama {cliff_exceeded_laps} lap."
        )
    else:
        reasons.append(
            f"Model ONNX Undercut memprediksi {mc.onnx_undercut_prob_pct:.0f}% & Monte Carlo {mc.iterations}x memberi {mc.mc_undercut_prob_pct:.0f}% peluang menyalip {rival_code}."
        )

    risk_note = (
        f"Monte Carlo ({mc.iterations}x dengan V4 PINN σ): ekspektasi finis P{mc.expected_finish_pos:.1f} "
        f"(rentang waktu P10–P90: {mc.p10_time_delta_sec:+.1f}s s/d {mc.p90_time_delta_sec:+.1f}s); "
        f"Traffic Risk Index {reentry.traffic_risk_index}%."
    )

    return EngineerBrief(
        status=status,
        code=code,
        headline=headline,
        verdict_action=verdict,
        reasons=reasons,
        risk_note=risk_note,
    )


class HybridStrategySimulator:
    """Executes Hybrid Local-Circuit Physics + Global V4 PINN ONNX simulations."""

    def __init__(self, onnx_engine: ApexOnnxEngine) -> None:
        self.onnx = onnx_engine

    def simulate(
        self,
        race: Dict[str, Any],
        req: SimulationRequest,
        run_monte_carlo: bool = True,
        fast_grid_mode: bool = False,
    ) -> SimulationResponse:
        t0 = time.perf_counter()
        meta = race["meta"]
        deg_models = race["degradation_models"]
        drivers = race["drivers"]

        if req.driver not in drivers:
            raise ValueError(f"Driver '{req.driver}' not found in {req.race_id}")
        if req.rival not in drivers:
            raise ValueError(f"Rival '{req.rival}' not found in {req.race_id}")

        drv = drivers[req.driver]
        rival = drivers[req.rival]
        total_laps = int(meta["total_laps"])
        drv_laps = {int(l["lap"]): l for l in drv["laps"]}
        riv_laps = {int(l["lap"]): l for l in rival["laps"]}
        max_lap = min(max(drv_laps.keys()), total_laps)

        sim_pit_lap = max(3, min(req.pit_lap, max_lap - 2))
        actual_pit_lap = _pick_primary_pit_lap(race, req.driver, drv)
        rival_actual_pit = _pick_rival_pit_lap(rival, actual_pit_lap, total_laps)
        rival_sim_pit = (
            min(max_lap - 2, sim_pit_lap + 1)
            if (req.rival_covers_next_lap and sim_pit_lap < rival_actual_pit)
            else rival_actual_pit
        )

        # Rival cumulative timeline (actual or shifted cover reaction)
        if rival_sim_pit != rival_actual_pit:
            rival_cum_map = _simulate_rival_cover(race, rival, rival_actual_pit, rival_sim_pit, req.safety_car_lap)
        else:
            rival_cum_map = {int(l["lap"]): float(l["cum_time"]) for l in rival["laps"]}

        # Pre-index other cars' (cum_time, lap_time) per lap for fast O(20) traffic radar
        other_cars_by_lap: Dict[int, List[Tuple[str, float, float]]] = {}
        for code, d_obj in drivers.items():
            if code == req.driver:
                continue
            for lrec in d_obj["laps"]:
                ln = int(lrec["lap"])
                ct = rival_cum_map.get(ln, float(lrec["cum_time"])) if code == req.rival else float(lrec["cum_time"])
                other_cars_by_lap.setdefault(ln, []).append((code, ct, float(lrec["lap_time"])))

        # Determine preserved subsequent pit stops (for multi-stop races)
        other_actual_pits = {
            int(p) for p in drv.get("pit_laps", [])
            if int(p) >= 6 and int(p) != actual_pit_lap and abs(int(p) - sim_pit_lap) >= 7
        }
        start_sim_lap = min(sim_pit_lap, actual_pit_lap)
        if req.rain_override_lap is not None:
            start_sim_lap = min(start_sim_lap, req.rain_override_lap)

        fuel_eff = float(meta["fuel_effect_per_lap"])
        dirty_air_thresh = float(meta.get("dirty_air_gap_threshold", 1.2))
        dirty_air_pen = float(meta.get("dirty_air_penalty_per_lap", 0.30))
        overtake_diff = float(meta.get("overtaking_difficulty", 0.50))
        overtake_margin = 0.22 + 1.15 * overtake_diff
        base_temp = float(meta.get("track_temp_avg", 32.0))
        sim_temp = max(8.0, min(65.0, base_temp + req.track_temp_delta_c))
        circuit_key = self.onnx.resolve_circuit_key(req.race_id, meta.get("circuit", ""))

        clean_base_sec = _driver_clean_base_sec(drv, fuel_eff)
        drv_wear = float(drv.get("tire_wear_factor", 1.0))
        eff_wear = drv_wear * float(req.tire_wear_multiplier)
        pit_box_baseline = float(drv.get("pit_crew_avg", meta.get("pit_box_duration_avg", 2.6)))
        eff_pit_box = float(req.pit_crew_time_sec) if req.pit_crew_time_sec is not None else pit_box_baseline
        crew_delta = eff_pit_box - pit_box_baseline

        is_sc_actual = drv_laps.get(actual_pit_lap, {}).get("track_status", "1") != "1"
        is_sc_primary = (
            (req.safety_car_lap is not None and abs(sim_pit_lap - req.safety_car_lap) <= 1)
            or (drv_laps.get(sim_pit_lap, {}).get("track_status", "1") != "1")
        )

        # Measure driver's exact empirical pit-in & pit-out extra time on actual_pit_lap
        # so baseline identity (sim_pit == actual_pit, same compound, zero overrides) -> 0.00s delta!
        def _ref_clean_lt(target_l: int, match_status: Optional[str] = None) -> float:
            cands = [
                float(drv_laps[k]["lap_time"])
                for k in range(max(2, target_l - 4), min(max_lap, target_l + 5) + 1)
                if k in drv_laps
                and not drv_laps[k]["pit_in"]
                and not drv_laps[k]["pit_out"]
                and (drv_laps[k]["track_status"] == match_status if match_status is not None else drv_laps[k]["track_status"] == "1")
            ]
            if not cands and match_status is not None:
                return _ref_clean_lt(target_l, match_status=None)
            return float(np.median(cands)) if cands else (clean_base_sec - fuel_eff * (target_l - 1))

        act_in_rec = drv_laps.get(actual_pit_lap)
        act_out_rec = drv_laps.get(actual_pit_lap + 1)
        ref_before_pit = _ref_clean_lt(actual_pit_lap - 1, match_status=act_in_rec.get("track_status") if act_in_rec else "1")
        ref_after_pit = _ref_clean_lt(actual_pit_lap + 2, match_status=act_out_rec.get("track_status") if act_out_rec else "1")
        act_pit_in_extra = (
            float(np.clip(float(act_in_rec["lap_time"]) - ref_before_pit, 0.0, 26.0))
            if act_in_rec and act_in_rec.get("pit_in")
            else 0.0
        )
        act_pit_out_extra = (
            float(np.clip(float(act_out_rec["lap_time"]) - ref_after_pit, 0.0, 28.0))
            if act_out_rec and act_out_rec.get("pit_out")
            else 0.0
        )
        emp_actual_pit_total = act_pit_in_extra + act_pit_out_extra
        if is_sc_actual or (act_out_rec and act_out_rec.get("track_status") != "1"):
            # Under SC/VSC, cap empirical pit extra cleanly to realistic SC pit loss
            is_sc_actual = True
            if emp_actual_pit_total > float(meta["pit_loss_sc"]) + 5.0 or emp_actual_pit_total < 6.0:
                emp_actual_pit_total = float(meta["pit_loss_sc"])
                act_pit_in_extra = emp_actual_pit_total * 0.45
                act_pit_out_extra = emp_actual_pit_total * 0.55
        elif emp_actual_pit_total < 10.0:
            emp_actual_pit_total = float(meta["pit_loss_green"])
            act_pit_in_extra = emp_actual_pit_total * 0.45
            act_pit_out_extra = emp_actual_pit_total * 0.55

        # Target pit loss for simulated primary stop (anchored to empirical stop; SC override cuts ~45%!)
        if is_sc_primary and not is_sc_actual:
            primary_pit_total = float(meta["pit_loss_sc"]) + crew_delta
        elif not is_sc_primary and is_sc_actual:
            primary_pit_total = float(meta["pit_loss_green"]) + crew_delta
        else:
            primary_pit_total = emp_actual_pit_total + crew_delta

        in_frac = act_pit_in_extra / max(emp_actual_pit_total, 1e-6)
        out_frac = 1.0 - in_frac
        eff_pit_loss = primary_pit_total

        # ------------------------------------------------------------------
        # Pass 1: Build simulated stint state & batched V4 PINN ONNX query!
        # ------------------------------------------------------------------
        sim_plan: List[Dict[str, Any]] = []
        pinn_sim_rows: List[Dict[str, Any]] = []
        pinn_ref_rows: List[Dict[str, Any]] = []

        cur_comp: str = drv_laps[1]["compound"] if 1 in drv_laps else "MEDIUM"
        cur_age = int(drv_laps[1]["tyre_life"]) if 1 in drv_laps else 1
        cur_stint = 1
        cur_stint_start = 1
        rain_history: List[float] = []
        sim_rain_history: List[float] = []

        for l in range(1, max_lap + 1):
            rec = drv_laps.get(l)
            if not rec:
                continue

            act_rain = bool(rec.get("rainfall", False)) or (rec["compound"] in WET_COMPOUNDS)
            sim_rain = act_rain or (req.rain_override_lap is not None and l >= req.rain_override_lap)
            rain_history.append(1.0 if act_rain else 0.0)
            sim_rain_history.append(1.0 if sim_rain else 0.0)
            act_rain_roll = float(np.mean(rain_history[-5:]))
            sim_rain_roll = float(np.mean(sim_rain_history[-5:]))

            if l < start_sim_lap:
                cur_comp = rec["compound"]
                cur_age = int(rec["tyre_life"])
                if rec["pit_out"]:
                    cur_stint += 1
                    cur_stint_start = l
                is_pit_in = bool(rec["pit_in"])
                is_pit_out = bool(rec["pit_out"])
            else:
                is_pit_in = (l == sim_pit_lap) or (l in other_actual_pits)
                is_pit_out = (l == sim_pit_lap + 1) or ((l - 1) in other_actual_pits)
                if is_pit_out:
                    cur_comp = req.next_compound if l == sim_pit_lap + 1 else rec["compound"]
                    cur_age = 1
                    cur_stint += 1
                    cur_stint_start = l
                else:
                    cur_age += 1

            sim_plan.append(
                {
                    "lap": l,
                    "rec": rec,
                    "sim_comp": cur_comp,
                    "sim_age": cur_age,
                    "is_pit_in": is_pit_in,
                    "is_pit_out": is_pit_out,
                    "act_rain": act_rain,
                    "sim_rain": sim_rain,
                }
            )
            if l >= start_sim_lap:
                pinn_sim_rows.append(
                    _build_pinn_row(
                        meta, circuit_key, drv, l, total_laps,
                        cur_comp, cur_age, cur_stint, cur_stint_start,
                        sim_rain, sim_rain_roll, sim_temp, gap_ahead=3.5,
                    )
                )
                pinn_ref_rows.append(
                    _build_pinn_row(
                        meta, circuit_key, drv, l, total_laps,
                        rec["compound"], int(rec["tyre_life"]), cur_stint, max(1, l - int(rec["tyre_life"]) + 1),
                        act_rain, act_rain_roll, base_temp, gap_ahead=3.5,
                    )
                )

        # Single batched V4 PINN ONNX inference for BOTH simulated + reference laps (~4-35 ms!)
        # In fast_grid_mode (used only by 80-cell /api/optimize heatmap), skip per-lap ONNX batch
        # when track_temp_delta_c == 0 & rain_override_lap is None so heatmap renders in <150ms!
        use_pinn_batch = (not fast_grid_mode) or (abs(req.track_temp_delta_c) > 0.5) or (req.rain_override_lap is not None)
        if pinn_sim_rows and use_pinn_batch:
            all_mu, all_sig = self.onnx.predict_laps_batch(pinn_sim_rows + pinn_ref_rows)
            n_s = len(pinn_sim_rows)
            pinn_mu_sim = all_mu[:n_s]
            pinn_sig_sim = all_sig[:n_s]
            pinn_mu_ref = all_mu[n_s:]
        else:
            n_s = len(pinn_sim_rows)
            fallback_sig = max(0.35, float(drv.get("consistency_sigma", 0.45)) * 1.4)
            pinn_mu_sim = np.zeros(n_s)
            pinn_sig_sim = np.full(n_s, fallback_sig)
            pinn_mu_ref = np.zeros(n_s)

        # ------------------------------------------------------------------
        # Pass 2: Lap-by-lap Counterfactual Race Integration + Traffic Radar
        # ------------------------------------------------------------------
        ghost_laps: List[GhostLapPoint] = []
        sim_cum = 0.0
        pinn_idx = 0
        traffic_laps_total = 0
        cliff_exceeded_laps = 0

        reentry_pos = int(drv["finish_pos"])
        reentry_car_ahead: Optional[str] = None
        reentry_gap_ahead = 6.0
        reentry_car_behind: Optional[str] = None
        reentry_gap_behind = 6.0
        reentry_in_traffic = False

        sigma_after_pit: List[float] = []

        for step in sim_plan:
            l = step["lap"]
            rec = step["rec"]
            act_cum = float(rec["cum_time"])
            act_lt = float(rec["lap_time"])
            riv_cum = rival_cum_map.get(l, act_cum)

            if l < start_sim_lap:
                sim_cum = act_cum
                sim_lt = act_lt
                sim_pos = int(rec["pos"])
                in_dirty = False
                da_car = None
                da_gap = None
                pmu = 0.0
                psig = float(drv.get("consistency_sigma", 0.35))
            else:
                sim_comp = step["sim_comp"]
                sim_age = int(step["sim_age"])
                act_comp = rec["compound"]
                act_age = int(rec["tyre_life"])

                pmu_s = float(pinn_mu_sim[pinn_idx])
                psig = float(pinn_sig_sim[pinn_idx])
                pmu_r = float(pinn_mu_ref[pinn_idx])
                pinn_idx += 1

                # Track REAL cliff warnings (only when quadratic cliff drop >= 0.25 s/lap!)
                cm = deg_models.get(sim_comp)
                if cm and l > sim_pit_lap:
                    c_age = float(cm.get("cliff_age", 24.0))
                    c_quad = float(cm.get("cliff_quad", 0.0))
                    eff_a = sim_age * eff_wear
                    if eff_a > c_age and c_quad * ((eff_a - c_age) ** 2) >= 0.25:
                        cliff_exceeded_laps += 1

                # Hybrid lap time: Local Circuit Piecewise Deg + V4 PINN Weather/Temp/Wet-Crossover Context
                deg_sim = eval_piecewise_deg(deg_models, sim_comp, sim_age, eff_wear)
                deg_act = eval_piecewise_deg(deg_models, act_comp, act_age, drv_wear)

                sim_is_wet_comp = sim_comp in WET_COMPOUNDS
                act_is_wet_comp = act_comp in WET_COMPOUNDS
                sim_rain_here = bool(step["sim_rain"])
                act_rain_here = bool(step["act_rain"])
                temp_shift_sec = (
                    float(np.clip(pmu_s - pmu_r, -1.8, 1.8))
                    if (abs(req.track_temp_delta_c) > 0.5 and sim_is_wet_comp == act_is_wet_comp and sim_rain_here == act_rain_here)
                    else 0.0
                )

                # Water-depth-safe 4-case weather & wet-crossover physics anchored by V4 PINN
                if not sim_rain_here and not sim_is_wet_comp:
                    # Case 1: Dry track + Dry slicks -> sharp circuit-specific piecewise cliff + PINN temp delta
                    weather_delta = temp_shift_sec
                    deg_delta = deg_sim - deg_act if not act_is_wet_comp else 0.0
                    if act_is_wet_comp:
                        # Actual lap was wet/inter, simulated dry lap recovers wet-tyre offset
                        weather_delta = -3.8
                elif not sim_rain_here and sim_is_wet_comp:
                    # Case 2: Dry track + Wet/Inter tires -> rapid thermal overheating penalty
                    weather_delta = (3.4 if sim_comp == "INTERMEDIATE" else 5.8) + 0.14 * sim_age
                    deg_delta = 0.0
                elif sim_rain_here and not sim_is_wet_comp:
                    # Case 3: Wet/Rain track + Dry slicks -> severe aquaplaning mismatch penalty!
                    pinn_mis = max(3.2, min(6.5, abs(pmu_s - pmu_r))) if (sim_rain_here != act_rain_here) else 3.8
                    weather_delta = pinn_mis + 0.12 * min(sim_age, 15) if act_is_wet_comp else pinn_mis
                    deg_delta = 0.0
                else:
                    # Case 4: Wet/Rain track + Wet/Inter tires (proper crossover!)
                    if act_is_wet_comp:
                        # Both wet: use local INTERMEDIATE/WET degradation curve + wet/inter offset
                        deg_delta = deg_sim - deg_act
                        weather_delta = (1.15 if (sim_comp == "WET" and act_comp == "INTERMEDIATE") else (-1.15 if (sim_comp == "INTERMEDIATE" and act_comp == "WET") else 0.0))
                    elif act_rain_here:
                        # Actual car stayed on slicks in rain, Ghost pitted for INTER/WET -> big crossover gain!
                        deg_delta = 0.0
                        weather_delta = -2.4 if sim_comp == "INTERMEDIATE" else -1.2
                    else:
                        # What-If rainstorm override on a historically dry race
                        deg_delta = 0.0
                        weather_delta = 7.2 if sim_comp == "INTERMEDIATE" else 8.6

                pmu = weather_delta

                # Reconstruct exact clean green-track pace for lap l (stripping ONLY primary actual pit-in/out if shifted!)
                is_other_unmodified_pit_in = l in other_actual_pits
                is_other_unmodified_pit_out = (l - 1) in other_actual_pits

                if is_other_unmodified_pit_in or is_other_unmodified_pit_out:
                    # Unmodified subsequent stop (e.g. Stop #2 / Stop #3): keep exact empirical pit execution!
                    sim_lt = act_lt + deg_delta + weather_delta + req.car_pace_offset_sec
                elif rec["track_status"] != "1" and not rec["pit_in"] and not rec["pit_out"] and not step["is_pit_in"] and not step["is_pit_out"]:
                    # Preserve empirical SC/VSC pace when neither pitting
                    sim_lt = act_lt
                else:
                    # Strip actual primary pit-in/out extra time so shifted pits never create phantom gains!
                    base_track_lt = act_lt
                    if l == actual_pit_lap and rec["pit_in"]:
                        base_track_lt = max(55.0, act_lt - act_pit_in_extra)
                    elif l == actual_pit_lap + 1 and rec["pit_out"]:
                        base_track_lt = max(55.0, act_lt - act_pit_out_extra)
                    elif rec["pit_in"] or rec["pit_out"]:
                        base_track_lt = _ref_clean_lt(l)

                    sim_lt = base_track_lt + deg_delta + weather_delta + req.car_pace_offset_sec

                    # Add simulated primary pit loss split identically to empirical pit in/out ratio
                    if l == sim_pit_lap:
                        sim_lt += primary_pit_total * in_frac
                    elif l == sim_pit_lap + 1:
                        sim_lt += primary_pit_total * out_frac

                sim_lt = max(55.0, sim_lt)
                trial_cum = sim_cum + sim_lt

                # Dynamic Traffic & Dirty Air Detection vs all other 19–21 cars!
                others = other_cars_by_lap.get(l, [])
                car_ahead_code: Optional[str] = None
                min_gap_ahead = 999.0
                car_ahead_lt = 999.0
                car_behind_code: Optional[str] = None
                min_gap_behind = 999.0

                for o_code, o_cum, o_lt in others:
                    diff = trial_cum - o_cum
                    if diff >= 0.0 and diff < min_gap_ahead:
                        min_gap_ahead = diff
                        car_ahead_code = o_code
                        car_ahead_lt = o_lt
                    elif diff < 0.0 and (-diff) < min_gap_behind:
                        min_gap_behind = -diff
                        car_behind_code = o_code

                in_dirty = False
                da_car = None
                da_gap = None
                if (
                    car_ahead_code is not None
                    and min_gap_ahead < dirty_air_thresh
                    and not step["is_pit_in"]
                    and rec["track_status"] == "1"
                ):
                    pace_adv = car_ahead_lt - sim_lt
                    if pace_adv < overtake_margin:
                        in_dirty = True
                        da_car = car_ahead_code
                        da_gap = round(min_gap_ahead, 2)
                        intensity = max(0.25, 1.0 - min_gap_ahead / dirty_air_thresh)
                        # Real dirty air drag penalty
                        pen = dirty_air_pen * intensity
                        sim_lt += pen
                        trial_cum = sim_cum + sim_lt
                        traffic_laps_total += 1

                sim_cum = trial_cum
                sim_pos = 1 + sum(1 for _, o_cum, _ in others if o_cum < sim_cum)

                if l == sim_pit_lap + 1:
                    reentry_pos = sim_pos
                    reentry_car_ahead = car_ahead_code
                    reentry_gap_ahead = round(min(min_gap_ahead, 15.0), 2) if car_ahead_code else 15.0
                    reentry_car_behind = car_behind_code
                    reentry_gap_behind = round(min(min_gap_behind, 15.0), 2) if car_behind_code else 15.0
                    reentry_in_traffic = bool(car_ahead_code is not None and min_gap_ahead < 1.5)

                if l > sim_pit_lap:
                    sigma_after_pit.append(psig)

            ghost_laps.append(
                GhostLapPoint(
                    lap=l,
                    actual_lap_time=round(act_lt, 3),
                    sim_lap_time=round(sim_lt, 3),
                    actual_cum_time=round(act_cum, 3),
                    sim_cum_time=round(sim_cum, 3),
                    rival_cum_time=round(riv_cum, 3),
                    actual_pos=int(rec["pos"]),
                    sim_pos=int(sim_pos),
                    actual_compound=rec["compound"],
                    sim_compound=step["sim_comp"],
                    sim_tyre_life=int(step["sim_age"]),
                    gap_to_rival_actual=round(act_cum - riv_cum, 3),
                    gap_to_rival_sim=round(sim_cum - riv_cum, 3),
                    delta_vs_actual=round(act_cum - sim_cum, 3),
                    in_dirty_air=in_dirty,
                    dirty_air_car=da_car,
                    dirty_air_gap=da_gap,
                    is_pit_in=step["is_pit_in"],
                    is_pit_out=step["is_pit_out"],
                    is_rain=step["sim_rain"],
                    pinn_mu_delta=round(pmu, 3),
                    pinn_sigma=round(psig, 3),
                )
            )

        # ------------------------------------------------------------------
        # Pass 3: Undercut Duel Evaluation + ONNX undercut_clf.onnx + Monte Carlo
        # ------------------------------------------------------------------
        lap_map = {g.lap: g for g in ghost_laps}
        pre_lap = max(1, sim_pit_lap - 1)
        check_lap = min(max_lap, max(sim_pit_lap, rival_sim_pit) + 2)

        gap_before = lap_map[pre_lap].gap_to_rival_sim if pre_lap in lap_map else 1.5
        gap_after_act = lap_map[check_lap].gap_to_rival_actual if check_lap in lap_map else 0.0
        gap_after_sim = lap_map[check_lap].gap_to_rival_sim if check_lap in lap_map else 0.0
        undercut_net_gain = gap_before - gap_after_sim
        undercut_success_det = bool(gap_after_sim < 0.0)

        riv_pre_rec = riv_laps.get(pre_lap) or rival["laps"][0]
        defender_age = int(riv_pre_rec.get("tyre_life", 15))
        defender_comp = riv_pre_rec.get("compound", "MEDIUM")
        is_wet_crossover = (req.next_compound in WET_COMPOUNDS) != (defender_comp in WET_COMPOUNDS)

        uc_feature_row = {
            "gap_before_sec": float(max(0.0, gap_before)),
            "undercut_laps": float(max(1, abs(rival_sim_pit - sim_pit_lap))),
            "defender_tyre_age": float(defender_age),
            "predicted_gain_sec": float(undercut_net_gain),
            "physics_margin_sec": float(-gap_after_sim),
            "reentry_in_traffic": 1.0 if reentry_in_traffic else 0.0,
            "reentry_gap_sec": float(min(6.0, reentry_gap_ahead)),
            "pace_diff_sec": float(rival.get("base_pace_delta", 0.0) - drv.get("base_pace_delta", 0.0) - req.car_pace_offset_sec),
            "pit_crew_delta_sec": float(rival.get("pit_crew_avg", 2.6) - eff_pit_box),
            "compound_step_delta": float(COMPOUND_RANK.get(defender_comp, 1.0) - COMPOUND_RANK.get(req.next_compound, 1.0)),
            "is_wet_crossover": 1.0 if is_wet_crossover else 0.0,
            "is_street_circuit": 1.0 if meta.get("is_street_circuit") else 0.0,
            "is_2026_era": 1.0 if meta.get("is_2026_era") or int(meta.get("year", 2024)) >= 2026 else 0.0,
            "overtaking_difficulty": overtake_diff,
            "track_temp": sim_temp,
        }
        onnx_uc_prob = float(self.onnx.predict_undercut_batch([uc_feature_row])[0])
        # If attacker was already ahead before pit and stays ahead, reflect retaining lead cleanly
        if gap_before < 0.0 and gap_after_sim < 0.0:
            onnx_uc_prob = max(onnx_uc_prob, float(1.0 / (1.0 + math.exp(gap_after_sim * 0.9))))

        last_g = ghost_laps[-1]
        actual_finish_pos = int(drv["finish_pos"])
        sim_finish_pos = int(last_g.sim_pos)
        pos_delta = actual_finish_pos - sim_finish_pos  # positive = gained positions!
        total_time_delta = last_g.delta_vs_actual        # positive = faster than actual!

        # Traffic Risk Index (0–100%)
        traffic_risk = int(
            np.clip(
                (55 if reentry_in_traffic else max(0, int((2.8 - reentry_gap_ahead) * 18)))
                + traffic_laps_total * 9
                + int(overtake_diff * 15),
                4,
                98,
            )
        )
        reentry = ReentrySnapshot(
            reentry_lap=min(max_lap, sim_pit_lap + 1),
            reentry_pos=reentry_pos,
            car_ahead=reentry_car_ahead,
            gap_ahead_sec=reentry_gap_ahead,
            car_behind=reentry_car_behind,
            gap_behind_sec=reentry_gap_behind,
            in_traffic=reentry_in_traffic,
            traffic_laps_total=traffic_laps_total,
            traffic_risk_index=traffic_risk,
        )

        # Vectorized NumPy Monte Carlo (uses calibrated V4 PINN sigma per lap!)
        mc_iters = int(req.mc_iterations) if run_monte_carlo else 120
        rng = np.random.default_rng(42 + sim_pit_lap * 31 + int(COMPOUND_RANK.get(req.next_compound, 1) * 7))

        n_duel_laps = max(2, check_lap - pre_lap)
        mean_sigma = float(np.mean(sigma_after_pit)) if sigma_after_pit else float(drv.get("consistency_sigma", 0.45))
        # Calibrate per-lap stochastic std from V4 PINN sigma (factor 0.42 separates irreducible race noise from track bias)
        lap_std = max(0.18, min(1.40, mean_sigma * 0.42))

        duel_lap_noise = rng.normal(0.0, lap_std * math.sqrt(n_duel_laps), size=mc_iters)
        # Pit crew execution variance + 3% slow pit stop tail (+2.5s)
        pit_noise_atk = rng.normal(0.0, 0.42, size=mc_iters) + (rng.random(mc_iters) < 0.03) * 2.5
        pit_noise_riv = rng.normal(0.0, 0.42, size=mc_iters) + (rng.random(mc_iters) < 0.03) * 2.5

        mc_gap_check = gap_after_sim + duel_lap_noise + (pit_noise_atk - pit_noise_riv)
        mc_uc_prob = float(np.mean(mc_gap_check < 0.0))

        # Full-race finish time noise & finish position distribution across all other cars at max_lap
        n_rem_laps = max(1, max_lap - sim_pit_lap)
        full_noise = rng.normal(0.0, lap_std * math.sqrt(n_rem_laps), size=mc_iters) + pit_noise_atk
        mc_finish_cums = last_g.sim_cum_time + full_noise
        mc_time_deltas = last_g.actual_cum_time - mc_finish_cums  # positive = faster

        final_others = np.array([o_cum for _, o_cum, _ in other_cars_by_lap.get(max_lap, [])], dtype=np.float64)
        if final_others.size > 0:
            # Broadcast (mc_iters, 1) > (1, n_others) -> exact simulated finish position per trial!
            mc_positions = 1 + np.sum(final_others[None, :] < mc_finish_cums[:, None], axis=1)
        else:
            mc_positions = np.full(mc_iters, sim_finish_pos, dtype=np.int64)

        uniq_pos, counts = np.unique(mc_positions, return_counts=True)
        pos_dist = [
            MonteCarloDistributionBin(pos=int(p), prob_pct=round(float(c) * 100.0 / mc_iters, 1))
            for p, c in zip(uniq_pos, counts)
        ]

        blended_prob = 0.62 * mc_uc_prob + 0.38 * onnx_uc_prob
        exp_pos = float(np.mean(mc_positions))

        mc_summary = MonteCarloSummary(
            iterations=mc_iters,
            mc_undercut_prob_pct=round(mc_uc_prob * 100.0, 1),
            onnx_undercut_prob_pct=round(onnx_uc_prob * 100.0, 1),
            blended_undercut_prob_pct=round(blended_prob * 100.0, 1),
            expected_finish_pos=round(exp_pos, 2),
            actual_finish_pos=actual_finish_pos,
            expected_pos_delta=round(actual_finish_pos - exp_pos, 2),
            p10_time_delta_sec=round(float(np.percentile(mc_time_deltas, 10)), 2),
            p50_time_delta_sec=round(float(np.percentile(mc_time_deltas, 50)), 2),
            p90_time_delta_sec=round(float(np.percentile(mc_time_deltas, 90)), 2),
            position_distribution=pos_dist,
        )

        brief = _build_engineer_brief(
            req=req,
            driver_code=req.driver,
            rival_code=req.rival,
            actual_pit_lap=actual_pit_lap,
            rival_pit_lap=rival_sim_pit,
            reentry=reentry,
            mc=mc_summary,
            total_time_delta=total_time_delta,
            pos_delta=pos_delta,
            is_wet_crossover=is_wet_crossover,
            cliff_exceeded_laps=cliff_exceeded_laps,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return SimulationResponse(
            race_id=req.race_id,
            driver=req.driver,
            rival=req.rival,
            model_version=self.onnx.pipeline_version,
            engine_mode="Hybrid Circuit-Physics + V4 PINN ONNX",
            inference_ms=elapsed_ms,
            actual_pit_lap=actual_pit_lap,
            sim_pit_lap=sim_pit_lap,
            rival_pit_lap=rival_sim_pit,
            sim_compound=req.next_compound,
            effective_pit_loss_sec=round(eff_pit_loss, 2),
            effective_pit_box_sec=round(eff_pit_box, 2),
            actual_finish_pos=actual_finish_pos,
            sim_finish_pos=sim_finish_pos,
            pos_delta=pos_delta,
            total_time_delta_sec=round(total_time_delta, 2),
            check_lap=check_lap,
            gap_before_pit_sec=round(gap_before, 2),
            gap_after_check_actual_sec=round(gap_after_act, 2),
            gap_after_check_sim_sec=round(gap_after_sim, 2),
            undercut_net_gain_sec=round(undercut_net_gain, 2),
            undercut_success_deterministic=undercut_success_det,
            is_wet_crossover=is_wet_crossover,
            reentry=reentry,
            monte_carlo=mc_summary,
            engineer_brief=brief,
            rival_sim_cum_times=rival_cum_map,
            laps=ghost_laps,
        )

    def optimize_grid(self, race: Dict[str, Any], req: OptimizeRequest) -> OptimizeResponse:
        """Scan 2D Strategy Heatmap (Pit Lap x Compound) + Smart Pit-Lap Slider bands."""
        t0 = time.perf_counter()
        meta = race["meta"]
        drv = race["drivers"][req.driver]
        total_laps = int(meta["total_laps"])
        actual_pit = _pick_primary_pit_lap(race, req.driver, drv)

        lo = req.min_lap if req.min_lap is not None else max(6, actual_pit - 9)
        hi = req.max_lap if req.max_lap is not None else min(total_laps - 5, actual_pit + 11)
        if hi <= lo:
            lo, hi = max(6, total_laps // 5), min(total_laps - 5, int(total_laps * 0.65))
        lap_range = list(range(lo, hi + 1))

        compounds: List[TireCompound] = list(DRY_COMPOUNDS)
        if meta.get("has_rain") or req.rain_override_lap is not None:
            compounds.append("INTERMEDIATE")

        cells: List[HeatmapCell] = []
        best_cell: Optional[HeatmapCell] = None
        by_lap: Dict[int, List[HeatmapCell]] = {}

        for lap in lap_range:
            for comp in compounds:
                sim_req = SimulationRequest(
                    race_id=req.race_id,
                    driver=req.driver,
                    rival=req.rival,
                    pit_lap=lap,
                    next_compound=comp,
                    rival_covers_next_lap=req.rival_covers_next_lap,
                    safety_car_lap=req.safety_car_lap,
                    rain_override_lap=req.rain_override_lap,
                    car_pace_offset_sec=req.car_pace_offset_sec,
                    tire_wear_multiplier=req.tire_wear_multiplier,
                    pit_crew_time_sec=req.pit_crew_time_sec,
                    track_temp_delta_c=req.track_temp_delta_c,
                    mc_iterations=120,
                )
                res = self.simulate(race, sim_req, run_monte_carlo=False, fast_grid_mode=True)
                # Composite score balances race finish time gain + undercut probability + avoiding traffic
                score = (
                    res.total_time_delta_sec * 1.0
                    + (res.monte_carlo.blended_undercut_prob_pct - 50.0) * 0.045
                    + res.pos_delta * 1.6
                    - (1.4 if res.reentry.in_traffic else 0.0)
                )
                cell = HeatmapCell(
                    pit_lap=lap,
                    compound=comp,
                    time_delta_sec=res.total_time_delta_sec,
                    sim_finish_pos=res.sim_finish_pos,
                    pos_delta=res.pos_delta,
                    blended_undercut_prob_pct=res.monte_carlo.blended_undercut_prob_pct,
                    onnx_undercut_prob_pct=res.monte_carlo.onnx_undercut_prob_pct,
                    in_traffic=res.reentry.in_traffic,
                    reentry_pos=res.reentry.reentry_pos,
                    composite_score=round(score, 3),
                )
                cells.append(cell)
                by_lap.setdefault(lap, []).append(cell)
                if best_cell is None or cell.composite_score > best_cell.composite_score:
                    best_cell = cell

        assert best_cell is not None
        scores = [max(c.composite_score for c in by_lap[l]) for l in lap_range]
        top_thresh = float(np.percentile(scores, 70)) if scores else 0.0

        window_strip: List[LapWindowBand] = []
        for lap in lap_range:
            best_for_lap = max(by_lap[lap], key=lambda c: c.composite_score)
            if best_for_lap.in_traffic and best_for_lap.composite_score < top_thresh:
                zone = "traffic"
            elif best_for_lap.composite_score >= top_thresh and not best_for_lap.in_traffic:
                zone = "optimal"
            else:
                zone = "marginal"
            window_strip.append(
                LapWindowBand(
                    lap=lap,
                    best_compound=best_for_lap.compound,
                    zone=zone,
                    best_time_delta_sec=best_for_lap.time_delta_sec,
                    best_undercut_prob_pct=best_for_lap.blended_undercut_prob_pct,
                    in_traffic=best_for_lap.in_traffic,
                )
            )

        return OptimizeResponse(
            race_id=req.race_id,
            driver=req.driver,
            rival=req.rival,
            inference_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            lap_range=lap_range,
            compounds=compounds,
            best_pit_lap=best_cell.pit_lap,
            best_compound=best_cell.compound,
            best_time_delta_sec=best_cell.time_delta_sec,
            best_pos_delta=best_cell.pos_delta,
            best_undercut_prob_pct=best_cell.blended_undercut_prob_pct,
            window_strip=window_strip,
            cells=cells,
        )

    def predict_custom_zero_shot(self, req: CustomZeroShotRequest) -> CustomZeroShotResponse:
        """Pure 100% V4 PINN ONNX Zero-Shot prediction for ANY brand-new / fictional circuit or extreme condition!"""
        t0 = time.perf_counter()
        is_unseen_cir = req.circuit_name not in self.onnx.circuit_vocab
        is_unseen_team = req.team_name not in self.onnx.team_vocab

        ages = [1, 5, 10, 15, 20, 25, 30]
        compounds: List[TireCompound] = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]

        def build_row(comp: str, age: int, rain: bool, gap: float) -> Dict[str, Any]:
            is_wet = 1.0 if comp in WET_COMPOUNDS else 0.0
            rain_v = 1.0 if rain else 0.0
            mismatch = 1.0 if ((is_wet == 0.0 and rain_v >= 0.5) or (is_wet == 1.0 and rain_v == 0.0)) else 0.0
            return {
                "CircuitKey": req.circuit_name,
                "Team": req.team_name,
                "Compound": comp,
                "DriverRacePace": req.driver_pace_delta,
                "FuelBurnedLaps": float(req.lap_number - 1),
                "TyreLife": float(age),
                "TyreLifeSq": float(age * age),
                "CompoundRank": COMPOUND_RANK[comp],
                "IsWetCompound": is_wet,
                "Rainfall": rain_v,
                "RainRollingFrac": 0.85 if rain else 0.0,
                "WetMismatch": mismatch,
                "TyreLife_x_TrackTemp": float(age) * (req.track_temp_c / 35.0),
                "IsEarlyStint": 1.0 if age <= 2 else 0.0,
                "StintStartProgress": max(0.02, (req.lap_number - age) / float(req.total_laps)),
                "InDirtyAir": 1.0 if gap < 1.2 else 0.0,
                "DirtyAirIntensity": max(0.0, 1.2 - gap),
                "TrackTemp": req.track_temp_c,
                "AirTemp": req.air_temp_c,
                "Humidity": req.humidity_pct,
                "AirPressure": req.air_pressure_hpa,
                "WindSpeed": req.wind_speed_ms,
                "FreshTyreNum": 1.0,
                "Stint": 2.0,
                "OvertakingDiff": req.overtaking_difficulty,
                "IsStreetCircuit": 1.0 if req.is_street_circuit else 0.0,
                "IsNightRace": 1.0 if req.is_night_race else 0.0,
                "Is2026Era": 1.0 if req.is_2026_era else 0.0,
                "HighAltitudeFlag": 1.0 if req.air_pressure_hpa < 900.0 else 0.0,
            }

        batch_rows: List[Dict[str, Any]] = []
        for comp in compounds:
            for a in ages:
                batch_rows.append(build_row(comp, a, req.rainfall, req.gap_to_car_ahead_sec))

        # Extra 4 diagnostic rows: clean air vs dirty air (0.3s) and dry vs rain-mismatch on MEDIUM age 10
        diag_start = len(batch_rows)
        batch_rows.extend([
            build_row("MEDIUM", 10, False, 5.0),   # clean dry
            build_row("MEDIUM", 10, False, 0.3),   # dirty dry
            build_row("MEDIUM", 10, True, 5.0),    # rain mismatch on MEDIUM
        ])

        mus, sigs = self.onnx.predict_laps_batch(batch_rows)
        sweeps: Dict[str, List[CompoundSweepPoint]] = {}
        mono_map: Dict[str, bool] = {}

        idx = 0
        for comp in compounds:
            pts: List[CompoundSweepPoint] = []
            c_mus: List[float] = []
            for a in ages:
                m_val = float(mus[idx])
                s_val = float(sigs[idx])
                c_mus.append(m_val)
                pts.append(CompoundSweepPoint(tyre_age=a, mu_delta_sec=round(m_val, 3), sigma_sec=round(s_val, 3)))
                idx += 1
            sweeps[comp] = pts
            mono_map[comp] = bool(all(c_mus[k] > c_mus[k - 1] for k in range(1, len(c_mus))))

        da_pen = float(mus[diag_start + 1] - mus[diag_start])
        rain_mis_pen = float(mus[diag_start + 2] - mus[diag_start])

        # Also query undercut_clf.onnx for custom duel parameters
        est_gain = 0.85 * req.duel_undercut_laps + req.duel_pit_crew_delta_sec
        uc_row = {
            "gap_before_sec": req.duel_gap_before_sec,
            "undercut_laps": float(req.duel_undercut_laps),
            "defender_tyre_age": float(req.duel_defender_tyre_age),
            "predicted_gain_sec": est_gain,
            "physics_margin_sec": est_gain - req.duel_gap_before_sec,
            "reentry_in_traffic": 1.0 if req.duel_reentry_gap_sec < 1.5 else 0.0,
            "reentry_gap_sec": req.duel_reentry_gap_sec,
            "pace_diff_sec": -req.driver_pace_delta * 0.5,
            "pit_crew_delta_sec": req.duel_pit_crew_delta_sec,
            "compound_step_delta": -2.0 if req.rainfall else 0.0,
            "is_wet_crossover": 1.0 if req.rainfall else 0.0,
            "is_street_circuit": 1.0 if req.is_street_circuit else 0.0,
            "is_2026_era": 1.0 if req.is_2026_era else 0.0,
            "overtaking_difficulty": req.overtaking_difficulty,
            "track_temp": req.track_temp_c,
        }
        uc_prob = float(self.onnx.predict_undercut_batch([uc_row])[0]) * 100.0

        mode_tag = "Zero-Shot <UNK>=0 Prior (sirkuit baru!)" if is_unseen_cir else f"Learned Circuit Embedding ({req.circuit_name})"
        alt_tag = " | High-Altitude Thin Air (<900 hPa)" if req.air_pressure_hpa < 900 else ""
        note = (
            f"V4 PINN ONNX ({mode_tag}{alt_tag}): Dirty Air +{da_pen:.2f}s/lap, "
            f"Rain Slick-Mismatch +{rain_mis_pen:.2f}s/lap, Undercut Prob {uc_prob:.1f}%."
        )

        return CustomZeroShotResponse(
            circuit_name=req.circuit_name,
            is_unseen_circuit_zero_shot=is_unseen_cir,
            is_unseen_team_zero_shot=is_unseen_team,
            inference_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            monotonic_verified=mono_map,
            compound_sweeps=sweeps,
            dirty_air_penalty_est_sec=round(da_pen, 3),
            rain_mismatch_penalty_est_sec=round(rain_mis_pen, 3),
            undercut_prob_pct=round(uc_prob, 1),
            summary_note=note,
        )
