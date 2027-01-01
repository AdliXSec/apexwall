"""End-to-end automated tests for ApexWall FastAPI ONNX Backend (real V4 PINN models!)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def test_health_and_races() -> None:
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["pipeline_version"] == "v4_pinn"
        assert body["onnx_laptime_loaded"] is True
        assert body["onnx_undercut_loaded"] is True
        assert body["pinn_monotonic_verified"] is True
        assert body["hero_races_loaded"] == 6

        races = client.get("/api/races").json()["races"]
        assert len(races) == 6
        for entry in races:
            detail = client.get(f"/api/races/{entry['id']}")
            assert detail.status_code == 200
            payload = detail.json()
            assert len(payload["track"]["points"]) == 320
            assert len(payload["drivers"]) >= 18


def test_validation_endpoint_includes_blind_audit() -> None:
    with TestClient(app) as client:
        r = client.get("/api/validation")
        assert r.status_code == 200
        data = r.json()
        val = data["validation"]
        assert val["summary"]["total_races_trained"] == 60
        assert val["blind_unseen_audit_v3_vs_v4"]["total_unseen_laps"] == 3874
        assert val["blind_unseen_audit_v3_vs_v4"]["v4_pinn_overall"]["monotonicity_pass"] is True


def test_simulate_all_six_hero_presets() -> None:
    with TestClient(app) as client:
        races = client.get("/api/races").json()["races"]
        for entry in races:
            p = entry["preset"]
            res = client.post(
                "/api/simulate",
                json={
                    "race_id": entry["id"],
                    "driver": p["driver"],
                    "rival": p["rival"],
                    "pit_lap": p["suggested_pit_lap"],
                    "next_compound": p["suggested_compound"],
                    "mc_iterations": 300,
                },
            )
            assert res.status_code == 200, f"Failed on {entry['id']}: {res.text}"
            out = res.json()
            assert len(out["laps"]) >= 40
            assert 0.0 <= out["monte_carlo"]["blended_undercut_prob_pct"] <= 100.0
            assert len(out["engineer_brief"]["reasons"]) == 3
            assert out["inference_ms"] < 2000.0


def test_what_if_physics_sensitivity_and_rain_crossover() -> None:
    with TestClient(app) as client:
        # 0. Exact Counterfactual Baseline Identity: simulating actual pit lap & compound with 0 overrides -> ~0.0s delta!
        r_ident = client.post(
            "/api/simulate",
            json={
                "race_id": "bahrain_2024",
                "driver": "PIA",
                "rival": "NOR",
                "pit_lap": 12,
                "next_compound": "HARD",
                "mc_iterations": 200,
            },
        ).json()
        assert abs(r_ident["total_time_delta_sec"]) < 2.0, f"Baseline drifted: {r_ident['total_time_delta_sec']}"

        base_req = {
            "race_id": "bahrain_2024",
            "driver": "PIA",
            "rival": "NOR",
            "pit_lap": 11,
            "next_compound": "HARD",
            "mc_iterations": 300,
        }
        r_base = client.post("/api/simulate", json=base_req).json()

        # 1. Slow pit stop (6.0s vs ~2.35s) MUST hurt total finish time delta!
        r_slow_pit = client.post("/api/simulate", json={**base_req, "pit_crew_time_sec": 6.0}).json()
        assert r_slow_pit["total_time_delta_sec"] < r_base["total_time_delta_sec"] - 2.0

        # 2. Safety Car on pit lap MUST save substantial pit loss time!
        r_sc = client.post("/api/simulate", json={**base_req, "safety_car_lap": 11}).json()
        assert r_sc["effective_pit_loss_sec"] < r_base["effective_pit_loss_sec"] - 8.0
        assert r_sc["total_time_delta_sec"] > r_base["total_time_delta_sec"] + 5.0

        # 3. Silverstone 2024 Dry->Wet Crossover (HAM vs PIA Lap 26): INTERMEDIATE MUST crush SOFT slicks in rain!
        r_silv_inter = client.post(
            "/api/simulate",
            json={
                "race_id": "silverstone_2024",
                "driver": "HAM",
                "rival": "PIA",
                "pit_lap": 26,
                "next_compound": "INTERMEDIATE",
                "mc_iterations": 300,
            },
        ).json()
        r_silv_soft = client.post(
            "/api/simulate",
            json={
                "race_id": "silverstone_2024",
                "driver": "HAM",
                "rival": "PIA",
                "pit_lap": 26,
                "next_compound": "SOFT",
                "mc_iterations": 300,
            },
        ).json()
        assert r_silv_inter["sim_compound"] == "INTERMEDIATE"
        assert r_silv_inter["total_time_delta_sec"] > r_silv_soft["total_time_delta_sec"] + 15.0

        # 4. Brazil 2026 Wet->Dry Crossover (HAM vs LEC Lap 13): track dries L15-38 so SOFT MUST crush INTERMEDIATE!
        r_br_soft = client.post(
            "/api/simulate",
            json={
                "race_id": "brazil_2026",
                "driver": "HAM",
                "rival": "LEC",
                "pit_lap": 13,
                "next_compound": "SOFT",
                "mc_iterations": 300,
            },
        ).json()
        r_br_inter = client.post(
            "/api/simulate",
            json={
                "race_id": "brazil_2026",
                "driver": "HAM",
                "rival": "LEC",
                "pit_lap": 13,
                "next_compound": "INTERMEDIATE",
                "mc_iterations": 300,
            },
        ).json()
        assert r_br_soft["total_time_delta_sec"] > r_br_inter["total_time_delta_sec"] + 25.0
        assert abs(r_br_soft["total_time_delta_sec"]) < 25.0

        # 5. Dry race (Bahrain) fitting INTERMEDIATE MUST be much slower than HARD!
        r_inter_dry = client.post("/api/simulate", json={**base_req, "next_compound": "INTERMEDIATE"}).json()
        assert r_inter_dry["total_time_delta_sec"] < r_base["total_time_delta_sec"] - 15.0


def test_strategy_heatmap_optimizer() -> None:
    with TestClient(app) as client:
        res = client.post(
            "/api/optimize",
            json={
                "race_id": "bahrain_2024",
                "driver": "PIA",
                "rival": "NOR",
            },
        )
        assert res.status_code == 200
        out = res.json()
        assert len(out["lap_range"]) >= 10
        assert len(out["cells"]) == len(out["lap_range"]) * len(out["compounds"])
        assert len(out["window_strip"]) == len(out["lap_range"])
        assert out["best_pit_lap"] in out["lap_range"]


def test_zero_shot_custom_fictional_circuit() -> None:
    with TestClient(app) as client:
        res = client.post(
            "/api/predict-custom",
            json={
                "circuit_name": "Jakarta Street GP",
                "team_name": "Garuda Racing",
                "track_temp_c": 44.0,
                "air_pressure_hpa": 1009.0,
                "rainfall": False,
                "is_street_circuit": True,
                "is_2026_era": True,
            },
        )
        assert res.status_code == 200
        out = res.json()
        assert out["is_unseen_circuit_zero_shot"] is True
        assert out["is_unseen_team_zero_shot"] is True
        assert out["monotonic_verified"]["SOFT"] is True
        assert out["monotonic_verified"]["MEDIUM"] is True
        assert out["monotonic_verified"]["HARD"] is True
        assert out["dirty_air_penalty_est_sec"] > 0.0
        assert out["rain_mismatch_penalty_est_sec"] > 1.0
        assert 0.0 <= out["undercut_prob_pct"] <= 100.0
