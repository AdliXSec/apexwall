"""Real ONNX Runtime CPU inference engine for ApexWall V4 PINN + Undercut Classifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import onnxruntime as ort

COMPOUND_RANK: Dict[str, float] = {
    "SOFT": 0.0,
    "MEDIUM": 1.0,
    "HARD": 2.0,
    "INTERMEDIATE": 3.0,
    "WET": 4.0,
}
WET_COMPOUNDS = {"INTERMEDIATE", "WET"}

# Map Hero race meta IDs / circuit names to V4 circuit_vocab keys
RACE_ID_TO_CIRCUIT_KEY: Dict[str, str] = {
    "madring_2026": "Madring",
    "brazil_2026": "Brazil",
    "lasvegas_2026": "Las Vegas",
    "monza_2026": "Monza",
    "silverstone_2024": "Silverstone",
    "bahrain_2024": "Bahrain",
}


class ApexOnnxEngine:
    """Thread-safe, ultra-low-RAM CPU ONNX engine (no PyTorch dependency!)."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.meta: Dict[str, Any] = json.loads((data_dir / "onnx_metadata.json").read_text(encoding="utf-8"))
        self.lap_meta: Dict[str, Any] = self.meta["laptime_resnet"]
        self.uc_meta: Dict[str, Any] = self.meta["undercut_clf"]

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.lap_sess = ort.InferenceSession(
            str(data_dir / self.lap_meta["file"]),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.uc_sess = ort.InferenceSession(
            str(data_dir / self.uc_meta["file"]),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

        self.num_features: List[str] = list(self.lap_meta["num_features"])
        self.uc_features: List[str] = list(self.uc_meta["features"])
        self.circuit_vocab: Dict[str, int] = dict(self.lap_meta["circuit_vocab"])
        self.team_vocab: Dict[str, int] = dict(self.lap_meta["team_vocab"])
        self.compound_vocab: Dict[str, int] = dict(self.lap_meta["compound_vocab"])
        self.pipeline_version: str = str(self.meta.get("pipeline_version", "v4_pinn"))

    def resolve_circuit_key(self, race_id: str, fallback_name: str = "") -> str:
        if race_id in RACE_ID_TO_CIRCUIT_KEY:
            return RACE_ID_TO_CIRCUIT_KEY[race_id]
        if fallback_name in self.circuit_vocab:
            return fallback_name
        low = fallback_name.lower()
        for k in self.circuit_vocab:
            if k.lower() in low:
                return k
        return fallback_name

    def predict_laps_batch(self, rows: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
        """Run batched V4 PINN ONNX inference -> (mu_delta_sec, calibrated_sigma_sec)."""
        n = len(rows)
        if n == 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

        f_count = len(self.num_features)
        x_num = np.empty((n, f_count), dtype=np.float32)
        x_cir = np.empty(n, dtype=np.int64)
        x_team = np.empty(n, dtype=np.int64)
        x_comp = np.empty(n, dtype=np.int64)

        c_vocab = self.circuit_vocab
        t_vocab = self.team_vocab
        cmp_vocab = self.compound_vocab
        feats = self.num_features

        for i, r in enumerate(rows):
            for j, fname in enumerate(feats):
                x_num[i, j] = float(r.get(fname, 0.0))
            x_cir[i] = c_vocab.get(str(r.get("CircuitKey", "")), 0)
            x_team[i] = t_vocab.get(str(r.get("Team", "")), 0)
            x_comp[i] = cmp_vocab.get(str(r.get("Compound", "MEDIUM")), 2)

        mu, sigma = self.lap_sess.run(
            None,
            {"x_num": x_num, "x_cir": x_cir, "x_team": x_team, "x_comp": x_comp},
        )
        return np.asarray(mu, dtype=np.float64).reshape(-1), np.asarray(sigma, dtype=np.float64).reshape(-1)

    def predict_undercut_batch(self, rows: List[Dict[str, Any]]) -> np.ndarray:
        """Run batched calibrated undercut_clf.onnx inference -> prob_success in [0, 1]."""
        n = len(rows)
        if n == 0:
            return np.zeros(0, dtype=np.float64)

        f_count = len(self.uc_features)
        x = np.empty((n, f_count), dtype=np.float32)
        feats = self.uc_features
        for i, r in enumerate(rows):
            for j, fname in enumerate(feats):
                x[i, j] = float(r.get(fname, 0.0))

        probs = self.uc_sess.run(None, {"x_features": x})[0]
        return np.asarray(probs, dtype=np.float64).reshape(-1)

    def warmup(self) -> None:
        """Run tiny warmup call at startup so first user request is < 10 ms."""
        dummy_lap = {
            "CircuitKey": "Bahrain",
            "Team": "McLaren",
            "Compound": "MEDIUM",
            "DriverRacePace": -0.3,
            "FuelBurnedLaps": 20.0,
            "TyreLife": 10.0,
            "TyreLifeSq": 100.0,
            "CompoundRank": 1.0,
            "IsWetCompound": 0.0,
            "Rainfall": 0.0,
            "RainRollingFrac": 0.0,
            "WetMismatch": 0.0,
            "TyreLife_x_TrackTemp": 10.0,
            "IsEarlyStint": 0.0,
            "StintStartProgress": 0.2,
            "InDirtyAir": 0.0,
            "DirtyAirIntensity": 0.0,
            "TrackTemp": 32.0,
            "AirTemp": 24.0,
            "Humidity": 45.0,
            "AirPressure": 1012.0,
            "WindSpeed": 2.0,
            "FreshTyreNum": 1.0,
            "Stint": 2.0,
            "OvertakingDiff": 0.45,
            "IsStreetCircuit": 0.0,
            "IsNightRace": 0.0,
            "Is2026Era": 1.0,
            "HighAltitudeFlag": 0.0,
        }
        self.predict_laps_batch([dummy_lap])
        self.predict_undercut_batch([{f: 0.0 for f in self.uc_features}])
