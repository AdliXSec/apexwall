"""ApexWall FastAPI ONNX Production Backend."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from .config import CORS_ORIGINS, DATA_DIR
from .data_store import RaceDataStore
from .onnx_engine import ApexOnnxEngine
from .schemas import (
    CustomZeroShotRequest,
    CustomZeroShotResponse,
    HealthResponse,
    OptimizeRequest,
    OptimizeResponse,
    SimulationRequest,
    SimulationResponse,
)
from .simulator import HybridStrategySimulator


def _get_rss_mb() -> Optional[float]:
    try:
        # Linux (/proc/self/status) for VPS monitoring without psutil dependency
        if os.path.exists("/proc/self/status"):
            with open("/proc/self/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        kb = float(line.split()[1])
                        return round(kb / 1024.0, 1)
    except Exception:
        pass
    return None


store: Optional[RaceDataStore] = None
onnx_engine: Optional[ApexOnnxEngine] = None
simulator: Optional[HybridStrategySimulator] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global store, onnx_engine, simulator
    store = RaceDataStore(DATA_DIR)
    onnx_engine = ApexOnnxEngine(DATA_DIR)
    onnx_engine.warmup()
    simulator = HybridStrategySimulator(onnx_engine)
    yield


app = FastAPI(
    title="ApexWall F1 Strategy API (V4 PINN + ONNX)",
    version="4.0.0",
    description="Real-time F1 Pit-Window, Undercut & Wet-Crossover Strategy Engine powered by V4 PINN ONNX Runtime.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.2f}"
    return response


def _require_ready():
    if store is None or onnx_engine is None or simulator is None:
        raise HTTPException(status_code=503, detail="ApexWall engine is warming up")
    return store, onnx_engine, simulator


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    st, eng, _ = _require_ready()
    return HealthResponse(
        status="ok",
        pipeline_version=eng.pipeline_version,
        onnx_laptime_loaded=eng.lap_sess is not None,
        onnx_undercut_loaded=eng.uc_sess is not None,
        pinn_monotonic_verified=bool(eng.lap_meta.get("pinn_monotonic_verified", True)),
        hero_races_loaded=len(st.race_ids),
        available_race_ids=st.race_ids,
        data_dir=str(DATA_DIR),
        memory_rss_mb=_get_rss_mb(),
        extra={
            "laptime_onnx_kb": eng.lap_meta.get("size_kb"),
            "undercut_onnx_kb": eng.uc_meta.get("size_kb"),
            "circuits_in_vocab": len(eng.circuit_vocab),
            "teams_in_vocab": len(eng.team_vocab),
        },
    )


@app.get("/api/races", tags=["Races"])
def list_races() -> Dict[str, Any]:
    st, _, _ = _require_ready()
    return st.races_index


@app.get("/api/races/{race_id}", tags=["Races"])
def get_race_detail(race_id: str) -> Dict[str, Any]:
    st, _, _ = _require_ready()
    try:
        return st.get_race(race_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/validation", tags=["Validation"])
def get_validation_report() -> Dict[str, Any]:
    st, _, _ = _require_ready()
    return {
        "validation": st.validation_metrics,
        "audit_report": st.audit_report,
    }


@app.post("/api/simulate", response_model=SimulationResponse, tags=["Simulator"])
def run_simulation(req: SimulationRequest) -> SimulationResponse:
    st, _, sim = _require_ready()
    try:
        race = st.get_race(req.race_id)
        return sim.simulate(race, req, run_monte_carlo=True)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/optimize", response_model=OptimizeResponse, tags=["Simulator"])
def run_strategy_optimizer(req: OptimizeRequest) -> OptimizeResponse:
    st, _, sim = _require_ready()
    try:
        race = st.get_race(req.race_id)
        return sim.optimize_grid(race, req)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict-custom", response_model=CustomZeroShotResponse, tags=["Zero-Shot Lab"])
def run_custom_zero_shot(req: CustomZeroShotRequest) -> CustomZeroShotResponse:
    _, _, sim = _require_ready()
    return sim.predict_custom_zero_shot(req)
