"""Configuration & path resolution for ApexWall FastAPI ONNX backend."""

from __future__ import annotations

import os
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent


def resolve_data_dir() -> Path:
    """Resolve V4 PINN data & ONNX directory (works both locally and in Docker)."""
    env_dir = os.getenv("APEXWALL_DATA_DIR")
    if env_dir:
        p = Path(env_dir).resolve()
        if p.exists():
            return p

    candidates = [
        BACKEND_ROOT / "data",
        Path("/app/data"),
    ]
    for cand in candidates:
        if (cand / "onnx_metadata.json").exists():
            return cand

    raise FileNotFoundError(
        "ApexWall data directory containing onnx_metadata.json not found. "
        "Set APEXWALL_DATA_DIR or extract apexwall_data_bundle_v4.zip into backend/data/."
    )


DATA_DIR = resolve_data_dir()
CORS_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "APEXWALL_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8090,http://127.0.0.1:8090,*",
    ).split(",")
    if o.strip()
]
MC_DEFAULT_ITERATIONS = int(os.getenv("APEXWALL_MC_ITERATIONS", "500"))
