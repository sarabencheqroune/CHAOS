"""CHAOS local dashboard. Run from the project root."""
from pathlib import Path
import hashlib
import json
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
RESULTS = ROOT / "results"
DATA = RESULTS / "chaos_dashboard.json"
MANIFEST = RESULTS / "chaos_dashboard_manifest.json"
app = FastAPI(title="CHAOS — Predicting the Unpredictable", version="1.0")

@lru_cache(maxsize=2)
def verified_payload(data_stamp, manifest_stamp):
    raw = DATA.read_bytes()
    manifest = json.loads(MANIFEST.read_text())
    if manifest.get("schema_version") != 1 or manifest.get("dashboard_file") != DATA.name:
        raise ValueError("Unsupported dashboard manifest")
    if hashlib.sha256(raw).hexdigest() != manifest.get("dashboard_sha256"):
        raise ValueError("Dashboard checksum mismatch. Rerun notebook 10.")
    dashboard = json.loads(raw)
    if dashboard.get("schema_version") != 1 or set(dashboard.get("systems", {})) != {"lorenz", "pendulum"}:
        raise ValueError("Unsupported dashboard data")
    return raw

def payload():
    try:
        return verified_payload(DATA.stat().st_mtime_ns, MANIFEST.stat().st_mtime_ns)
    except (OSError, ValueError, TypeError):
        raise HTTPException(503, detail="Dashboard data unavailable or inconsistent. Run notebook 10 in the CHAOS project to generate both dashboard files.")

@app.get("/api/dashboard")
def dashboard():
    return Response(payload(), media_type="application/json", headers={"Cache-Control": "no-cache"})

@app.get("/api/health")
def health():
    payload()
    return {"status": "ready", "schema_version": 1}

@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")

app.mount("/static", StaticFiles(directory=STATIC), name="static")
