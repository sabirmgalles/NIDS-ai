"""API FastAPI + WebSocket temps réel.

    uvicorn nids.server:app --host 0.0.0.0 --port 8420

Variables d'environnement : NIDS_RATE (flux/s de rejeu, 20), NIDS_ENFORCE=1 (vrai blocage iptables),
NIDS_API_KEY (si défini, exigé en en-tête X-API-Key sur les routes qui modifient l'état),
NIDS_MODELS_DIR, NIDS_DATA_DIR.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .data import parse_flows
from .engine import Engine

API_KEY = os.getenv("NIDS_API_KEY")
ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "frontend" / "dist"
DATASETS = ROOT / "datasets"
MAX_UPLOAD = 60 * 1024 * 1024


def require_key(x_api_key: Optional[str] = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, "X-API-Key invalide ou absent")


@asynccontextmanager
async def lifespan(app: FastAPI):
    eng = Engine(models_dir=os.getenv("NIDS_MODELS_DIR", str(ROOT / "models")), data_dir=os.getenv("NIDS_DATA_DIR"),
                 rate=int(os.getenv("NIDS_RATE", "20")), enforce=os.getenv("NIDS_ENFORCE") == "1")
    app.state.engine = eng
    eng.start()
    yield
    await eng.stop()


_kw = {}
if "telemetry" in inspect.signature(FastAPI.__init__).parameters:   # FastAPI récents : télémétrie OTel native
    _kw["telemetry"] = {"tracing": False, "metrics": False, "logs": False}   # inutile ici, et fragile selon la version d'opentelemetry
app = FastAPI(title="NIDS-AI API", version="2.0", lifespan=lifespan, **_kw)
origins = [o for o in os.getenv("NIDS_CORS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])


def eng(ws_or_none=None) -> Engine:
    return app.state.engine


class Control(BaseModel):
    rate: Optional[int] = Field(default=None, ge=1, le=5000)
    paused: Optional[bool] = None


class Flows(BaseModel):
    flows: list[dict] = Field(min_length=1, max_length=5000)


@app.get("/api/health")
def health():
    e = eng()
    return {"status": "ok", "model": e.metrics.get("model"), "features": e.pre.n_features, "uptime_s": e.stats()["uptime_s"]}


@app.get("/api/metrics")
def metrics():
    return eng().metrics


@app.get("/api/stats")
def stats():
    return eng().stats()


@app.get("/api/blocklist")
def blocklist():
    return eng().prevention.active_blocks()


@app.get("/api/audit-log")
def audit():
    return eng().prevention.audit_log()


@app.post("/api/unblock", dependencies=[Depends(require_key)])
def unblock(ip: str):
    return {"unblocked": eng().prevention.unblock(ip, "déblocage manuel (dashboard)"), "ip": ip}


@app.post("/api/control", dependencies=[Depends(require_key)])
def control(c: Control):
    e = eng()
    if c.rate is not None:
        e.rate = c.rate
    if c.paused is not None:
        e.paused = c.paused
    return {"rate": e.rate, "paused": e.paused}


@app.post("/api/predict", dependencies=[Depends(require_key)])
async def predict(body: Flows):
    """Classe de vrais flux (41 features NSL-KDD par flux, + src_ip optionnel)."""
    try:
        events = eng().ingest(body.flows)
    except ValueError as ex:
        raise HTTPException(422, str(ex))
    return {"count": len(events), "events": events}


@app.post("/api/import", dependencies=[Depends(require_key)])
async def import_data(request: Request, mode: str = "replay", name: str = "fichier importé",
                      loop: bool = False, rate: Optional[int] = Query(default=None, ge=1, le=5000)):
    """Corps = contenu brut du fichier. mode=batch : analyse rapide ; mode=replay : rejeu live dans le dashboard."""
    if mode not in ("replay", "batch"):
        raise HTTPException(422, "mode doit être 'replay' ou 'batch'")
    if int(request.headers.get("content-length") or 0) > MAX_UPLOAD:
        raise HTTPException(413, "fichier trop gros (60 Mo max)")
    body = await request.body()
    if len(body) > MAX_UPLOAD:
        raise HTTPException(413, "fichier trop gros (60 Mo max)")
    try:
        df, info = await asyncio.to_thread(parse_flows, body)
    except ValueError as ex:
        raise HTTPException(422, str(ex))
    e = eng()
    if mode == "batch":
        res = await asyncio.to_thread(e.evaluate_batch, df)
        return {"mode": "batch", "name": name, **info, **res}
    e.set_source(df, name, loop)
    if rate:
        e.rate = rate
    return {"mode": "replay", "name": name, **info, "rate": e.rate}


@app.post("/api/source/reset", dependencies=[Depends(require_key)])
def source_reset():
    eng().reset_source()
    return {"source": eng().source_name}


@app.get("/api/datasets")
def datasets():
    idx = DATASETS / "index.json"
    return json.loads(idx.read_text(encoding="utf-8")) if idx.exists() else []


@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()
    e = eng()
    q = e.subscribe()
    try:
        await websocket.send_json(e.snapshot())

        async def drain():                 # détecte la déconnexion du client
            while True:
                await websocket.receive_text()

        reader = asyncio.create_task(drain())
        while not reader.done():
            try:
                msg = await asyncio.wait_for(q.get(), timeout=5)
            except asyncio.TimeoutError:
                continue
            await websocket.send_json(msg)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        e.unsubscribe(q)


if DATASETS.exists():
    app.mount("/datasets", StaticFiles(directory=DATASETS), name="datasets")
if DIST.exists():                           # en prod : le même process sert le front compilé
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")
