"""
FastAPI REST API + WebSocket endpoints for the AtmosphereML system.
Provides real-time monitoring, historical data, model info, and control.
"""

from __future__ import annotations
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pathlib import Path
from datetime import datetime, timezone

from config.settings import settings
from src.api.websocket_manager import ConnectionManager

app = FastAPI(
    title="AtmosphereML API",
    description="AI-Powered Smart Environment Control System",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.api.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ws_manager = ConnectionManager()

_system_state: dict = {}


def set_system_state(state: dict):
    global _system_state
    _system_state = state


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the real-time dashboard."""
    dashboard_path = Path(__file__).parent.parent.parent / "dashboard" / "index.html"
    if dashboard_path.exists():
        return HTMLResponse(content=dashboard_path.read_text())
    return HTMLResponse(content="<h1>AtmosphereML Running</h1>")


@app.get("/api/v1/status")
async def system_status():
    """Get current system status and health."""
    return {
        "status": "running",
        "mode": settings.mode.value,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "connected_clients": ws_manager.client_count,
        "state": _system_state,
    }


@app.get("/api/v1/sensors/latest")
async def latest_readings():
    """Get the most recent sensor readings."""
    return _system_state.get("latest_reading", {})


@app.get("/api/v1/control/current")
async def current_control():
    """Get the current control action."""
    return _system_state.get("last_control", {})


@app.get("/api/v1/model/info")
async def model_info():
    """Get information about the loaded ML models."""
    return _system_state.get("model_info", {})


@app.get("/api/v1/anomalies/recent")
async def recent_anomalies():
    """Get recent anomaly detections."""
    return _system_state.get("anomalies", [])


@app.get("/api/v1/health")
async def health_check():
    """Kubernetes-style health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now(timezone.utc).isoformat()}


@app.websocket("/ws/live")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time data streaming.
    Clients receive JSON updates on every control cycle.
    """
    await ws_manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        await ws_manager.disconnect(websocket)