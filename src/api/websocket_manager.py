"""
WebSocket connection manager for real-time dashboard streaming.
Handles multiple concurrent clients with automatic cleanup.
"""

from __future__ import annotations
import json
import asyncio
from typing import Optional
from fastapi import WebSocket


class ConnectionManager:
    """
    Manages WebSocket connections for real-time data streaming.
    Thread-safe, supports broadcasting to all connected clients.
    """

    def __init__(self):
        self.active_connections: list[WebSocket] = []
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket):
        """Accept and register a new WebSocket connection."""
        await websocket.accept()
        async with self._lock:
            self.active_connections.append(websocket)

    async def disconnect(self, websocket: WebSocket):
        """Remove a disconnected client."""
        async with self._lock:
            if websocket in self.active_connections:
                self.active_connections.remove(websocket)

    async def broadcast(self, data: dict):
        """Send data to all connected clients. Remove dead connections."""
        async with self._lock:
            dead = []
            for ws in self.active_connections:
                try:
                    await ws.send_text(json.dumps(data))
                except Exception:
                    dead.append(ws)
            for ws in dead:
                self.active_connections.remove(ws)

    @property
    def client_count(self) -> int:
        return len(self.active_connections)