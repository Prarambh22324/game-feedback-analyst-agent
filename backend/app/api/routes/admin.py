"""Admin endpoints, off unless ADMIN_TOKEN is set. Bearer token, compared in constant time.

POST /api/admin/sync[?game=slug] starts a review sync in the background (202), or 409 if one
is running. GET /api/admin/sync returns whether one is running and the last result.
"""

from __future__ import annotations

import secrets

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import JSONResponse

from app.api.deps import Services, SvcDep

router = APIRouter(prefix="/api/admin", tags=["admin"])


def require_admin(svc: Services, authorization: str | None) -> None:
    token = svc.settings.admin_token
    if not token:
        raise HTTPException(status_code=404, detail="Not found")
    given = (authorization or "").removeprefix("Bearer ").strip()
    if not secrets.compare_digest(given.encode(), token.encode()):
        raise HTTPException(status_code=401, detail="Invalid admin token")


@router.post("/sync", status_code=202)
async def start_sync(
    svc: SvcDep, game: str | None = None, authorization: str | None = Header(None)
):
    require_admin(svc, authorization)
    if not svc.sync.start(only=game, trigger="admin"):
        return JSONResponse(status_code=409, content={"detail": "A sync is already running."})
    return {"status": "started", "game": game}


@router.get("/sync")
async def sync_status(svc: SvcDep, authorization: str | None = Header(None)) -> dict:
    require_admin(svc, authorization)
    return {"running": svc.sync.running, "last": svc.sync.last}
