"""POST /api/reports builds a PDF with the same tool the agent uses; download serves it.

Downloads look the file up by report ID in the database (never by a client-supplied path)
and refuse any stored path outside the reports directory.
"""

from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import text

from app.api.deps import Services, SvcDep
from app.demo.ratelimit import client_id
from app.tools.base import ToolError
from app.tools.report import ReportInput, generate_report

router = APIRouter(prefix="/api/reports", tags=["reports"])


class ReportCreated(BaseModel):
    report_id: str
    game: str
    patch_before: str
    patch_after: str
    download_url: str
    pages: int


class ReportRequest(BaseModel):
    game: str
    patch_after: str = "latest"
    patch_before: str | None = None


@router.post("", response_model=ReportCreated, status_code=201)
async def create_report(req: ReportRequest, request: Request, svc: SvcDep):
    if svc.settings.demo_mode:  # no model cost, but CPU and disk: limit it like replays
        cid = client_id(request, svc.settings.trusted_proxy_hops)
        if not svc.limits.cheap.hit(cid):
            raise HTTPException(
                status_code=429,
                detail="Too many reports. Try again later.",
                headers={"Retry-After": str(svc.limits.cheap.retry_after(cid))},
            )
    try:
        res = await generate_report(
            svc.ctx,
            ReportInput(game=req.game, patch_after=req.patch_after, patch_before=req.patch_before),
        )
    except ToolError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return ReportCreated(**res.model_dump(include=set(ReportCreated.model_fields)))


def _reports_dir(svc: Services) -> Path:
    return (svc.ctx.reports_dir or svc.settings.reports_dir).resolve()


@router.get("/{report_id}/download")
async def download(report_id: uuid.UUID, svc: SvcDep) -> FileResponse:
    async with svc.ctx.session() as s:
        row = (
            await s.execute(
                text("""
                  SELECT r.file_path, g.slug, pt.version AS patch_to
                  FROM reports r JOIN games g ON g.id = r.game_id
                  LEFT JOIN patches pt ON pt.id = r.patch_to
                  WHERE r.id = :id
                """),
                {"id": report_id},
            )
        ).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Report not found")
    path = Path(row.file_path).resolve()
    if not path.is_relative_to(_reports_dir(svc)) or not path.is_file():
        raise HTTPException(status_code=404, detail="Report file is missing")
    safe_patch = "".join(c if c.isalnum() else "-" for c in (row.patch_to or "report"))
    return FileResponse(
        path, media_type="application/pdf", filename=f"{row.slug}_{safe_patch}_impact.pdf"
    )
