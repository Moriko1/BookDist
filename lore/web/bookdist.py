"""Account-scoped BookDist processing routes for the desktop MCP bridge."""
from __future__ import annotations

from typing import Any

import sqlalchemy as sa
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from lore.auth.current import AuthContext
from lore.bookdist import tasks
from lore.central import mcp_tokens
from lore.central.models import Job
from lore.tenancy import CurrentUser


class Submission(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_id: str = Field(min_length=1, max_length=128)
    lease_token: str = Field(min_length=1, max_length=256)
    result: Any


def writer(ctx: AuthContext, request: Request) -> tuple[CurrentUser, str]:
    """Only a dedicated, active account credential can use processing operations."""
    scheme, _, raw = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer":
        with ctx.sessions() as db:
            row = mcp_tokens.resolve(db, raw, ctx.now(), bookdist_writer=True)
            if row is not None:
                principal = (CurrentUser(row.user_id), row.id)
                db.commit()
                return principal
    raise HTTPException(401, "A BookDist writer token is required.",
                        headers={"WWW-Authenticate": "Bearer"})


def build_router(ctx: AuthContext, library_of) -> APIRouter:
    router = APIRouter(prefix="/api/bookdist")

    @router.get("/status")
    def status(request: Request, book_id: str | None = Query(default=None, max_length=128)):
        user, _ = writer(ctx, request)
        result = tasks.status(library_of(user), book_id=book_id)
        if book_id is not None:
            with ctx.sessions() as db:
                job = db.scalar(sa.select(Job).where(Job.user_id == user.id, Job.book_id == book_id)
                                .order_by(Job.id.desc()).limit(1))
                result["job"] = {"id": job.id, "state": job.state, "outcome": job.outcome} if job else None
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    @router.post("/tasks/claim")
    def claim(request: Request, book_id: str | None = Query(default=None, max_length=128),
              job_id: int | None = Query(default=None, gt=0)):
        user, client = writer(ctx, request)
        return JSONResponse(tasks.claim(library_of(user), client_id=client, book_id=book_id, job_id=job_id),
                            headers={"Cache-Control": "no-store"})

    @router.post("/tasks/submit")
    def submit(request: Request, body: Submission):
        user, _ = writer(ctx, request)
        try:
            result = tasks.submit(library_of(user), task_id=body.task_id,
                                  lease_token=body.lease_token, result=body.result,
                                  wake=lambda job_id, book_id: tasks.wake_job(ctx.sessions, user.id, job_id, book_id))
        except tasks.TaskError as exc:
            status_code = {"invalid_result": 422, "not_found": 404}.get(exc.code, 409)
            return JSONResponse({"error": {"code": exc.code, "message": str(exc)}},
                                status_code=status_code, headers={"Cache-Control": "no-store"})
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    return router
