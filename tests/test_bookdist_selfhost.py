"""Linux web/worker path: an explicit writer uses the normal upload and enqueue operation."""
import asyncio
import json
import socket
import sys
from pathlib import Path

import pytest
import sqlalchemy as sa
import uvicorn
from fastapi.testclient import TestClient
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from lore.bookdist import tasks
from lore.central import mcp_tokens, queue
from lore.central.models import Job, User
from lore.config import LoreConfig
from lore.db.sqlite import open_db
from lore.extract.prompts import build_prompt
from lore.extract.schemas import ChunkExtraction
from lore.orchestrator import jobs
from lore.tenancy import config_for
from lore.web import friendly
from lore.worker import Worker
from tests.auth_fixtures import BASE_URL, NOW, make_app, make_settings, sign_in
from tests.central_fixtures import central_sessions
from tests.test_web_upload import epub_bytes, send
from tests.test_worker import FakeStage, library


def test_selfhost_writers_import_only_their_own_valid_books(tmp_path, monkeypatch):
    monkeypatch.setenv("BOOKDIST_PROCESSING", "codex")
    sessions, _ = central_sessions(tmp_path)
    with sessions() as db:
        db.get(User, "alice").role = "admin"
        db.commit()
    app = make_app(LoreConfig(data_dir=tmp_path / "library"), sessions,
                   selfhost=True, auth=make_settings(selfhost=True), providers={})
    account = sign_in(app, sessions, "alice")
    assert account.get("/api/mcp").json()["bookdist_writer"] is True
    mint = "/api/me/mcp-tokens"
    created = account.post(mint, json={"name": "Desktop writer", "purpose": "bookdist_writer"})
    assert created.status_code == 201
    token = created.json()["token"]
    reader = account.post(mint, json={"name": "Desktop reader"}).json()["token"]
    client = TestClient(app, base_url=BASE_URL)
    def auth(raw):
        return {"Authorization": "Bearer " + raw}
    assert client.post(mint, json={"name": "more"}, headers=auth(token)).status_code == 401
    assert client.get("/api/bookdist/status", headers=auth(reader)).status_code == 401
    assert send(client, b"no book here", headers=auth(reader)).status_code == 401
    assert send(client, b"no book here", headers=auth(token)).json()["error"]["code"] == "not_a_book"
    payload = epub_bytes(tmp_path)
    added = send(client, payload, world="Local test world", headers=auth(token))
    assert added.status_code == 202, added.text
    book_id = added.json()["book_id"]
    assert added.json()["world"]["name"] == "Local test world"
    assert send(client, payload, headers=auth(token)).json()["book_id"] == book_id
    status = client.get("/api/bookdist/status", params={"book_id": book_id}, headers=auth(token)).json()
    with sessions() as db:
        job_id = db.scalar(sa.select(Job.id).where(Job.book_id == book_id))
    assert status["job"] == {"id": job_id, "state": "queued", "outcome": None}
    assert account.delete(mint + "/" + created.json()["id"]).status_code == 200
    assert client.post("/api/bookdist/tasks/claim", headers=auth(token)).status_code == 401


@pytest.mark.parametrize("code", ["invalid_client", "invalid_book", "unknown_schema", "lease_expired",
                                  "lease_mismatch", "result_conflict", "invalid_result"])
def test_processing_errors_keep_their_codes_and_mask_untrusted_details(code):
    error = friendly.public_error({"code": code, "message": "secret-field: client supplied text"}, "ref")
    assert error == {"code": code, "message": friendly.FIXED[code], "request_id": "ref"}


@pytest.mark.parametrize("mode", ["legacy", "tagged", "guarded", "other"])
def test_continue_failed_process_keeps_the_codex_job_and_work(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("BOOKDIST_PROCESSING", "off" if mode == "other" else "codex")
    sessions, _ = central_sessions(tmp_path)
    base = LoreConfig(data_dir=tmp_path / "libraries")
    config = config_for(base, "alice")
    book = "original"
    library(base, "alice", book)
    with sessions() as db:
        db.get(User, "alice").role = "admin"
        db.commit()
    app = make_app(base, sessions, selfhost=True, auth=make_settings(selfhost=True), providers={})
    client = sign_in(app, sessions, "alice")
    route = f"/api/books/{book}/continue"
    if mode in {"tagged", "guarded"}:
        original = client.post(route).json()["job"]
    else:
        with sessions() as db:
            original = queue.enqueue(db, "alice", book, "process")[0].id
    with sessions() as db:
        assert queue.claim_next(db, "worker").id == original
        queue.finish(db, original, "worker", failed=True, outcome="failed", error="embedding unavailable")
        failed = db.get(Job, original)
        expected = {"expected_job_id": original, "expected_attempts": failed.attempts,
                    "expected_finished_at": failed.finished_at.isoformat()}
    conn = open_db(config.sqlite_path)
    try:
        jobs.start_job(conn, book, "load", 2, done=1)
        jobs.fail(conn, book, "embedding unavailable")
    finally:
        conn.close()
    # Legacy jobs have no provider marker. The task is their durable provenance.
    if mode not in {"tagged", "guarded"}:
        source = {"passages": [{"text": "Mara raised the lantern."}]}
        prompt = build_prompt(source["passages"][0]["text"])
        assert tasks.request(config, original, book, "extract", prompt, ChunkExtraction, source=source) is None
        task = tasks.claim(config, client_id="reader", book_id=book)["task"]
        submit = dict(task_id=task["id"], lease_token=task["lease_token"], result={"entities": [], "triplets": []})
        assert tasks.submit(config, **submit)["status"] == "accepted"
    if mode == "other":
        # Ordinary provider checks still apply before Continue can enqueue.
        from tests.auth_fixtures import give_key
        give_key(sessions, "alice")
    if mode == "guarded":
        naive = failed.finished_at.replace(tzinfo=None).isoformat(sep=" ")
        assert client.post(route, json={**expected, "expected_finished_at": naive}).status_code == 422
        for stale in ({"expected_job_id": original + 1}, {"expected_attempts": 2},
                      {"expected_finished_at": NOW.isoformat()}):
            refused = client.post(route, json={**expected, **stale})
            assert refused.status_code == 409
            with sessions() as db:
                pending, = db.scalars(sa.select(Job)).all()
                assert (pending.id, pending.state, pending.attempts) == (original, "failed", 1)
    response = client.post(route, **({"json": expected} if mode == "guarded" else {}))
    assert response.status_code == 202, response.text
    resumed = response.json()["job"]
    assert (resumed == original) == (mode != "other")
    if mode == "guarded":
        assert client.post(route, json=expected).status_code == 409
    assert client.post(route).json()["job"] == resumed
    with sessions() as db:
        row = db.get(Job, resumed)
        assert row.state == "queued" and row.attempts == 0
        assert all(x is None for x in (row.error, row.outcome, row.finished_at, row.claimed_by,
                                       row.claimed_at, row.heartbeat_at, row.not_before))
        assert len(db.scalars(sa.select(Job)).all()) == (2 if mode == "other" else 1)
    conn = open_db(config.sqlite_path)
    try:
        checkpoint = jobs.get_job(conn, book)
        assert (checkpoint.stage, checkpoint.done_items) == ("load", 1)
    finally:
        conn.close()
    if mode == "legacy":
        assert tasks.request(config, resumed, book, "extract", prompt, ChunkExtraction, source=source) == submit["result"]
        assert tasks.submit(config, **submit)["status"] == "already_accepted"
        monkeypatch.setenv("LORE_SELFHOST", "1")
        ran = []
        worker = Worker(base, sessions, worker_id="resumed",
                        make_stages=lambda _: [FakeStage("extract", ran), FakeStage("load", ran)])
        finished = worker.run_once()
        assert (finished.id, finished.state) == (original, "done")
        assert ran == [("alice", book, "load")]


async def test_stdio_submission_rejects_unsupported_evidence_then_accepts_same_lease(tmp_path, monkeypatch):
    monkeypatch.setenv("BOOKDIST_PROCESSING", "codex")
    sessions, _ = central_sessions(tmp_path)
    base = LoreConfig(data_dir=tmp_path / "libraries")
    with sessions() as db:
        db.get(User, "alice").role = "admin"
        _, token = mcp_tokens.create(db, "alice", "Test writer", NOW, bookdist_writer=True)
        db.commit()
    credentials = tmp_path / "writer"
    credentials.write_text(token)

    book = "fixture"
    text = "Mara fastened the book to a brass ring."
    tasks.request(config_for(base, "alice"), 1, book, "extract", build_prompt(text), ChunkExtraction,
                  source={"passages": [{"book_id": book, "chunk_id": "fixture:1:0",
                                        "chapter_seq": 1, "text": text}]})
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        app = make_app(base, sessions, selfhost=True, auth=make_settings(selfhost=True, base_url=url),
                       providers={})
        # The in-process server shares pytest's logger levels, handlers, and propagation.
        server = uvicorn.Server(uvicorn.Config(app, log_config=None))
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(15):
                while not server.started:
                    if serving.done():
                        await serving
                        pytest.fail("Loopback server stopped during startup")
                    await asyncio.sleep(.01)
            bridge = Path(__file__).resolve().parents[1] / "scripts" / "bookdist_codex.py"
            params = StdioServerParameters(command=sys.executable, args=[str(bridge)], env={
                "BOOKDIST_URL": url, "BOOKDIST_TOKEN_FILE": str(credentials)})
            async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
                await session.initialize()
                async def call(name, args):
                    reply = await session.call_tool(name, args)
                    assert not reply.is_error
                    return reply.structured_content or json.loads(reply.content[0].text)
                task = (await call("claim_task", {"book_id": book}))["task"]
                lease = {"task_id": task["id"], "lease_token": task["lease_token"]}
                edge = {"subject": "Mara", "predicate": "FASTENED", "object": "book",
                        "confidence": 1.0, "evidence": "An invented quotation."}
                result = {"entities": [], "triplets": [edge]}
                bad = (await call("submit_task", {**lease, "result": result}))["error"]
                assert bad["code"] == "invalid_result" and "verbatim quote" in bad["message"]
                assert bad["request_id"] != "unknown"
                hidden = (await call("submit_task", {**lease,
                              "result": {**result, "private-field-do-not-echo": 1}}))["error"]
                assert hidden["code"] == "invalid_result" and "private-field" not in str(hidden)
                edge["evidence"] = text
                assert await call("submit_task", {**lease, "result": result}) == {"status": "accepted"}
                assert await call("submit_task", {**lease, "result": result}) == {"status": "already_accepted"}
        finally:
            server.should_exit = True
            await serving
