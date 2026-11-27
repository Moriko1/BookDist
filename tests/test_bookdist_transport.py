"""Exercise the desktop stdio transport with an HTTP test double, and the real bearer resolver."""
import json
import sys
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from lore.central import mcp_tokens
from lore.central.models import User
from lore.config import LoreConfig
from lore.tenancy import config_for
from lore.web.bookdist import build_router
from tests.central_fixtures import central_sessions


def test_bookdist_citations_obey_the_position_without_a_world_parameter(tmp_path):
    from lore.db.sqlite import open_db
    from lore.query.explore import passage
    from lore.reading_position import ReadingPosition, set_position
    from lore.worlds import create_world

    config = LoreConfig(data_dir=tmp_path / "reader")
    conn = open_db(config.sqlite_path)
    try:
        world_id = create_world(conn, "Citation test")
        conn.execute("INSERT INTO books (id,title,file_path,world_id) VALUES ('bk','Example','book.epub',?)",
                     (world_id,))
        conn.executemany("INSERT INTO chunks (id,book_id,chapter_seq,scene_seq,seq,text) VALUES (?,'bk',?,0,0,?)",
                         [("bk:1:0", 1, "Visible passage"), ("bk:2:0", 2, "Hidden passage")])
        set_position(conn, ReadingPosition(world_id, "bk", chapter=1, enabled=True))
    finally:
        conn.close()
    assert passage(config, "bk:1:0")["text"] == "Visible passage"
    assert passage(config, "bk:2:0")["error"]["code"] == "not_found"


def test_writer_token_isolated_from_readers_other_accounts_and_revoked(tmp_path):
    from lore.bookdist import tasks
    now = datetime.now(timezone.utc)
    sessions, _ = central_sessions(tmp_path)
    base = LoreConfig(data_dir=tmp_path / "library")
    ctx = SimpleNamespace(sessions=sessions, now=lambda: now)
    with sessions() as db:
        _, reader = mcp_tokens.create(db, "alice", "Reader", now)
        alice_row, alice = mcp_tokens.create(db, "alice", "Writer", now, bookdist_writer=True)
        _, bob = mcp_tokens.create(db, "bob", "Writer", now, bookdist_writer=True)
        alice_id = alice_row.id
        assert mcp_tokens.resolve(db, alice, now) is None
        db.commit()
    tasks.request(config_for(base, "alice"), 1, "book", "example", "Some text.", None)
    api = FastAPI()
    api.include_router(build_router(ctx, lambda user: config_for(base, user.id)))
    client = TestClient(api)
    def bearer(raw):
        return {"Authorization": "Bearer " + raw}
    for raw in ("", "not-a-token", "oauth_access_token", reader):
        assert client.get("/api/bookdist/status", headers=bearer(raw)).status_code == 401
    claim = "/api/bookdist/tasks/claim"
    assert client.post(claim, headers=bearer(bob)).json() == {"task": None}
    assert client.post(claim, params={"book_id": "another-book"}, headers=bearer(alice)).json() == {"task": None}
    task = client.post(claim, headers=bearer(alice)).json()["task"]
    body = {"task_id": task["id"], "lease_token": task["lease_token"], "result": "Answer"}
    assert client.post("/api/bookdist/tasks/submit", headers=bearer(bob), json=body).status_code == 404
    with sessions() as db:
        assert mcp_tokens.revoke(db, "alice", alice_id, now)
        db.get(User, "bob").status = "disabled"
        db.commit()
    for raw in (alice, bob):
        assert client.post(claim, headers=bearer(raw)).status_code == 401


@contextmanager
def endpoint(calls):
    class Handler(BaseHTTPRequestHandler):
        def respond(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            calls.append((self.command, self.path, self.headers["Authorization"], body))
            data = b'{"ok":true}'
            if self.path == "/mcp":
                rpc = json.loads(body)
                if "id" not in rpc:
                    self.send_response(202)
                    self.end_headers()
                    return
                if rpc["method"] == "initialize":
                    result = {"protocolVersion": rpc["params"]["protocolVersion"], "capabilities": {"tools": {}},
                              "serverInfo": {"name": "fixture", "version": "1"}}
                elif rpc["method"] == "tools/list":
                    result = {"tools": [{"name": "vector_search", "inputSchema": {"type": "object"}}]}
                else:
                    output = {"chunks": [{"chunk_id": "chapter #1"}]}
                    result = {"content": [{"type": "text", "text": json.dumps(output)}],
                              "structuredContent": output}
                data = json.dumps({"jsonrpc": "2.0", "id": rpc["id"], "result": result}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        do_POST = respond
        do_GET = respond
        def log_message(self, *args):
            pass
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


async def test_stdio_mcp_streams_approved_file_and_dispatches_processing(tmp_path):
    imports = tmp_path / "books"
    imports.mkdir()
    content = b"%PDF-1.4 local transport fixture"
    (imports / "source.pdf").write_bytes(content)
    (tmp_path / "outside.pdf").write_bytes(content)
    token_file = tmp_path / "token"
    token_file.write_text("bdw_test_fixture")
    reader_file = tmp_path / "reader"
    reader_file.write_text("lore_reader_fixture")
    script = Path(__file__).resolve().parents[1] / "scripts" / "bookdist_codex.py"
    calls = []
    with endpoint(calls) as url:
        params = StdioServerParameters(command=sys.executable, args=[str(script)], env={
            "BOOKDIST_URL": url, "BOOKDIST_TOKEN_FILE": str(token_file), "BOOKDIST_IMPORT_DIR": str(imports),
            "BOOKDIST_READER_TOKEN_FILE": str(reader_file), "BOOKDIST_PUBLIC_URL": "https://books.example"})
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listing = await session.list_tools()
                assert {t.name for t in listing.tools} == {
                    "import_book", "claim_task", "submit_task", "processing_status", "library", "entity",
                    "subgraph", "vector_search", "lore_search", "ingest_status"}
                denied = await session.call_tool("import_book", {"path": "../outside.pdf"})
                assert "invalid_file" in denied.content[0].text
                assert not calls
                for name, args in [
                    ("import_book", {"path": "source.pdf", "world": "Test world"}),
                    ("claim_task", {"book_id": "book"}),
                    ("submit_task", {"task_id": "test", "lease_token": "lease", "result": {"items": []}}),
                    ("processing_status", {"book_id": "book"}),
                ]:
                    reply = await session.call_tool(name, args)
                    assert json.loads(reply.content[0].text) == {"ok": True}
                result = await session.call_tool("vector_search", {"query": "a passage"})
                assert json.loads(result.content[0].text)["chunks"] == [
                    {"chunk_id": "chapter #1", "citation_url": "https://books.example/app?passage=chapter+%231"}]
                before = len(calls)
                disabled = await session.call_tool("lore_search", {"query": "a question"})
                assert "provider_disabled" in disabled.content[0].text and len(calls) == before
    assert [(method, path) for method, path, _, _ in calls[:4]] == [
        ("POST", "/api/books/upload"), ("POST", "/api/bookdist/tasks/claim?book_id=book"),
        ("POST", "/api/bookdist/tasks/submit"), ("GET", "/api/bookdist/status?book_id=book")]
    assert all(auth == "Bearer bdw_test_fixture" for _, _, auth, _ in calls[:4])
    assert all(auth == "Bearer lore_reader_fixture" for _, _, auth, _ in calls[4:])
    assert content in calls[0][3] and b"Test world" in calls[0][3]
