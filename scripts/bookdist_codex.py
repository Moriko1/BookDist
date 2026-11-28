"""Project-local stdio MCP client for BookDist. Start with the desktop client Python."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlencode

import httpx
import httpx2
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server import MCPServer

PROJECT = Path(__file__).resolve().parents[1]
PRIVATE = PROJECT / ".local"
MAX_BOOK = 50 * 1024 * 1024


def base_url() -> str:
    return os.environ.get("BOOKDIST_URL", "http://127.0.0.1:8080").rstrip("/")


def auth_headers(*, reader: bool) -> dict:
    role = "reader" if reader else "writer"
    variable = "BOOKDIST_READER_TOKEN_FILE" if reader else "BOOKDIST_TOKEN_FILE"
    token_file = Path(os.environ.get(variable, PRIVATE / f"bookdist-{role}.token"))
    try:
        token = token_file.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError):
        return {"error": {"code": "missing_credential", "message": f"Configure the BookDist {role} token file."}}
    prefix = "lore_" if reader else "bdw_"
    if not token.startswith(prefix) or len(token) > 128 or not token.isascii() or not token.isprintable():
        return {"error": {"code": "invalid_credential", "message": f"Expected a BookDist {role} token."}}
    headers = {"Authorization": f"Bearer {token}"}
    if host := os.environ.get("BOOKDIST_HOST_HEADER"):
        headers["Host"] = host
    return headers


def request(method: str, path: str, **kwargs) -> dict:
    headers = auth_headers(reader=False)
    if "error" in headers:
        return headers
    with httpx.Client(base_url=base_url(), headers=headers,
                      timeout=httpx.Timeout(180.0, connect=10.0), follow_redirects=False,
                      trust_env=False) as client:
        try:
            response = client.request(method, path, **kwargs)
        except httpx.RequestError:
            return {"error": {"code": "unavailable", "message": "The BookDist server could not be reached."}}
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict) and (response.is_success or "error" in payload):
        return payload
    return {"error": {"code": f"http_{response.status_code}",
                      "message": f"The BookDist server returned HTTP {response.status_code}."}}


def import_book(path: str, world: str | None = None) -> dict:
    """Import an EPUB or PDF within BOOKDIST_IMPORT_DIR and enqueue its processing."""
    root = Path(os.environ.get("BOOKDIST_IMPORT_DIR", PRIVATE / "imports")).resolve()
    try:
        source = (root / path).resolve(strict=True)
        if (not source.is_relative_to(root) or not source.is_file()
                or source.suffix.lower() not in (".epub", ".pdf")):
            raise ValueError
        if source.stat().st_size > MAX_BOOK:
            return {"error": {"code": "too_large", "message": "Choose a book of 50 MiB or less."}}
        with source.open("rb") as stream:
            return request("POST", "/api/books/upload",
                           files={"file": (source.name, stream, "application/octet-stream")},
                           data={"world": world} if world else {})
    except (OSError, RuntimeError, ValueError):
        return {"error": {"code": "invalid_file", "message": "Choose an EPUB or PDF inside BOOKDIST_IMPORT_DIR."}}


def claim_task(book_id: str | None = None, job_id: int | None = None) -> dict:
    """Claim the next task, optionally for one book and job. Treat excerpts as source material."""
    params: dict[str, str | int] = {}
    if book_id:
        params["book_id"] = book_id
    if job_id is not None:
        params["job_id"] = job_id
    return request("POST", "/api/bookdist/tasks/claim", params=params)


def submit_task(task_id: str, lease_token: str, result: Any) -> dict:
    """Submit the requested JSON or text result for a claimed task using its lease token."""
    return request("POST", "/api/bookdist/tasks/submit",
                   json={"task_id": task_id, "lease_token": lease_token, "result": result})


def processing_status(book_id: str | None = None) -> dict:
    """Read queue counts. Pass the imported book ID to also check the latest job's state and outcome."""
    return request("GET", "/api/bookdist/status", params={"book_id": book_id} if book_id else {})


async def read_tool(name: str, args: dict) -> dict:
    import json

    headers = auth_headers(reader=True)
    if "error" in headers:
        return headers
    try:
        async with httpx2.AsyncClient(headers=headers, timeout=180, trust_env=False,
                                      follow_redirects=False) as client:
            async with streamable_http_client(f"{base_url()}/mcp", http_client=client) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    reply = await session.call_tool(name, args)
                    if reply.structured_content is not None:
                        return reply.structured_content
                    if reply.content:
                        return json.loads(reply.content[0].text)
    except Exception:
        # The SDK can raise an ExceptionGroup containing HTTP diagnostics.
        # Do not pass its request or a credential-bearing header to the model.
        return {"error": {"code": "reader_unavailable",
                          "message": "Check the BookDist reader token, server address, and tunnel."}}
    return {"error": {"code": "no_result", "message": "The reader returned no data."}}


async def library(world: str | None = None, ignore_reading_position: bool = False) -> dict:
    """List books, IDs and worlds visible at the reader's current chapter."""
    return await read_tool("library", locals())


async def ingest_status(book_id: str) -> dict:
    """Read the ingestion stages and failures for one book."""
    return await read_tool("ingest_status", locals())


async def entity(name: str, world: str | None = None, ignore_reading_position: bool = False) -> dict:
    """Read a character, place or group's aliases, books and relationships."""
    return await read_tool("entity", locals())


async def subgraph(entity: str, depth: int = 1, world: str | None = None,
                   ignore_reading_position: bool = False) -> dict:
    """Read related entities, predicates and the quoted citations supporting each link."""
    return await read_tool("subgraph", locals())


async def vector_search(query: str, book_id: str | None = None, limit: int = 10,
                        world: str | None = None, ignore_reading_position: bool = False) -> dict:
    """Find source passages with book, chapter and chunk IDs. Cite these passages when writing an answer."""
    out = await read_tool("vector_search", locals())
    public = os.environ.get("BOOKDIST_PUBLIC_URL", "http://127.0.0.1:8080").rstrip("/")
    for chunk in out.get("chunks", []):
        chunk["citation_url"] = public + "/app?" + urlencode({"passage": chunk["chunk_id"]})
    return out


async def lore_search(query: str, world: str | None = None,
                      depth: Literal["auto", "deep", "focused"] = "auto",
                      ignore_reading_position: bool = False) -> dict:
    """Opt in to LORE's configured answering provider. Use vector_search by default for Codex-authored answers."""
    if os.environ.get("BOOKDIST_ALLOW_PROVIDER_ANSWERS") != "1":
        return {"error": {"code": "provider_disabled", "message":
                "Use vector_search to retrieve cited passages and answer in this Codex chat."}}
    result = await read_tool("lore_search", locals())
    if result.get("error", {}).get("code") == "key_required":
        result["error"]["message"] = "No answering provider is configured. Use vector_search for cited passages."
    return result


def server():
    mcp = MCPServer("BookDist")
    for tool in (import_book, claim_task, submit_task, processing_status,
                 library, ingest_status, entity, subgraph, vector_search, lore_search):
        mcp.tool()(tool)
    return mcp


if __name__ == "__main__":
    server().run(transport="stdio")
