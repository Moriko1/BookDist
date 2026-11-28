"""Durable Codex work in each reader's private data directory.

The caller supplies the library selected by authenticated tenancy. The worker
persists the exact upstream request before yielding its job. On replay the
same request consumes the validated result, including after a process restart.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from pydantic import ValidationError

PROVIDER = "codex"
WAITING = "Waiting for Codex"
LEASE_SECONDS = 15 * 60
MAX_RESULT_BYTES = 256 * 1024


def enabled() -> bool:
    return os.environ.get("BOOKDIST_PROCESSING", "").strip().lower() == PROVIDER


class TaskError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False)


def _path(config):
    return Path(config.data_dir) / "bookdist-work.sqlite3"


@contextmanager
def _transaction(config):
    path = _path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=15)
    db.row_factory = sqlite3.Row
    try:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS work (
            id TEXT PRIMARY KEY, job_id INTEGER NOT NULL, book_id TEXT NOT NULL,
            site TEXT NOT NULL, prompt TEXT NOT NULL, schema_name TEXT, schema_json TEXT, source TEXT,
            created REAL NOT NULL, client_id TEXT, lease_token TEXT, expires REAL,
            result TEXT)""")
        db.execute("CREATE INDEX IF NOT EXISTS work_job ON work(job_id)")
        yield db
        db.commit()
    finally:
        db.close()


def request(config, job_id: int, book_id: str, site: str, prompt: str, schema, *, source=None):
    """Return a completed result or enqueue it once and return None."""
    name = schema.__name__ if schema is not None else None
    spec = _json(schema.model_json_schema()) if schema is not None else None
    key = _json([job_id, book_id, site, source, prompt, name, spec]).encode("utf-8")
    task_id = hashlib.sha256(key).hexdigest()
    with _transaction(config) as db:
        db.execute("""INSERT INTO work
                      (id,job_id,book_id,site,prompt,schema_name,schema_json,source,created)
                      VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO NOTHING""",
                   (task_id, job_id, book_id, site, prompt, name, spec, _json(source), time.time()))
        row = db.execute("SELECT result FROM work WHERE id=?", (task_id,)).fetchone()
    return json.loads(row["result"]) if row["result"] is not None else None


def claim(config, *, client_id: str, book_id: str | None = None, job_id: int | None = None):
    """Replay/renew this client's current lease or take the oldest available task."""
    if not isinstance(client_id, str) or not 1 <= len(client_id.strip()) <= 128:
        raise TaskError("invalid_client", "Provide a client ID of 1 to 128 characters.")
    if book_id is not None and (not isinstance(book_id, str) or not 1 <= len(book_id) <= 200):
        raise TaskError("invalid_book", "Provide a book ID of 1 to 200 characters.")
    scope = " AND book_id=?" if book_id is not None else ""
    scope_args = (book_id,) if book_id is not None else ()
    if job_id is not None:
        scope += " AND job_id=?"
        scope_args += (job_id,)
    with _transaction(config) as db:
        now = time.time()
        row = db.execute("SELECT * FROM work WHERE result IS NULL AND client_id=? AND expires>?"
                         + scope + " ORDER BY created,id LIMIT 1", (client_id, now, *scope_args)).fetchone()
        if row is None:
            row = db.execute("SELECT * FROM work WHERE result IS NULL AND (expires IS NULL OR expires<=?)"
                             + scope + " ORDER BY created,id LIMIT 1", (now, *scope_args)).fetchone()
            if row is None:
                return {"task": None}
            token = secrets.token_urlsafe(32)
        else:
            token = row["lease_token"]
        expires = now + LEASE_SECONDS
        db.execute("UPDATE work SET client_id=?,lease_token=?,expires=? WHERE id=?",
                   (client_id, token, expires, row["id"]))
        # The prompt already includes the passages; return their references
        # without doubling the MCP response size.
        source = json.loads(row["source"]) or {}
        if "passages" in source:
            source["passages"] = [{k: v for k, v in p.items() if k != "text"} for p in source["passages"]]
        source.pop("questions", None)
        return {"task": {"id": row["id"], "book_id": row["book_id"], "stage": row["site"],
                         "source": source, "prompt": row["prompt"],
                         "schema": json.loads(row["schema_json"])
                         if row["schema_json"] else None,
                         "response_kind": "json" if row["schema_name"] else "text",
                         "lease_token": token, "lease_expires_at": expires}}


def _validate(row, result):
    if not row["schema_name"]:
        if not isinstance(result, str) or not result.strip():
            raise TaskError("invalid_result", "This task expects a nonempty text response.")
        if row["site"] == "adjudicate" and result.strip().lower() not in {"yes", "no"}:
            raise TaskError("invalid_result", "Answer this question with yes or no.")
        if row["site"] in {"synonyms", "disambiguate"}:
            from lore.resolve.disambiguation import AnswerMismatchError, Question, parse_batch_answers
            from lore.resolve.synonyms import SynonymQuestion, parse_synonym_answers
            question, parse = ((Question, parse_batch_answers) if row["site"] == "disambiguate"
                               else (SynonymQuestion, parse_synonym_answers))
            batch = [question.from_dict(q) for q in json.loads(row["source"])["questions"]]
            try:
                parse(batch, result)
            except AnswerMismatchError:
                raise TaskError("invalid_result", "Provide one correctly numbered answer "
                                "for each supplied question.") from None
        return
    from lore.beats.build import BeatsAnswer
    from lore.codex.build import CodexAnswer
    from lore.extract.schemas import ChunkExtraction
    from lore.graph.adjudicate import NarratorAnswer, SpeakerAnswers

    models = (ChunkExtraction, BeatsAnswer, CodexAnswer, NarratorAnswer, SpeakerAnswers)
    model = next((m for m in models if m.__name__ == row["schema_name"]), None)
    if model is None:
        raise TaskError("unknown_schema", "The installed worker cannot validate this task type.")
    required = json.loads(row["schema_json"]).get("required", [])
    if not isinstance(result, dict) or any(name not in result for name in required):
        raise TaskError("invalid_result", "Include all required fields from this task's schema.")
    try:
        value = model.model_validate(result, strict=True, extra="forbid")
    except ValidationError as exc:
        error = exc.errors(include_input=False)[0]
        field = ".".join(map(str, error["loc"])) or "response"
        raise TaskError("invalid_result", f"{field}: {error['msg']}") from None
    sources = (json.loads(row["source"]) or {}).get("passages", [])
    if model is ChunkExtraction:
        if len(sources) != 1 or any(not t.evidence.strip() or t.evidence not in sources[0]["text"]
                                    for t in value.triplets):
            raise TaskError("invalid_result", "Each relationship needs a verbatim quote "
                            "from this task's source passage.")
    elif model in (BeatsAnswer, CodexAnswer):
        from lore.query.models import Passage
        from lore.query.synthesize import Claim, Synthesis, verify_claims
        from lore.beats.build import MAX_QUOTE_WORDS as BEAT_LIMIT
        from lore.codex.build import MAX_QUOTE_WORDS as PROFILE_LIMIT

        passages = [Passage(n=i, **p) for i, p in enumerate(sources, 1)]
        quotes = ([b.quote for b in value.beats] if model is BeatsAnswer else
                  [s.quote for s in [*value.identity, *value.statements]])
        limit = BEAT_LIMIT if model is BeatsAnswer else PROFILE_LIMIT
        for quote in quotes:
            claims = [Claim(text="", passage=p.n, quote=quote) for p in passages]
            kept, _ = verify_claims(Synthesis(claims=claims, can_answer=True), passages)
            if len(quote.split()) > limit or not kept or not any(
                    quote.strip() in p.text for p in passages):
                raise TaskError("invalid_result", "Each quote must be a supported verbatim span "
                                "from one of this task's original passages.")


def submit(config, *, task_id: str, lease_token: str, result, wake=None):
    try:
        encoded = _json(result)
        size = len(encoded.encode("utf-8"))
    except (TypeError, UnicodeError, ValueError, RecursionError):
        raise TaskError("invalid_result", "Response must be valid JSON.") from None
    if size > MAX_RESULT_BYTES:
        raise TaskError("invalid_result", "Response exceeds the 256 KiB limit.")
    with _transaction(config) as db:
        row = db.execute("SELECT * FROM work WHERE id=?", (task_id,)).fetchone()
        if row is None:
            raise TaskError("not_found", "No such task in this library.")
        if (not isinstance(lease_token, str) or not lease_token.isascii() or not row["lease_token"]
                or not secrets.compare_digest(lease_token, row["lease_token"])):
            raise TaskError("lease_mismatch", "The lease does not belong to this submission.")
        if row["result"] is not None:
            if row["result"] != encoded:
                raise TaskError("result_conflict", "A different result was already accepted.")
            outcome = "already_accepted"
        else:
            if row["expires"] <= time.time():
                raise TaskError("lease_expired", "Claim the task again before submitting.")
            _validate(row, result)
            db.execute("UPDATE work SET result=? WHERE id=?", (encoded, task_id))
            outcome = "accepted"
        ready = db.execute("SELECT 1 FROM work WHERE job_id=? AND result IS NULL LIMIT 1",
                           (row["job_id"],)).fetchone() is None
    if ready and wake is not None:
        wake(row["job_id"], row["book_id"])
    return {"status": outcome}


def wake_job(sessions, user_id, job_id, book_id):
    """Wake the previously deferred worker after the account's result commits."""
    from sqlalchemy import update
    from lore.central.models import Job, QUEUED

    with sessions() as db:
        db.execute(update(Job).where(Job.id == job_id, Job.user_id == user_id,
                                     Job.book_id == book_id, Job.state == QUEUED)
                   .values(not_before=None))
        db.commit()


def status(config, *, book_id: str | None = None):
    counts = {"queued": 0, "leased": 0, "complete": 0}
    if _path(config).is_file():
        with _transaction(config) as db:
            sql = """SELECT CASE WHEN result IS NOT NULL THEN 'complete'
                     WHEN expires>? THEN 'leased' ELSE 'queued' END AS state,
                     COUNT(*) AS n FROM work"""
            args = [time.time()]
            if book_id is not None:
                sql += " WHERE book_id=?"
                args.append(book_id)
            for row in db.execute(sql + " GROUP BY state", args):
                counts[row["state"]] = row["n"]
    waiting = counts["queued"] + counts["leased"]
    return {**counts, "waiting": bool(waiting), "label": WAITING if waiting else None}


def waiting(config, job_id):
    if not _path(config).is_file():
        return False
    with _transaction(config) as db:
        return db.execute("SELECT 1 FROM work WHERE job_id=? AND result IS NULL LIMIT 1",
                          (job_id,)).fetchone() is not None


def latest_work_job(config, book_id: str) -> int | None:
    """Identify an existing Codex job created before process jobs recorded their provider."""
    if not _path(config).is_file():
        return None
    with _transaction(config) as db:
        return db.execute("SELECT MAX(job_id) FROM work WHERE book_id=?", (book_id,)).fetchone()[0]


def forget_book(config, book_id):
    if _path(config).is_file():
        with _transaction(config) as db:
            db.execute("""DELETE FROM work WHERE book_id=? OR EXISTS (
                        SELECT 1 FROM json_each(work.source, '$.passages') AS p
                        WHERE json_extract(p.value, '$.book_id')=?)""", (book_id, book_id))
