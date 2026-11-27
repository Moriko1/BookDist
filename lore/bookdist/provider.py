"""Adapter between LORE's processing stages and a leased Codex work item."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar

from lore.bookdist import tasks
from lore.extract.runner import ExtractionHalted

_job: ContextVar[tuple[int, str] | None] = ContextVar("bookdist_job", default=None)
_source: ContextVar[dict | None] = ContextVar("bookdist_source", default=None)


@contextmanager
def processing_job(job_id: int, book_id: str):
    token = _job.set((job_id, book_id))
    try:
        yield
    finally:
        _job.reset(token)


@contextmanager
def bound_source(source):
    token = _source.set(source)
    try:
        yield
    finally:
        _source.reset(token)


def source_chunk(chunk):
    return bound_source({"chunk_id": chunk.id, "chapter": chunk.chapter_seq,
                         "scene": chunk.scene_seq, "sequence": chunk.seq,
                         "passages": [_chunk_record(chunk)]})


def _chunk_record(chunk):
    return {"chunk_id": chunk.id, "book_id": chunk.book_id,
            "chapter_seq": chunk.chapter_seq, "text": chunk.text}


def source_chapter(chunks):
    return bound_source({"passages": [_chunk_record(c) for c in chunks]} if _job.get() else None)


def source_evidence(passages):
    return bound_source({"passages": [{"chunk_id": p.chunk_id, "book_id": p.book_id,
                                      "chapter_seq": p.chapter_seq, "text": p.text}
                                     for p in passages]} if _job.get() else None)


def source_questions(batch):
    return bound_source({"questions": [q.as_dict() for q in batch]} if _job.get() else None)


class WaitingForCodex(ExtractionHalted):
    """Yield the stage without dead-lettering a chunk or consuming a retry."""


class CodexTextModel:
    models = ("Codex",)

    def __init__(self, config, site: str):
        job = _job.get()
        if job is None:
            raise RuntimeError("Codex processing requires an account-scoped book job")
        self.config, self.site = config, site
        self.job_id, self.book_id = job
        self.requests_made = 0
        self.last_model = None
        self.attempts = {}

    async def _answer(self, prompt, schema=None):
        value = tasks.request(self.config, self.job_id, self.book_id, self.site,
                              prompt, schema, source=_source.get())
        if value is None:
            # Let sibling calls publish their tasks before bounded_fetch stops
            # starting new items for this stage.
            await asyncio.sleep(0)
            raise WaitingForCodex(tasks.WAITING)
        self.last_model = self.models[0]
        self.requests_made += 1
        self.attempts[self.last_model] = self.requests_made
        return value

    async def generate(self, prompt, *, exhausted_hint=None):
        return await self._answer(prompt)

    async def generate_json(self, prompt, schema, *, exhausted_hint=None, avoid=None):
        return schema.model_validate(await self._answer(prompt, schema))

    async def aclose(self):
        pass
