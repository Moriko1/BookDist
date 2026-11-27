"""Exercise the real processing stages with claimed results and deterministic embeddings."""
from datetime import datetime, timedelta, timezone

import kuzu

from lore.bookdist import tasks
from lore.central import queue
from lore.config import LoreConfig
from lore.db.kuzu_store import KuzuStore
from lore.db.sqlite import open_db
from lore.inference.ollama import OllamaProvider
from lore.ingest.models import Chunk
from lore.ingest.registry import ingest_book
from lore.orchestrator import jobs
from lore.tenancy import config_for
from lore.worker import Worker
from tests.central_fixtures import central_sessions


def test_owned_passage_resumes_through_graph_and_profiles(tmp_path, monkeypatch):
    monkeypatch.setenv("BOOKDIST_PROCESSING", "codex")
    monkeypatch.setenv("LORE_SELFHOST", "1")
    # Keep this tiny test's real embedded graph within the test runner's memory budget.
    database = kuzu.Database
    def small_graph(path, **options):
        options.update(buffer_pool_size=64 << 20, max_db_size=1 << 30, max_num_threads=2)
        return database(path, **options)
    monkeypatch.setattr(kuzu, "Database", small_graph)

    async def embed(self, texts, *, model):
        return [[1.0] + [0.0] * 767 for _ in texts]
    monkeypatch.setattr(OllamaProvider, "embed", embed)
    base = LoreConfig.load().model_copy(update={"data_dir": tmp_path / "libraries"})
    config = config_for(base, "alice")
    book = "abababababababab"
    passage = "Mara guided Jules across the river with her lantern."
    chunks = [Chunk(f"{book}:1:{i}", book, 1, 0, i, f"{passage} {detail}") for i, detail in
              enumerate(("It was dawn.", "The waters rose.", "Fog formed.", "The sun appeared."))]
    config.ensure_dirs()
    db = open_db(config.sqlite_path)
    try:
        ingest_book(db, book_id=book, title="The crossing", author=None, source="upload",
                    file_path="crossing.epub", chunks=chunks)
    finally:
        db.close()
    sessions, _ = central_sessions(tmp_path, users=("alice",))
    with sessions() as session:
        queue.enqueue(session, "alice", book, "process")
    now = datetime.now(timezone.utc)
    seen = set()
    for i in range(24):
        # A new worker each turn proves the task can survive a restart.
        now += timedelta(seconds=5)
        finished = Worker(base, sessions, clock=lambda: now, worker_id=f"worker-{i}").run_once()
        assert finished is not None
        if finished.state == "done":
            break
        assert finished.state == "queued", finished.error
        db = open_db(config.sqlite_path)
        try:
            assert jobs.get_job(db, book).stopped_reason == tasks.WAITING
        finally:
            db.close()
        assert tasks.status(config)["waiting"]
        while (item := tasks.claim(config, client_id="test")["task"]) is not None:
            site = item["stage"]
            seen.add(site)
            if site == "extract":
                assert item["source"]["chunk_id"] in {c.id for c in chunks}
                answer = {"entities": [{"kind": "Character", "name": "Mara"},
                                       {"kind": "Character", "name": "Jules"}],
                          "triplets": [{"subject": "Mara", "predicate": "INTERACTS_WITH",
                                       "object": "Jules", "evidence": passage, "confidence": 1.0}]}
            elif site == "beats":
                answer = {"beats": [{"entities": ["Mara"], "kind": "action",
                                     "text": "Mara carries a lantern.", "quote": passage}]}
            elif site == "codex":
                answer = {"summary": "Mara carries a lantern.", "identity": [],
                          "statements": [{"aspect": "action", "text": "Mara carries a lantern.",
                                          "quote": passage}]}
            else:
                raise AssertionError(f"unexpected task {site}")
            tasks.submit(config, task_id=item["id"], lease_token=item["lease_token"], result=answer)
    assert finished.state == "done"
    assert {"extract", "beats", "codex"}.issubset(seen)
    store = KuzuStore(config.kuzu_dir / "graph", read_only=True)
    try:
        quotes = list(store.execute("MATCH ()-[r:REL]->() RETURN r.evidence,r.chunk_id"))
        assert {tuple(row) for row in quotes} == {(passage, chunk.id) for chunk in chunks}
    finally:
        store.close()
