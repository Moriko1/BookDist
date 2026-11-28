import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest

from lore.bookdist import tasks
from lore.bookdist.provider import CodexTextModel, WaitingForCodex, processing_job, source_chunk
from lore.config import LoreConfig
from lore.extract.prompts import build_prompt
from lore.extract.schemas import ChunkExtraction
from lore.ingest.models import Chunk


def test_model_replay_reads_validated_source_evidence(tmp_path):
    cfg = LoreConfig(data_dir=tmp_path)
    chunk = Chunk("chunk-2", "book", 2, 1, 1, "Mara opened the red door.")
    prompt = build_prompt(chunk.text)
    with processing_job(1, "book"), source_chunk(chunk):
        model = CodexTextModel(cfg, "extract")
        with pytest.raises(WaitingForCodex):
            asyncio.run(model.generate_json(prompt, ChunkExtraction))
        with pytest.raises(WaitingForCodex):
            asyncio.run(model.generate_json(prompt, ChunkExtraction))
        assert tasks.status(cfg)["queued"] == 1
        task = tasks.claim(cfg, client_id="workstation")["task"]
        assert task["schema"] == ChunkExtraction.model_json_schema()
        assert task["source"]["chunk_id"] == "chunk-2"
        lease = dict(task_id=task["id"], lease_token=task["lease_token"])
        good = {"subject": "Mara", "predicate": "OPENED", "object": "door",
                "evidence": "Mara opened the red door.", "confidence": 1.0}
        for bad in [{"entities": []},
                    {"entities": [{"name": " ", "kind": "Place"}], "triplets": []},
                    {"entities": [], "triplets": [{**good, "evidence": "Read the PASSAGE"}]},
                    {"entities": [], "triplets": [{**good, "evidence": "invented"}]}]:
            with pytest.raises(tasks.TaskError) as caught:
                tasks.submit(cfg, **lease, result=bad)
            assert caught.value.code == "invalid_result"
        result = {"entities": [], "triplets": [good]}
        assert tasks.submit(cfg, **lease, result=result)["status"] == "accepted"
        assert tasks.submit(cfg, **lease, result=result)["status"] == "already_accepted"
        with pytest.raises(tasks.TaskError, match="different result"):
            tasks.submit(cfg, **lease, result={"entities": [], "triplets": []})
        new_model = CodexTextModel(cfg, "extract")
        assert asyncio.run(new_model.generate_json(prompt, ChunkExtraction)).model_dump() == result
        assert tasks.status(cfg, book_id="book")["waiting"] is False
    tasks.forget_book(cfg, "book")
    assert tasks.status(cfg)["complete"] == 0


def test_concurrent_claims_expiry_and_account_isolation(tmp_path, monkeypatch):
    alice = LoreConfig(data_dir=tmp_path / "alice")
    bob = LoreConfig(data_dir=tmp_path / "bob")
    now = [1000.]
    monkeypatch.setattr(tasks.time, "time", lambda: now[0])
    tasks.request(alice, 1, "book", "adjudicate", "Choose yes or no.", None)
    with ThreadPoolExecutor(max_workers=4) as pool:
        claims = list(pool.map(lambda name: tasks.claim(alice, client_id=name)["task"],
                               ["a", "b", "c", "d"]))
    only, = [row for row in claims if row is not None]
    assert tasks.claim(bob, client_id="a")["task"] is None
    params = dict(task_id=only["id"], lease_token=only["lease_token"], result="no")
    with pytest.raises(tasks.TaskError, match="No such task"):
        tasks.submit(bob, **params)
    now[0] += tasks.LEASE_SECONDS + 1
    with pytest.raises(tasks.TaskError, match="again"):
        tasks.submit(alice, **params)
    replacement = tasks.claim(alice, client_id="new")["task"]
    assert replacement["id"] == only["id"] and replacement["lease_token"] != only["lease_token"]
    assert tasks.claim(alice, client_id="new")["task"]["lease_token"] == replacement["lease_token"]
    with pytest.raises(tasks.TaskError, match="lease"):
        tasks.submit(alice, **params)
    tasks.submit(alice, **{**params, "lease_token": replacement["lease_token"]})
    assert tasks.request(alice, 1, "book", "adjudicate", "Choose yes or no.", None) == "no"


@pytest.mark.parametrize("site,field", [("beats", "beats"), ("codex", "identity"),
                                       ("codex", "statements")])
def test_derived_quotes_use_one_original_passage(tmp_path, site, field):
    from lore.beats.build import BeatsAnswer
    from lore.codex.build import CodexAnswer

    cfg = LoreConfig(data_dir=tmp_path)
    actual = "The bronze bell rang at noon."
    source = {"passages": [{"book_id": "first", "chunk_id": "p1", "chapter_seq": 1, "text": actual},
                           {"book_id": "second", "chunk_id": "p2", "chapter_seq": 2,
                            "text": "Everyone went to the garden."}]}
    prior = "They saw a dragon at the garden."
    prompt = "Instruction or example: copy a quote here.\nPrevious generation: " + prior + "\n" + actual
    schema = BeatsAnswer if site == "beats" else CodexAnswer
    tasks.request(cfg, 2, "second", site, prompt, schema, source=source)
    t = tasks.claim(cfg, client_id="one", book_id="second")["task"]
    ids = dict(task_id=t["id"], lease_token=t["lease_token"])
    assert all("text" not in p for p in t["source"]["passages"])
    if site == "beats":
        data = {"beats": [{"text": "The bell rang.", "entities": ["Bell"], "kind": "action"}]}
    else:
        data = {"summary": "The bell rang.", "identity": [], "statements": []}
        data[field].append({"text": "The bell rang."})
        if field == "statements":
            data[field][0]["aspect"] = "identity"
    for invalid in [prior, "copy a quote here", "at noon. Everyone went"]:
        data[field][0]["quote"] = invalid
        with pytest.raises(tasks.TaskError) as error:
            tasks.submit(cfg, **ids, result=data)
        assert error.value.code == "invalid_result"
    data[field][0]["quote"] = actual
    assert tasks.submit(cfg, **ids, result=data)["status"] == "accepted"
    tasks.forget_book(cfg, "first")  # the profile quoted both books in its source pack
    assert tasks.status(cfg)["complete"] == 0


def test_book_filter_lease_replay_and_wake_after_result_commit(tmp_path):
    cfg = LoreConfig(data_dir=tmp_path)
    for job, book in enumerate(("a", "b"), 1):
        tasks.request(cfg, job, book, "adjudicate", "Same person?", None)
    a = tasks.claim(cfg, client_id="same")["task"]
    b = tasks.claim(cfg, client_id="same", book_id="b")["task"]
    assert (a["book_id"], b["book_id"]) == ("a", "b")
    assert tasks.claim(cfg, client_id="same", book_id="b")["task"]["lease_token"] == b["lease_token"]
    wake = []
    ids = dict(task_id=b["id"], lease_token=b["lease_token"])
    with pytest.raises(tasks.TaskError, match="yes or no"):
        tasks.submit(cfg, **ids, result="an unsupported choice")
    def interrupted(job, book):
        raise RuntimeError("simulated transport termination")
    with pytest.raises(RuntimeError, match="termination"):
        tasks.submit(cfg, **ids, result="yes", wake=interrupted)
    assert tasks.submit(cfg, **ids, result="yes", wake=lambda *args: wake.append(args)) == {
        "status": "already_accepted"}
    assert wake == [(2, "b")]
    assert tasks.status(cfg, book_id="a")["leased"] == 1


def test_claim_can_target_the_original_job_for_a_book(tmp_path):
    cfg = LoreConfig(data_dir=tmp_path)
    tasks.request(cfg, 1, "book", "adjudicate", "Original?", None)
    tasks.request(cfg, 2, "book", "adjudicate", "Successor?", None)
    tasks.request(cfg, 3, "other", "adjudicate", "Another book?", None)
    assert tasks.claim(cfg, client_id="same", book_id="book", job_id=3) == {"task": None}
    second = tasks.claim(cfg, client_id="same", book_id="book", job_id=2)["task"]
    first = tasks.claim(cfg, client_id="same", book_id="book", job_id=1)["task"]
    assert (first["prompt"], second["prompt"]) == ("Original?", "Successor?")
    assert first["id"] != second["id"]
