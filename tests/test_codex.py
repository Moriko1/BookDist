"""The codex: store, evidence, verification, the `codex` stage, relink, and a
move that drops and rebuilds entries.

Invented books and names; a fake Gemini client and a fake embedder, a real
(tmp) Kuzu, SQLite and Lance. No network.
"""
import gc
import json
import re
import sqlite3
from pathlib import Path

import pytest

from lore import worlds
from lore.beats.store import Beat, beat_id, relink as relink_beats, save_beats
from lore.codex import build, store
from lore.codex.build import CodexAnswer, CodexEntity, StatementItem
from lore.codex.store import CodexEntry, Statement
from lore.config import LoreConfig
from lore.db.kuzu_store import KuzuStore
from lore.db.lance_store import EMBED_DIM, LanceStore
from lore.db.sqlite import open_db
from lore.ingest.models import Chunk
from lore.inference.gemini import GeminiOutputError, GeminiQuotaError
from lore.orchestrator import jobs
from lore.orchestrator.pipeline import STAGES, StageContext, run_book
from lore.orchestrator.stages import CodexStage

BOOK = "bkaaaa0000000001"
BOOK2 = "bkbbbb0000000002"

C0 = ("Mira Voss walked to the iron gate alone at dawn. She kept the Ledger "
      "under her coat and told no one.")
C1 = ("Tomas waited by the quay and handed the guard a folded note. The guild "
      "men bowed low when Mira passed.")
C2 = ("At the council Mira refused to sign the order, and Tomas followed her "
      "out without a word.")
C3 = ("Years later Mira Voss opened the Ledger again and burned every page of "
      "it in the open square.")

Q0 = "kept the Ledger under her coat and told no one"
Q2 = "Mira refused to sign the order"
Q3 = "burned every page of it in the open square"


def _chunk(book, chapter, seq, text):
    return Chunk(id=f"{book}:{chapter}:{seq}", book_id=book, chapter_seq=chapter,
                 scene_seq=0, seq=seq, text=text)


def _item(aspect, quote, text="Something is established."):
    return StatementItem(aspect=aspect, text=text, quote=quote)


MIRA = CodexEntity(id="e1", name="Mira Voss", kind="Character", aliases=("Mira",))


def _evidence(chunks, labels=None):
    passages = tuple(build.Passage(n=i, chunk_id=c.id, book_id=c.book_id,
                                   chapter_seq=c.chapter_seq, text=c.text)
                     for i, c in enumerate(chunks, start=1))
    return build.Evidence(beats=(), passages=passages,
                          labels=tuple(labels or [f"p{p.n}" for p in passages]))


# --- verification -------------------------------------------------------------


def test_verify_pins_orders_and_drops() -> None:
    ev = _evidence([_chunk(BOOK, 1, 0, C0), _chunk(BOOK, 2, 0, C2),
                    _chunk(BOOK, 3, 0, C3)])
    raw = CodexAnswer(summary="  A woman who\nkeeps a book.  ", statements=[
        _item("change", Q3, "Burns it."),
        _item("role", Q2, "Refuses."),
        _item("nature", Q0, "Secretive."),
        _item("nature", Q0.upper(), "Same quote, same aspect."),   # repeat
        _item("gossip", Q0),                                       # unknown aspect
        _item("nature", "kept the Ledger under her cloak and told no one"),  # not in text
        _item("nature", "told no one"),                            # too short
        _item("nature", Q0, text="  "),                            # empty text
    ])
    entry = build.verify_entry(raw, MIRA, 7, ev, "hash")
    assert [s.aspect for s in entry.statements] == ["nature", "role", "change"]
    assert [s.chunk_id for s in entry.statements] == [
        f"{BOOK}:1:0", f"{BOOK}:2:0", f"{BOOK}:3:0"]
    assert entry.summary == "A woman who keeps a book."
    assert (entry.entity_id, entry.world_id, entry.evidence_hash) == ("e1", 7, "hash")
    assert entry.prompt_hash == build.prompt_hash()


def test_verify_orders_by_story_within_an_aspect_and_caps() -> None:
    ev = _evidence([_chunk(BOOK, 1, 0, C0), _chunk(BOOK, 3, 0, C3)])
    raw = CodexAnswer(summary="", statements=[
        _item("history", Q3, "Late."), _item("history", Q0, "Early.")])
    entry = build.verify_entry(raw, MIRA, 1, ev, "h")
    assert [s.text for s in entry.statements] == ["Early.", "Late."]
    assert entry.summary == "Early."  # no summary given: the first statement


def test_verify_returns_none_when_nothing_survives() -> None:
    ev = _evidence([_chunk(BOOK, 1, 0, C0)])
    raw = CodexAnswer(summary="x", statements=[_item("nature", "not in the text at all here")])
    assert build.verify_entry(raw, MIRA, 1, ev, "h") is None
    assert build.verify_entry(CodexAnswer(summary="x", statements=[]),
                              MIRA, 1, ev, "h") is None


def test_verify_drops_overlong_quotes_and_a_split_quote(monkeypatch) -> None:
    ev = _evidence([_chunk(BOOK, 1, 0, "Mira Voss walked to the iron"),
                    _chunk(BOOK, 1, 1, "gate alone at dawn and left.")])
    raw = CodexAnswer(summary="s", statements=[
        _item("nature", "Mira Voss walked to the iron gate alone at dawn")])
    assert build.verify_entry(raw, MIRA, 1, ev, "h") is None
    monkeypatch.setattr(build, "MAX_QUOTE_WORDS", 3)
    ev = _evidence([_chunk(BOOK, 1, 0, C0)])
    assert build.verify_entry(CodexAnswer(summary="s", statements=[
        _item("nature", Q0)]), MIRA, 1, ev, "h") is None


# --- the prompt and the cache keys ----------------------------------------------


def test_prompt_renders_entity_moments_and_numbered_passages() -> None:
    ev = _evidence([_chunk(BOOK, 1, 0, C0), _chunk(BOOK, 2, 0, C2)], ["Book, chapter 1", "Book, chapter 2"])
    beat = Beat(id="b", book_id=BOOK, chapter_seq=1, chunk_id=f"{BOOK}:1:0",
                entities=("Mira Voss",), kind="action", text="Mira goes to the gate.",
                quote=Q0)
    ev = build.Evidence(beats=(beat,), passages=ev.passages, labels=ev.labels)
    prompt = build.render_prompt(MIRA, ev)
    assert "Mira Voss (Character); also called: Mira" in prompt
    assert "- Mira goes to the gate." in prompt
    assert f"[2] Book, chapter 2\n{C2}" in prompt


def test_evidence_hash_follows_what_the_prompt_shows() -> None:
    ev = _evidence([_chunk(BOOK, 1, 0, C0)])
    base = build.evidence_hash(MIRA, ev)
    assert base == build.evidence_hash(MIRA, ev)
    assert base != build.evidence_hash(MIRA, _evidence([_chunk(BOOK, 1, 0, C0 + " x")]))
    other = CodexEntity(id="e1", name="Mira Voss", kind="Character", aliases=())
    assert base != build.evidence_hash(other, ev)


def test_cache_is_keyed_by_prompt_and_evidence(tmp_path, monkeypatch) -> None:
    path = build.cache_path(tmp_path, "e1", "abc")
    assert path != build.cache_path(tmp_path, "e1", "abd")
    answer = CodexAnswer(summary="s", statements=[_item("nature", Q0)])
    assert build.read_cached(path, "abc") is None
    build.write_cached(path, "abc", answer)
    assert build.read_cached(path, "abc") == answer
    assert build.read_cached(path, "other") is None
    monkeypatch.setattr(build, "CODEX_PROMPT", build.CODEX_PROMPT + "\n- Be brief.")
    assert build.read_cached(path, "abc") is None
    path.write_text("not json")
    assert build.read_cached(path, "abc") is None


def test_prompt_names_no_book_character_or_genre() -> None:
    banned = (r"\b(holmes|watson|sherlock|small|hope|drebber|stangerson|sholto|ferrier|"
              r"tonga|morstan|lestrade|baker street|mormon|agra|crime|crimes|murder|"
              r"villain|villains|detective|treasure|darcy|bennet|wizard|dragon|magic|"
              r"kingdom|elf|elves|quest|sword)\b")
    assert not re.findall(banned, build.CODEX_PROMPT.lower())


# --- the store -------------------------------------------------------------------


def _conn(tmp_path: Path) -> sqlite3.Connection:
    return open_db(tmp_path / "lore.db")


def _entry(entity_id="e1", world=1, name="Mira Voss", texts=("One.", "Two.")) -> CodexEntry:
    return CodexEntry(
        entity_id=entity_id, world_id=world, name=name, kind="Character",
        summary="A woman.", prompt_hash="p", evidence_hash="v",
        statements=tuple(Statement(aspect="nature" if i == 0 else "role", text=t,
                                   quote=f"quote number {i} here ok",
                                   chunk_id=f"{BOOK}:1:{i}")
                         for i, t in enumerate(texts)))


def test_store_round_trip_and_replace(tmp_path) -> None:
    conn = _conn(tmp_path)
    ids = store.save_entry(conn, _entry())
    assert ids == [store.statement_id("e1", 0, "One."), store.statement_id("e1", 1, "Two.")]
    got = store.entries_for(conn, ["e1", "nope", "e1"])
    assert len(got) == 1 and got[0].summary == "A woman."
    assert [(s.aspect, s.text, s.position, s.id) for s in got[0].statements] == [
        ("nature", "One.", 0, ids[0]), ("role", "Two.", 1, ids[1])]
    assert store.summary_for(conn, "e1").prompt_hash == "p"
    assert store.statement_ids(conn, ["e1"]) == sorted(ids)
    # saving again replaces, never duplicates
    store.save_entry(conn, _entry(texts=("Only.",)))
    assert [s.text for s in store.entries_for(conn, ["e1"])[0].statements] == ["Only."]
    assert conn.execute("SELECT COUNT(*) FROM codex_entries").fetchone()[0] == 1


def test_store_world_queries_and_delete(tmp_path) -> None:
    conn = _conn(tmp_path)
    store.save_entry(conn, _entry("e1", 1, "Mira"))
    store.save_entry(conn, _entry("e2", 1, "Ash"))
    store.save_entry(conn, _entry("e3", 2, "Zed"))
    assert [s.name for s in store.summaries_for_world(conn, 1)] == ["Ash", "Mira"]
    assert store.count(conn, 1) == 2 and store.count(conn, 3) == 0
    assert store.world_ids_with_codex(conn) == [1, 2]
    assert store.with_entries(conn, ["e1", "e3", "zz"]) == ["e1", "e3"]
    gone = store.delete_entities(conn, ["e1", "e2"])
    assert len(gone) == 4
    assert store.entries_for(conn, ["e1", "e2"]) == []
    assert [s.name for s in store.entries_for(conn, ["e3"])] == ["Zed"]
    assert store.delete_entities(conn, ["e1"]) == []  # safe to repeat


def test_lance_codex_table(tmp_path) -> None:
    lance = LanceStore(tmp_path / "lance")
    assert "codex" in lance.table_names()
    v = [0.5] * EMBED_DIM
    lance.upsert_codex([{"id": "a", "vector": v}, {"id": "b", "vector": v}])
    lance.upsert_codex([{"id": "a", "vector": v}])
    assert lance.count("codex") == 2
    assert {r["id"] for r in lance.search_codex(v, ["a", "zz"], 5)} == {"a"}
    assert lance.search_codex(v, [], 5) == []
    lance.delete_codex(["a"])
    assert lance.count("codex") == 1
    lance.delete_codex([])


class _Graph:
    def __init__(self, k):
        self._k = k

    def execute(self, cypher, params=None):
        return self._k.execute(cypher, params)

    def close(self):
        pass


def test_relink_follows_merges_and_drops_gone_entities(tmp_path) -> None:
    conn = _conn(tmp_path)
    k = KuzuStore(tmp_path / "kuzu")
    for i, n in [("e1", "Mira"), ("e2", "Mira Voss"), ("e3", "Tomas"), ("e4", "Ash")]:
        k.execute("CREATE (:Entity {id:$i, name:$n, kind:'Character', aliases:[], books:['b']})",
                  {"i": i, "n": n})
    k.execute("MATCH (a:Entity {id:'e1'}), (c:Entity {id:'e2'}) CREATE (a)-[:ALIAS_OF]->(c)")
    k.execute("MATCH (a:Entity {id:'e4'}), (c:Entity {id:'e3'}) CREATE (a)-[:ALIAS_OF]->(c)")
    store.save_entry(conn, _entry("e1", 1, "Mira"))      # a stub: moves to e2
    store.save_entry(conn, _entry("e3", 1, "Tomas"))
    store.save_entry(conn, _entry("e4", 1, "Ash"))       # stub of e3, which has one: dropped
    store.save_entry(conn, _entry("e9", 1, "Gone"))      # no such entity: dropped
    store.save_entry(conn, _entry("e2", 1, "Keep"))      # untouched ... but e1 collides
    dropped: list[str] = []

    class Lance:
        def delete_codex(self, ids):
            dropped.extend(ids)

    changed = store.relink(conn, k, Lance())
    # e1 -> e2 collides with e2's own entry, so e1 is dropped as well
    assert store.with_entries(conn, ["e1", "e2", "e3", "e4", "e9"]) == ["e2", "e3"]
    assert changed == 3 and len(dropped) == 6
    # a plain move: the stub's entry goes to the entity it became
    store.delete_entities(conn, ["e2"])
    store.save_entry(conn, _entry("e1", 1, "Mira"))
    assert store.relink(conn, k) == 1
    assert store.with_entries(conn, ["e1", "e2"]) == ["e2"]
    assert store.relink(conn, k) == 0
    k.close()


# --- selection and evidence --------------------------------------------------------


def _graph(path: Path) -> KuzuStore:
    k = KuzuStore(path)
    kinds = {"e1": ("Mira Voss", "Character"), "e2": ("Tomas", "Character"),
             "e3": ("the Ledger", "Object"), "e4": ("the Quay", "Place"),
             "e5": ("Honour", "Concept"), "e6": ("the Guild", "Faction"),
             "e7": ("Brannoch", "Book")}
    for eid, (name, kind) in kinds.items():
        k.execute("CREATE (:Entity {id:$i, name:$n, kind:$k, aliases:$a, books:[$b]})",
                  {"i": eid, "n": name, "k": kind,
                   "a": ["Mira"] if eid == "e1" else [], "b": BOOK})
    mentions = {f"{BOOK}:1:0": ["e1", "e3", "e4", "e5", "e7"],
                f"{BOOK}:1:1": ["e1", "e2", "e4", "e6"],
                f"{BOOK}:2:0": ["e1", "e2", "e6", "e3"],
                f"{BOOK}:3:0": ["e1", "e3", "e4"]}
    for cid in mentions:
        k.execute("CREATE (:Chunk {id:$i, book_id:$b, chapter_seq:$c})",
                  {"i": cid, "b": BOOK, "c": int(cid.split(":")[1])})
    for cid, ids in mentions.items():
        for eid in ids:
            k.execute("MATCH (c:Chunk {id:$c}), (e:Entity {id:$e}) CREATE (c)-[:MENTIONS]->(e)",
                      {"c": cid, "e": eid})
    return k


def test_significant_entities_by_kind_threshold_and_cap(tmp_path) -> None:
    k = _graph(tmp_path / "g")
    got = build.significant_entities(k, [BOOK], 10, min_chunks=2)
    # Book is not a codex kind; ranked by chunks mentioning, then name
    assert [(e.name, e.mentions) for e in got] == [
        ("Mira Voss", 4), ("the Ledger", 3), ("the Quay", 3), ("Tomas", 2),
        ("the Guild", 2)]
    assert got[0].aliases == ("Mira",)
    assert [e.name for e in build.significant_entities(k, [BOOK], 2, min_chunks=2)] == [
        "Mira Voss", "the Ledger"]
    assert [e.name for e in build.significant_entities(k, [BOOK], 10, min_chunks=4)] == [
        "Mira Voss"]
    assert build.significant_entities(k, ["other"], 10, min_chunks=1) == []
    assert build.significant_entities(k, [], 10) == []
    assert build.significant_entities(k, [BOOK], 0) == []
    assert build.MIN_MENTION_CHUNKS >= 2 and build.CODEX_MAX_PER_BOOK == 150
    k.close()


# --- the stage --------------------------------------------------------------------


class _Client:
    """Answers by a marker found in the prompt; the Nth call in `fail_on` hits
    the quota, in `bad_on` returns unusable output."""

    def __init__(self, answers, fail_on=(), bad_on=()):
        self.answers = answers
        self.fail_on, self.bad_on = set(fail_on), set(bad_on)
        self.calls = 0
        self.prompts: list[str] = []
        self.closed = False

    async def generate_json(self, prompt, schema, **kw):
        self.calls += 1
        self.prompts.append(prompt)
        if self.calls in self.fail_on:
            raise GeminiQuotaError("HTTP 429")
        if self.calls in self.bad_on:
            raise GeminiOutputError("not json", "")
        for marker, answer in self.answers.items():
            if f"Subject: {marker}" in prompt:
                return answer
        return CodexAnswer(summary="", statements=[])

    async def aclose(self):
        self.closed = True


def _embed_factory(log):
    def factory(config):
        async def embed(texts):
            log.extend(texts)
            return [[0.5] * EMBED_DIM for _ in texts]

        async def aclose():
            pass
        return embed, aclose
    return factory


ANSWERS = {
    "Mira Voss": CodexAnswer(summary="A keeper of the Ledger.", statements=[
        _item("nature", Q0, "She keeps the Ledger."),
        _item("role", Q2, "She refuses to sign."),
        _item("change", Q3, "She burns the Ledger.")]),
    "the Ledger": CodexAnswer(summary="A book.", statements=[
        _item("history", Q3, "It is burned.")]),
}


@pytest.fixture
def env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LORE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(build, "MIN_MENTION_CHUNKS", 3)
    config = LoreConfig.load()
    config.ensure_dirs()
    conn = open_db(config.sqlite_path)
    world = worlds.create_world(conn, "Ash World")
    with conn:
        conn.execute("INSERT INTO books (id, title, file_path, world_id) VALUES (?,?,?,?)",
                     (BOOK, "The Ledger Road", "x", world))
        for ch, seq, text in [(1, 0, C0), (1, 1, C1), (2, 0, C2), (3, 0, C3)]:
            conn.execute(
                "INSERT INTO chunks (id, book_id, chapter_seq, scene_seq, seq, text)"
                " VALUES (?,?,?,0,?,?)", (f"{BOOK}:{ch}:{seq}", BOOK, ch, seq, text))
    k = _graph(config.kuzu_dir / "graph")
    k.close()
    del k
    gc.collect()
    yield config, conn, tmp_path, world
    conn.close()


def _stage(env, client, embeds=None, lance=None, **kw):
    config, conn, tmp_path, _w = env
    lance = lance if lance is not None else LanceStore(tmp_path / "lance")
    return CodexStage(
        client_factory=lambda cfg: client,
        embed_factory=_embed_factory(embeds if embeds is not None else []),
        kuzu_factory=lambda cfg: KuzuStore(config.kuzu_dir / "graph", read_only=True),
        lance_factory=lambda cfg: lance, **kw), lance


def test_the_stage_follows_beats_in_the_pipeline() -> None:
    assert STAGES.index("codex") == STAGES.index("beats") + 1 < STAGES.index("ready")
    assert CodexStage.name == "codex"


def test_stage_builds_caches_and_saves(env) -> None:
    config, conn, tmp_path, world = env
    client = _Client(ANSWERS)
    embeds: list[str] = []
    stage, lance = _stage(env, client, embeds)
    # Mira (4 chunks), the Ledger (3), the Quay (3): Tomas and the Guild fall below 3
    assert stage.total(StageContext(conn, config, BOOK)) == 3
    job = run_book(conn, config, BOOK, [stage])
    assert job.state == jobs.DONE
    assert client.calls == 3 and client.closed
    mira = store.entries_for(conn, ["e1"])[0]
    assert (mira.world_id, mira.name, mira.summary) == (world, "Mira Voss", "A keeper of the Ledger.")
    assert [s.aspect for s in mira.statements] == ["nature", "role", "change"]
    assert [s.chunk_id for s in mira.statements] == [f"{BOOK}:1:0", f"{BOOK}:2:0", f"{BOOK}:3:0"]
    assert store.entries_for(conn, ["e3"])[0].statements[0].quote == Q3
    assert store.with_entries(conn, ["e4"]) == []     # the Quay: an empty answer
    assert lance.count("codex") == 4 and len(embeds) == 4
    assert "Mira Voss (nature): She keeps the Ledger." in embeds
    assert len(list(config.codex_dir.iterdir())) == 3
    # the prompt carries the entity, its aliases and passages in story order
    p = client.prompts[0]
    assert "Subject: Mira Voss (Character); also called: Mira" in p
    assert p.index(C0) < p.index(C2) < p.index(C3)


def test_a_finished_stage_asks_nothing_and_builds_nothing(env) -> None:
    config, conn, tmp_path, _w = env
    stage, lance = _stage(env, _Client(ANSWERS))
    run_book(conn, config, BOOK, [stage])

    def boom(cfg):
        raise AssertionError("nothing may be built")

    stage2 = CodexStage(client_factory=boom, embed_factory=boom,
                        kuzu_factory=lambda cfg: KuzuStore(config.kuzu_dir / "graph", read_only=True),
                        lance_factory=boom)
    assert run_book(conn, config, BOOK, [stage2]).state == jobs.DONE


def test_quota_stop_keeps_cache_and_resume_requests_only_the_rest(env) -> None:
    config, conn, tmp_path, _w = env
    first = _Client(ANSWERS, fail_on={2})
    stage, lance = _stage(env, first)
    job = run_book(conn, config, BOOK, [stage])
    assert job.state == jobs.WAITING_QUOTA and job.stage == "codex"
    assert job.done_items == 1 and job.total_items == 3
    assert first.calls == 2 and first.closed
    assert len(list(config.codex_dir.iterdir())) == 1
    assert store.with_entries(conn, ["e1", "e3"]) == ["e1"]

    second = _Client(ANSWERS)
    stage2, _ = _stage(env, second, lance=lance)
    job = run_book(conn, config, BOOK, [stage2], force=True)
    assert job.state == jobs.DONE
    assert second.calls == 2, "the entity already answered is not requested again"
    assert not any("Subject: Mira Voss" in p for p in second.prompts)
    assert store.with_entries(conn, ["e1", "e3"]) == ["e1", "e3"]
    assert lance.count("codex") == 4


def test_cached_answer_is_saved_without_a_request(env) -> None:
    """A run killed after a request, before the save, redoes only the save."""
    config, conn, tmp_path, _w = env
    stage, lance = _stage(env, _Client(ANSWERS))
    run_book(conn, config, BOOK, [stage])
    store.delete_entities(conn, ["e1"])
    lance.delete_codex(sorted(r["id"] for r in lance._db.open_table("codex").to_arrow().to_pylist()))
    client = _Client(ANSWERS)
    stage2, _ = _stage(env, client, lance=lance)
    assert run_book(conn, config, BOOK, [stage2]).state == jobs.DONE
    assert client.calls == 0
    assert store.with_entries(conn, ["e1"]) == ["e1"]
    assert lance.count("codex") == 3


def test_changed_prompt_or_evidence_rebuilds_only_what_changed(env, monkeypatch) -> None:
    config, conn, tmp_path, _w = env
    stage, lance = _stage(env, _Client(ANSWERS))
    run_book(conn, config, BOOK, [stage])
    # new text in one chunk the Ledger and Mira share changes both; the Quay too
    with conn:
        conn.execute("UPDATE chunks SET text = text || ' It rained.' WHERE id = ?",
                     (f"{BOOK}:3:0",))
    client = _Client(ANSWERS)
    stage2, _ = _stage(env, client, lance=lance)
    run_book(conn, config, BOOK, [stage2])
    assert client.calls == 3
    monkeypatch.setattr(build, "CODEX_PROMPT", build.CODEX_PROMPT + "\n- Be brief.")
    client = _Client(ANSWERS)
    stage3, _ = _stage(env, client, lance=lance)
    run_book(conn, config, BOOK, [stage3])
    assert client.calls == 3


def test_a_rebuild_replaces_old_statements_everywhere(env) -> None:
    config, conn, tmp_path, _w = env
    stage, lance = _stage(env, _Client(ANSWERS))
    run_book(conn, config, BOOK, [stage])
    with conn:
        conn.execute("UPDATE chunks SET text = text || ' It rained.' WHERE id = ?",
                     (f"{BOOK}:3:0",))
    fewer = {"Mira Voss": CodexAnswer(summary="A keeper.", statements=[_item("nature", Q0, "Kept.")])}
    stage2, _ = _stage(env, _Client(fewer), lance=lance)
    run_book(conn, config, BOOK, [stage2])
    assert [s.text for s in store.entries_for(conn, ["e1"])[0].statements] == ["Kept."]
    assert store.with_entries(conn, ["e3"]) == []  # now an empty answer: entry dropped
    assert lance.count("codex") == 1


def test_stage_indexes_revived_alias_under_its_allocated_id(env) -> None:
    config, conn, _tmp_path, world = env
    original, = store.save_entry(
        conn, _entry("e1", world, "Earlier name", ["She keeps the Ledger."]))
    graph = KuzuStore(config.kuzu_dir / "graph")
    try:
        graph.execute("MATCH (a:Entity {id:'e1'}), (b:Entity {id:'e2'}) "
                      "CREATE (a)-[:ALIAS_OF]->(b)")
        assert store.relink(conn, graph) == 1
        graph.execute("MATCH (:Entity {id:'e1'})-[r:ALIAS_OF]->(:Entity {id:'e2'}) DELETE r")
    finally:
        graph.close()

    stage, lance = _stage(env, _Client(ANSWERS))
    moved_vector = [0.25] * EMBED_DIM
    lance.upsert_codex([{"id": original, "vector": moved_vector}])
    assert run_book(conn, config, BOOK, [stage]).state == jobs.DONE
    revived = store.entries_for(conn, ["e1"])[0].statements[0]
    assert revived.text == "She keeps the Ledger." and revived.id != original
    assert store.statement_ids(conn, ["e2"]) == [original]
    rows = {r["id"]: r["vector"] for r in lance._db.open_table("codex").to_arrow().to_pylist()}
    assert rows[original] == moved_vector
    assert rows[revived.id] == [0.5] * EMBED_DIM
    assert set(rows) == set(store.statement_ids(conn, ["e1", "e2", "e3"]))

    # A cache-only rebuild reuses the same fallback without touching the survivor.
    with conn:
        conn.execute("UPDATE codex_summaries SET prompt_hash='' WHERE entity_id='e1'")
    cached = _Client({})
    stage, _ = _stage(env, cached, lance=lance)
    assert run_book(conn, config, BOOK, [stage]).state == jobs.DONE
    assert cached.calls == 0
    assert store.entries_for(conn, ["e1"])[0].statements[0].id == revived.id
    assert {r["id"]: r["vector"] for r in lance._db.open_table("codex").to_arrow().to_pylist()} == rows


@pytest.mark.parametrize("fault", ["wrong_dimension", "sqlite_commit"])
def test_failed_vector_replacement_resumes_from_durable_cache(env, fault) -> None:
    config, conn, tmp_path, _world = env
    stage, lance = _stage(env, _Client(ANSWERS))
    assert run_book(conn, config, BOOK, [stage]).state == jobs.DONE
    old = store.entries_for(conn, ["e1"])[0]
    cache = build.cache_path(config.codex_dir, "e1", old.evidence_hash)
    build.write_cached(cache, old.evidence_hash, CodexAnswer(
        summary="A changed profile.", statements=[ANSWERS["Mira Voss"].statements[0],
                                                   _item("change", Q3, "A new statement.")]))
    with conn:
        conn.execute("UPDATE codex_summaries SET prompt_hash='stale' WHERE entity_id='e1'")

    def snapshot():
        table = lance._db.open_table("codex")
        return table.version, {r["id"]: r["vector"] for r in table.to_arrow().to_pylist()}

    before = snapshot()
    client = _Client({})
    stage, _ = _stage(env, client, lance=lance)
    if fault == "wrong_dimension":
        async def embed(texts):
            assert len(texts) == 2
            return [[0.75] * EMBED_DIM, [0.75]]

        async def close():
            pass

        stage._embed_factory = lambda config: (embed, close)
    else:
        # All statements and the Lance merge succeed. SQLite itself rejects COMMIT.
        conn.executescript("""
            CREATE TEMP TABLE parent (id INTEGER PRIMARY KEY);
            CREATE TEMP TABLE child (id INTEGER REFERENCES parent(id) DEFERRABLE INITIALLY DEFERRED);
            CREATE TEMP TRIGGER reject_profile AFTER INSERT ON main.codex_summaries
                WHEN NEW.entity_id = 'e1' BEGIN INSERT INTO child VALUES (1); END;
        """)
    assert run_book(conn, config, BOOK, [stage]).state == jobs.FAILED
    assert store.entries_for(conn, ["e1"])[0].statements == old.statements
    assert store.summary_for(conn, "e1").prompt_hash == "stale"
    if fault == "wrong_dimension":
        assert snapshot() == before
    else:
        assert snapshot()[0] == before[0] + 1
        # This connection owns the temporary failure trigger. A fresh connection
        # below also demonstrates recovery from persistent SQL/cache/Lance data.
    assert client.calls == 0

    reopened = open_db(config.sqlite_path)
    try:
        clean_env = (config, reopened, tmp_path, _world)
        restarted, persisted_lance = _stage(clean_env, client)
        assert run_book(reopened, config, BOOK, [restarted]).state == jobs.DONE
        statements = store.entries_for(reopened, ["e1"])[0].statements
        assert [s.text for s in statements] == ["She keeps the Ledger.", "A new statement."]
        assert statements[0].id == old.statements[0].id
        table = persisted_lance._db.open_table("codex")
        rows = {r["id"]: r["vector"] for r in table.to_arrow().to_pylist()}
        assert set(rows) == set(store.statement_ids(reopened, ["e1", "e3"]))
        for sid in store.statement_ids(reopened, ["e3"]):
            assert rows[sid] == before[1][sid]
        assert client.calls == 0
    finally:
        reopened.close()


def test_disabled_stage_is_a_no_op(env) -> None:
    config, conn, tmp_path, _w = env
    config = config.model_copy(update={
        "codex": config.codex.model_copy(update={"enabled": False})})
    client = _Client(ANSWERS)
    stage, _lance = _stage(env, client)
    assert run_book(conn, config, BOOK, [stage]).state == jobs.DONE
    assert client.calls == 0 and store.count(conn, 1) == 0
    assert not config.codex_dir.exists()


def test_the_codex_switch_defaults_on_and_reads_from_toml(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert LoreConfig.load().codex.enabled is True
    (tmp_path / "lore.toml").write_text("[lore.codex]\nenabled = false\n")
    assert LoreConfig.load().codex.enabled is False


def test_stage_stops_at_the_answer_reserve_before_any_request(env) -> None:
    config, conn, _t, _w = env
    config = config.model_copy(update={
        "processing": config.processing.model_copy(update={"answer_reserve": 10**9})})
    client = _Client(ANSWERS)
    stage, _lance = _stage(env, client)
    job = run_book(conn, config, BOOK, [stage])
    assert job.state == jobs.WAITING_QUOTA and client.calls == 0


def test_an_unusable_answer_skips_the_entity_without_caching(env) -> None:
    config, conn, _t, _w = env
    client = _Client(ANSWERS, bad_on={1})
    stage, _lance = _stage(env, client)
    assert run_book(conn, config, BOOK, [stage]).state == jobs.DONE
    assert len(list(config.codex_dir.glob("*.json"))) == 2  # no answer cached for it (only a count of tries)
    assert "Mira Voss" in "".join(stage.skipped)


class _Stubborn(_Client):
    """Never gives usable output for the subjects in `bad_for`."""

    def __init__(self, answers, bad_for=()):
        super().__init__(answers)
        self.bad_for = tuple(bad_for)

    async def generate_json(self, prompt, schema, **kw):
        if any(f"Subject: {m}" in prompt for m in self.bad_for):
            self.calls += 1
            self.prompts.append(prompt)
            raise GeminiOutputError("not json", "")
        return await super().generate_json(prompt, schema, **kw)


def _asked(client, name):
    return sum(f"Subject: {name}" in p for p in client.prompts)


def test_an_entity_that_keeps_failing_is_cached_as_failed_after_two_attempts(env, monkeypatch) -> None:
    config, conn, _t, _w = env
    first = _Stubborn(ANSWERS, bad_for=["Mira Voss"])
    stage, _ = _stage(env, first)
    run_book(conn, config, BOOK, [stage], force=True)
    assert _asked(first, "Mira Voss") == 1 and "Mira Voss" in "".join(stage.skipped)
    second = _Stubborn(ANSWERS, bad_for=["Mira Voss"])
    stage2, _ = _stage(env, second)
    run_book(conn, config, BOOK, [stage2], force=True)
    assert _asked(second, "Mira Voss") == 1  # the second and last try
    marked = [json.loads(f.read_text()) for f in config.codex_dir.glob("*.json")
              if json.loads(f.read_text()).get("failed")]
    assert len(marked) == 1 and marked[0]["answer"] == {"summary": "", "identity": [], "statements": []}
    # From now on a Continue does not ask again, and the entity is counted done.
    third = _Stubborn(ANSWERS, bad_for=["Mira Voss"])
    stage3, _ = _stage(env, third)
    job = run_book(conn, config, BOOK, [stage3], force=True)
    assert third.calls == 0 and job.done_items == job.total_items
    assert store.with_entries(conn, ["e1"]) == []
    # A new prompt invalidates the marker.
    monkeypatch.setattr(build, "CODEX_PROMPT", build.CODEX_PROMPT + "\n- Be brief.")
    fourth = _Stubborn(ANSWERS, bad_for=["Mira Voss"])
    stage4, _ = _stage(env, fourth)
    run_book(conn, config, BOOK, [stage4], force=True)
    assert _asked(fourth, "Mira Voss") == 1


def test_a_success_after_a_failed_attempt_is_cached_normally(env) -> None:
    config, conn, _t, _w = env
    run_book(conn, config, BOOK, [_stage(env, _Client(ANSWERS, bad_on={1}))[0]], force=True)
    again = _Client(ANSWERS)
    run_book(conn, config, BOOK, [_stage(env, again)[0]], force=True)
    assert _asked(again, "Mira Voss") == 1
    assert store.with_entries(conn, ["e1"]) == ["e1"]
    assert not any(json.loads(f.read_text()).get("failed") for f in config.codex_dir.glob("*.json"))


def test_a_book_with_no_graph_has_nothing_to_do(env) -> None:
    config, conn, _t, _w = env
    client = _Client(ANSWERS)
    stage = CodexStage(client_factory=lambda cfg: client,
                       embed_factory=_embed_factory([]),
                       kuzu_factory=lambda cfg: None, lance_factory=lambda cfg: None)
    assert run_book(conn, config, BOOK, [stage]).state == jobs.DONE
    assert client.calls == 0


def test_evidence_stays_inside_the_world(env) -> None:
    """Another world's chunks mentioning the same entity are never shown."""
    config, conn, tmp_path, world = env
    other = worlds.create_world(conn, "Other World")
    with conn:
        conn.execute("INSERT INTO books (id, title, file_path, world_id) VALUES (?,?,?,?)",
                     (BOOK2, "Elsewhere", "x", other))
        conn.execute("INSERT INTO chunks (id, book_id, chapter_seq, scene_seq, seq, text)"
                     " VALUES (?,?,1,0,0,?)", (f"{BOOK2}:1:0", BOOK2, "A stranger kept a secret."))
    k = KuzuStore(config.kuzu_dir / "graph")
    k.execute("CREATE (:Chunk {id:$i, book_id:$b, chapter_seq:1})", {"i": f"{BOOK2}:1:0", "b": BOOK2})
    k.execute("MATCH (c:Chunk {id:$c}), (e:Entity {id:'e1'}) CREATE (c)-[:MENTIONS]->(e)",
              {"c": f"{BOOK2}:1:0"})
    k.close()
    del k
    gc.collect()
    client = _Client(ANSWERS)
    stage, _ = _stage(env, client)
    run_book(conn, config, BOOK, [stage])
    assert all("A stranger kept a secret" not in p for p in client.prompts)


def test_evidence_pack_uses_beats_first_and_caps_them(env, monkeypatch) -> None:
    config, conn, tmp_path, _w = env
    beats = [Beat(id=beat_id(BOOK, ch, ("Mira Voss",), f"q{i}"), book_id=BOOK,
                  chapter_seq=ch, chunk_id=cid, entities=("Mira Voss",), kind="action",
                  text=f"moment {i}", quote=f"q{i}")
             for i, (ch, cid) in enumerate([(1, f"{BOOK}:1:0"), (1, f"{BOOK}:1:1"),
                                            (2, f"{BOOK}:2:0"), (3, f"{BOOK}:3:0")])]
    for b in beats:
        save_beats(conn, BOOK, b.chapter_seq, 0, [b]) if b.chunk_id != f"{BOOK}:1:1" else None
    save_beats(conn, BOOK, 1, 0, [beats[0], beats[1]])
    k = KuzuStore(config.kuzu_dir / "graph", read_only=True)
    relink_beats(conn, k)
    ev = build.evidence_pack(conn, k, MIRA, [BOOK], None)
    assert [b.text for b in ev.beats] == ["moment 0", "moment 1", "moment 2", "moment 3"]
    assert [p.chunk_id for p in ev.passages] == [
        f"{BOOK}:1:0", f"{BOOK}:1:1", f"{BOOK}:2:0", f"{BOOK}:3:0"]
    assert [p.n for p in ev.passages] == [1, 2, 3, 4]
    monkeypatch.setattr(build, "MAX_BEATS", 2)
    monkeypatch.setattr(build, "MAX_PASSAGES", 3)
    ev = build.evidence_pack(conn, k, MIRA, [BOOK], None)
    assert [b.text for b in ev.beats] == ["moment 0", "moment 3"]  # earliest and latest
    assert len(ev.passages) == 3 and ev.passages[0].chunk_id == f"{BOOK}:1:0"
    # nothing mentions an entity of no chunk: no passages
    ghost = CodexEntity(id="nobody", name="Nobody", kind="Character")
    assert build.evidence_pack(conn, k, ghost, [BOOK], None).passages == ()
    k.close()


# --- identity, earliest anchors and the centrality cap ---------------------------


def test_identity_is_required_by_the_prompt_and_the_schema() -> None:
    schema = CodexAnswer.model_json_schema()
    assert "identity" in schema["required"]
    assert "identity" in store.ASPECTS and store.ASPECTS[0] == "identity"
    assert store.DISPLAY_ORDER[0] == "identity"
    assert set(store.DISPLAY_ORDER) == set(store.ASPECTS)
    prompt = build.render_prompt(MIRA, _evidence([_chunk(BOOK, 1, 0, C0)]))
    assert '"identity" has 1 or 2 items' in prompt and "never none" in prompt
    assert "quote the EARLIEST" in prompt


def test_identity_statements_go_first_and_are_capped() -> None:
    ev = _evidence([_chunk(BOOK, 1, 0, C0), _chunk(BOOK, 2, 0, C2),
                    _chunk(BOOK, 3, 0, C3)])
    raw = CodexAnswer(summary="s", identity=[
        build.IdentityItem(text="She is the keeper of the Ledger.", quote=Q0)],
        statements=[_item("nature", Q2, "Firm."), _item("role", Q3, "Burns it.")])
    entry = build.verify_entry(raw, MIRA, 1, ev, "h")
    assert [s.aspect for s in entry.statements] == ["identity", "nature", "role"]
    assert entry.statements[0].text == "She is the keeper of the Ledger."
    # an identity line given among the statements counts too; at most MAX_IDENTITY.
    # The model's identity items come first: being earliest never picks the fact
    # (spec 2026-11-04), it only orders the lines kept.
    raw = CodexAnswer(summary="s", identity=[
        build.IdentityItem(text="Late.", quote=Q3), build.IdentityItem(text="Mid.", quote=Q2)],
        statements=[_item("identity", Q0, "Early.")])
    entry = build.verify_entry(raw, MIRA, 1, ev, "h")
    assert build.MAX_IDENTITY == 2
    assert [s.text for s in entry.statements] == ["Mid.", "Late."]
    # with one identity item, a statement filed under identity fills the second slot
    raw = CodexAnswer(summary="s", identity=[build.IdentityItem(text="Late.", quote=Q3)],
                      statements=[_item("identity", Q0, "Early.")])
    entry = build.verify_entry(raw, MIRA, 1, ev, "h")
    assert [s.text for s in entry.statements] == ["Early.", "Late."]


def test_a_quote_found_twice_is_pinned_to_the_earliest_passage() -> None:
    late = C3 + " She " + Q0 + "."
    ev = _evidence([_chunk(BOOK, 1, 0, C0), _chunk(BOOK, 3, 0, late)])
    raw = CodexAnswer(summary="s", identity=[build.IdentityItem(text="Keeper.", quote=Q0)],
                      statements=[])
    entry = build.verify_entry(raw, MIRA, 1, ev, "h")
    assert entry.statements[0].chunk_id == f"{BOOK}:1:0"


def test_the_statement_cap_scales_with_centrality() -> None:
    minor, mid, lead = (build.statement_cap(b, m) for b, m in [(0, 4), (15, 30), (184, 900)])
    assert build.MIN_STATEMENTS <= minor < mid < lead <= build.MAX_STATEMENTS
    assert minor <= 10 and lead >= 3 * minor  # a protagonist gets substantially more
    assert build.statement_cap(10_000, 10_000) == build.MAX_STATEMENTS
    assert build.passage_cap(minor) == build.MAX_PASSAGES
    assert build.MAX_PASSAGES < build.passage_cap(lead) <= build.MAX_PASSAGES_CENTRAL
    # the prompt asks for the entity's own cap, and verification holds to it
    ev = _evidence([_chunk(BOOK, 1, 0, C0), _chunk(BOOK, 2, 0, C2), _chunk(BOOK, 3, 0, C3)])
    ev = build.Evidence(beats=(), passages=ev.passages, labels=ev.labels, cap=2)
    assert "up to 2 items" in build.render_prompt(MIRA, ev)
    raw = CodexAnswer(summary="s", identity=[build.IdentityItem(text="Keeper.", quote=Q0)],
                      statements=[_item("nature", Q0), _item("role", Q2), _item("change", Q3)])
    entry = build.verify_entry(raw, MIRA, 1, ev, "h")
    assert [s.aspect for s in entry.statements] == ["identity", "nature", "role"]
    # the cap is part of what the prompt shows, so of the evidence hash
    wider = build.Evidence(beats=(), passages=ev.passages, labels=ev.labels, cap=3)
    assert build.evidence_hash(MIRA, ev) != build.evidence_hash(MIRA, wider)


def test_the_evidence_pack_keeps_the_earliest_mentions_and_sets_the_cap(env, monkeypatch) -> None:
    config, conn, tmp_path, _w = env
    beat = Beat(id=beat_id(BOOK, 3, ("Mira Voss",), "q"), book_id=BOOK, chapter_seq=3,
                chunk_id=f"{BOOK}:3:0", entities=("Mira Voss",), kind="action",
                text="late moment", quote="q")
    save_beats(conn, BOOK, 3, 0, [beat])
    k = KuzuStore(config.kuzu_dir / "graph", read_only=True)
    relink_beats(conn, k)
    monkeypatch.setattr(build, "MAX_PASSAGES", 2)
    monkeypatch.setattr(build, "MAX_PASSAGES_CENTRAL", 2)
    monkeypatch.setattr(build, "EARLY_PER_BOOK", 1)
    ev = build.evidence_pack(conn, k, MIRA, [BOOK], None)
    # the first passage naming her is kept even though a beat and heavier
    # mentions would otherwise fill the pack
    assert [p.chunk_id for p in ev.passages] == [f"{BOOK}:1:0", f"{BOOK}:3:0"]
    assert ev.cap == build.statement_cap(1, 4)  # one beat, four chunks naming her
    k.close()


def test_the_prompt_hash_changed_with_identity() -> None:
    # The cached answers and saved entries of the previous prompt go stale.
    assert build.prompt_hash() != "b835b25be00c5af7"  # the hash before identity
    assert "identity" in build.CODEX_PROMPT


def test_identity_is_what_the_story_establishes_not_a_first_impression() -> None:
    """Spec 2026-11-04: a corrected first impression is not identity; earliest
    only picks the passage among those establishing the same settled fact; two
    items when the text supports two distinct facts."""
    prompt = build.render_prompt(MIRA, _evidence([_chunk(BOOK, 1, 0, C0)]))
    flat = " ".join(prompt.split())
    assert "what the story ESTABLISHES the subject to be" in flat
    assert "settled occupation, rank, status or role" in flat
    assert ("A first impression, a guess, a disguise or a mistaken belief that a later passage"
            " corrects is not identity") in flat
    assert "Among the passages that establish the same settled fact, quote the EARLIEST" in flat
    assert "decides only which passage to quote, never which fact is the identity" in flat
    assert "Give 2 items when the passages establish two distinct facts" in flat
    assert "Quote the EARLIEST passage that establishes it" not in flat  # the old rule


def test_the_prompt_hash_changed_with_the_settled_identity_rule() -> None:
    # The rebuild after this change re-asks every entity; the old answers go stale.
    assert build.prompt_hash() != "d7913555ea303606"  # the hash before this rule


def test_a_cached_answer_of_the_previous_prompt_is_stale(tmp_path) -> None:
    import json
    path = tmp_path / "e1-h.json"
    path.write_text(json.dumps({"prompt_hash": "d7913555ea303606", "evidence_hash": "h",
                                "answer": {"summary": "s", "identity": [], "statements": []}}))
    assert build.read_cached(path, "h") is None



# --- concurrent requests (lore/orchestrator/concurrency.py) -------------------------


class _Slow(_Client):
    """Delays each answer by its subject; `fail_markers` hit the quota."""

    def __init__(self, answers, delays=None, fail_markers=()):
        super().__init__(answers)
        self.delays = delays or {}
        self.fail_markers = set(fail_markers)
        self.live = self.peak = 0
        self.finished: list[str] = []

    async def generate_json(self, prompt, schema, **kw):
        import asyncio

        marker = next((m for m in ("Mira Voss", "the Ledger", "the Quay")
                       if f"Subject: {m}" in prompt), "?")
        self.live += 1
        self.peak = max(self.peak, self.live)
        try:
            await asyncio.sleep(self.delays.get(marker, 0.0))
            if marker in self.fail_markers:
                self.calls += 1
                raise GeminiQuotaError("HTTP 429")
            return await super().generate_json(prompt, schema, **kw)
        finally:
            self.live -= 1
            self.finished.append(marker)


def _billed(config, n):
    return config.model_copy(update={
        "llm": config.llm.model_copy(update={"provider": "anthropic"}),
        "processing": config.processing.model_copy(update={"llm_concurrency": n})})


def test_concurrent_profiles_are_saved_as_the_sequential_run_saves_them(env) -> None:
    config, conn, tmp_path, world = env
    client = _Slow(ANSWERS, delays={"Mira Voss": 0.2, "the Ledger": 0.1})
    embeds: list[str] = []
    stage, lance = _stage(env, client, embeds)
    job = run_book(conn, _billed(config, 3), BOOK, [stage])
    assert job.state == jobs.DONE
    assert client.peak == 3, "all three profiles were asked at once"
    assert client.finished == ["the Quay", "the Ledger", "Mira Voss"]
    # Stored in plan order, exactly what the sequential test expects.
    mira = store.entries_for(conn, ["e1"])[0]
    assert [s.aspect for s in mira.statements] == ["nature", "role", "change"]
    assert store.entries_for(conn, ["e3"])[0].statements[0].quote == Q3
    assert lance.count("codex") == 4
    assert embeds[0] == "Mira Voss (nature): She keeps the Ledger."


def test_the_codex_bound_is_never_exceeded(env) -> None:
    config, conn, tmp_path, world = env
    client = _Slow(ANSWERS, delays={"Mira Voss": 0.05, "the Ledger": 0.05,
                                    "the Quay": 0.05})
    stage, _ = _stage(env, client)
    assert run_book(conn, _billed(config, 2), BOOK, [stage]).state == jobs.DONE
    assert client.peak == 2 and client.calls == 3


def test_free_tier_codex_asks_one_entity_at_a_time(env) -> None:
    config, conn, tmp_path, world = env
    client = _Slow(ANSWERS, delays={"Mira Voss": 0.05, "the Ledger": 0.05})
    stage, _ = _stage(env, client)
    assert run_book(conn, config, BOOK, [stage]).state == jobs.DONE
    assert client.peak == 1 and client.finished == ["Mira Voss", "the Ledger", "the Quay"]


def test_a_quota_stop_with_profiles_in_flight_caches_them_and_resumes(env) -> None:
    config, conn, tmp_path, world = env
    # The Ledger is refused while the Quay is still being written.
    first = _Slow(ANSWERS, delays={"the Quay": 0.2}, fail_markers={"the Ledger"})
    stage, lance = _stage(env, first)
    job = run_book(conn, _billed(config, 3), BOOK, [stage])
    assert job.state == jobs.WAITING_QUOTA and job.stage == "codex"
    assert store.with_entries(conn, ["e1", "e3"]) == ["e1"]
    # The Quay's answer arrived after the stop and is cached, not lost.
    assert "the Quay" in first.finished
    assert len(list(config.codex_dir.iterdir())) == 2

    second = _Client(ANSWERS)
    stage2, _ = _stage(env, second, lance=lance)
    assert run_book(conn, _billed(config, 3), BOOK, [stage2], force=True).state == jobs.DONE
    assert second.calls == 1 and "Subject: the Ledger" in second.prompts[0]
    assert store.with_entries(conn, ["e1", "e3"]) == ["e1", "e3"]


def test_a_spend_stop_lets_no_further_profile_start(env, monkeypatch) -> None:
    from lore.orchestrator.pipeline import JobCtl, QuotaStop

    config, conn, tmp_path, world = env
    checks = 0

    def spend_check(self) -> None:
        nonlocal checks
        checks += 1
        if checks == 2:
            raise QuotaStop("reserve reached")

    monkeypatch.setattr(JobCtl, "spend_check", spend_check)
    client = _Slow(ANSWERS, delays={"Mira Voss": 0.1})
    stage, _ = _stage(env, client)
    job = run_book(conn, _billed(config, 3), BOOK, [stage])
    assert job.state == jobs.WAITING_QUOTA and "reserve reached" in job.stopped_reason
    # Mira was in flight when the Ledger's check stopped the stage: she
    # finished and was saved; the Quay was never asked.
    assert client.finished == ["Mira Voss"] and checks == 2
    assert store.with_entries(conn, ["e1"]) == ["e1"]


def test_relink_deleting_stale_profiles_opens_the_vector_store_with_the_config(env, monkeypatch) -> None:
    # Live failure: a second book in a world made earlier profiles stale, relink
    # deleted them, and the store factory was called with no config (TypeError).
    config, conn, tmp_path, _w = env
    opened: list = []
    lance = LanceStore(tmp_path / "lance")

    def factory(cfg):
        opened.append(cfg)
        return lance

    def relink(conn_, kuzu_, deferred=None):
        deferred.delete_codex(["gone"])  # what relink does when a profile's entity is gone
        return 1

    monkeypatch.setattr(store, "relink", relink)
    stage = CodexStage(client_factory=lambda cfg: _Client(ANSWERS),
                       embed_factory=_embed_factory([]),
                       kuzu_factory=lambda cfg: KuzuStore(config.kuzu_dir / "graph", read_only=True),
                       lance_factory=factory)
    assert run_book(conn, config, BOOK, [stage]).state == jobs.DONE
    assert opened and all(cfg is config for cfg in opened)


NO_MODEL = "skipped: no model configured for entity profiles"


def test_with_no_model_the_stage_skips_its_requests_and_finishes(env) -> None:
    config, conn, tmp_path, _w = env

    def boom(cfg):
        raise AssertionError("no client may be built without a model")

    stage, lance = _stage(env, None, model_note=lambda cfg: NO_MODEL)
    stage._client_factory = boom
    job = run_book(conn, config, BOOK, [stage])
    assert job.state == jobs.DONE, job.stopped_reason
    assert stage.note == NO_MODEL
    assert store.with_entries(conn, ["e1", "e3", "e4"]) == []
