import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from lore.codex import store
from lore.db.lance_store import EMBED_DIM, LanceStore
from lore.db.sqlite import open_db


def _entry(texts):
    return store.CodexEntry(
        "alias", 1, "Alias", "Character", "A profile.",
        tuple(store.Statement("role", text, "Four quoted source words", "c1")
              for text in texts))


class _Merge:
    def __init__(self, survivor):
        self.survivor = survivor

    def execute(self, query):
        if "ALIAS_OF" in query:
            return [("alias", self.survivor)]
        return [(eid,) for eid in ("alias", "first", "second")]


def test_revived_alias_keeps_relinked_statement_ids_and_vectors():
    conn = open_db(Path(":memory:"))
    entry = _entry(["Repeated statement."])
    original = store.save_entry(conn, entry)
    assert original == [store.statement_id("alias", 0, "Repeated statement.")]
    assert store.relink(conn, _Merge("first")) == 1
    vectors = {original[0]: "first"}

    def sync(ids, removed):
        assert conn.in_transaction
        assert ids == [s.id for s in store.entries_for(conn, ["alias"])[0].statements]
        assert not set(ids + removed).intersection(store.statement_ids(conn, ["first", "second"]))
        for sid in removed:
            del vectors[sid]
        vectors.update((sid, "alias") for sid in ids)

    first_fallback = store.save_entry(conn, entry, sync_vectors=sync)
    assert first_fallback != original
    assert store.relink(conn, _Merge("second")) == 1
    vectors[first_fallback[0]] = "second"
    second_fallback = store.save_entry(conn, entry, sync_vectors=sync)
    assert store.save_entry(conn, entry, sync_vectors=sync) == second_fallback
    assert store.statement_ids(conn, ["first"]) == original
    assert store.statement_ids(conn, ["second"]) == first_fallback
    assert vectors == {original[0]: "first", first_fallback[0]: "second",
                       second_fallback[0]: "alias"}

    store.delete_entities(conn, ["first"], delete_vectors=lambda ids: vectors.pop(ids[0]))
    # Reopening the original key does not change an already saved identity.
    assert store.save_entry(conn, entry, sync_vectors=sync) == second_fallback
    assert vectors == {first_fallback[0]: "second", second_fallback[0]: "alias"}


def test_vector_error_rolls_back_profile_replacement_and_removal():
    conn = open_db(Path(":memory:"))
    entry = _entry(["First.", "Second."])
    original = store.save_entry(conn, entry)
    assert store.relink(conn, _Merge("first")) == 1
    alias_ids = store.save_entry(conn, entry)
    before = store.entries_for(conn, ["first", "alias"])

    def fail_write(ids, removed):
        assert ids == [alias_ids[0]]
        assert removed == alias_ids[1:]
        raise OSError("vector write failed")

    with pytest.raises(OSError, match="vector write failed"):
        store.save_entry(conn, _entry(["First."]), sync_vectors=fail_write)
    assert store.entries_for(conn, ["first", "alias"]) == before

    def fail_remove(ids):
        assert ids == sorted(alias_ids)
        raise OSError("vector removal failed")

    with pytest.raises(OSError, match="vector removal failed"):
        store.delete_entities(conn, ["alias"], delete_vectors=fail_remove)
    assert store.entries_for(conn, ["first", "alias"]) == before
    assert store.statement_ids(conn, ["first"]) == sorted(original)


def test_allocation_holds_the_writer_lock_through_vector_sync(tmp_path):
    path = tmp_path / "library.db"
    conn = open_db(path)
    rival = sqlite3.connect(path, timeout=0)
    entry = _entry(["Repeated statement."])
    original = store.save_entry(conn, entry)
    assert store.relink(conn, _Merge("first")) == 1

    def while_writing(ids, removed):
        assert not removed and ids != original
        assert store.statement_ids(rival, ["alias"]) == []
        assert store.statement_ids(rival, ["first"]) == original
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            store.save_entry(rival, entry)

    revived = store.save_entry(conn, entry, sync_vectors=while_writing)
    assert store.save_entry(rival, entry) == revived
    assert store.statement_ids(rival, ["first"]) == original
    rival.close()
    conn.close()


def test_lance_profile_merge_validates_whole_batch_and_scopes_deletion(tmp_path, monkeypatch):
    lance = LanceStore(tmp_path / "vectors")

    def row(sid, value):
        return {"id": sid, "vector": [value] * EMBED_DIM}

    def snapshot():
        table = lance._db.open_table("codex")
        return table.version, {r["id"]: r["vector"] for r in table.to_arrow().to_pylist()}

    obsolete = "old' OR 1=1 --"
    lance.upsert_codex([row("current", 1), row(obsolete, 2), row("neighbor", 3)])
    before = snapshot()
    for invalid in ([1], [float("nan")] * EMBED_DIM, [float("inf")] * EMBED_DIM):
        with pytest.raises(ValueError):
            lance.upsert_codex([row("current", 4), {"id": "new", "vector": invalid}],
                               removed=[obsolete])
        assert snapshot() == before

    for rows, removed in (([row("current", 4)], ["current"]),
                          ([row("current", 4), row("current", 5)], [])):
        with pytest.raises(ValueError):
            lance.upsert_codex(rows, removed=removed)
        assert snapshot() == before

    # Reject an otherwise valid batch inside Lance itself, after Arrow validation.
    builder = type(lance._db.open_table("codex").merge_insert("id"))
    execute = builder.execute
    with monkeypatch.context() as scoped:
        def failed_merge(self, rows):
            self.when_matched_update_all(where="target.nonexistent = 1")
            return execute(self, rows)
        scoped.setattr(builder, "execute", failed_merge)
        with pytest.raises(RuntimeError, match="nonexistent"):
            lance.upsert_codex([row("current", 4), row("new", 5)], removed=[obsolete])
        assert snapshot() == before

    lance.upsert_codex([row("current", 4), row("new", 5)], removed=[obsolete])
    version, rows = snapshot()
    assert version == before[0] + 1
    assert rows == {"current": row("current", 4)["vector"], "new": row("new", 5)["vector"],
                    "neighbor": before[1]["neighbor"]}
    lance.upsert_codex([row("current", 6)])
    assert set(snapshot()[1]) == {"current", "new", "neighbor"}


def test_invalid_dimension_preserves_same_id_aspect_update(tmp_path):
    conn = open_db(tmp_path / "library.db")
    lance = LanceStore(tmp_path / "vectors")
    old = _entry(["same statement"])
    sid, = store.save_entry(conn, old)
    vector = [0.5] * EMBED_DIM
    lance.upsert_codex([{"id": sid, "vector": vector}])
    original = store.entries_for(conn, ["alias"])
    version = lance._db.open_table("codex").version

    def invalid_replacement(ids, removed):
        assert ids == [sid] and removed == []
        lance.upsert_codex([{"id": sid, "vector": [0.5]}], removed=removed)

    updated = replace(old, statements=(replace(old.statements[0], aspect="identity"),))
    with pytest.raises(ValueError):
        store.save_entry(conn, updated, sync_vectors=invalid_replacement)
    assert store.entries_for(conn, ["alias"]) == original
    table = lance._db.open_table("codex")
    assert table.version == version
    assert table.to_arrow().to_pylist() == [{"id": sid, "vector": vector}]
    conn.close()


@pytest.mark.parametrize("release_reader", [True, False])
def test_busy_commit_retries_same_transaction_once(tmp_path, release_reader):
    path = tmp_path / "library.db"
    initial = open_db(path)
    initial.execute("PRAGMA journal_mode=DELETE")
    old = _entry(["Prior statement."])
    old_id, = store.save_entry(initial, old)
    initial.close()
    lance = LanceStore(tmp_path / "vectors")
    old_vector = [0.25] * EMBED_DIM
    lance.upsert_codex([{"id": old_id, "vector": old_vector}])
    start_version = lance._db.open_table("codex").version

    reader = sqlite3.connect(path)
    reader.execute("BEGIN")
    assert store.entries_for(reader, ["alias"])[0].statements[0].id == old_id

    class Writer(sqlite3.Connection):
        commits = 0

        def commit(self):
            self.commits += 1
            try:
                return super().commit()
            except sqlite3.OperationalError as exc:
                assert exc.sqlite_errorcode == sqlite3.SQLITE_BUSY and self.in_transaction
                if release_reader:
                    reader.rollback()
                raise

    writer = sqlite3.connect(path, timeout=0, factory=Writer)
    changed = _entry(["Replacement statement."])
    calls = []

    def publish(ids, removed):
        calls.append(ids)
        lance.upsert_codex([{"id": ids[0], "vector": [0.75] * EMBED_DIM}], removed=removed)

    try:
        if release_reader:
            new_id, = store.save_entry(writer, changed, sync_vectors=publish)
            assert store.statement_ids(writer, ["alias"]) == [new_id]
            expected_rows = [{"id": new_id, "vector": [0.75] * EMBED_DIM}]
        else:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                store.save_entry(writer, changed, sync_vectors=publish)
            assert store.statement_ids(writer, ["alias"]) == [old_id]
            expected_rows = [{"id": old_id, "vector": old_vector}]
        assert writer.commits == 2 and len(calls) == 1
        table = lance._db.open_table("codex")
        assert table.to_arrow().to_pylist() == expected_rows
        assert table.version == start_version + (1 if release_reader else 2)
    finally:
        reader.close()
        writer.close()


def test_failed_deletion_commit_restores_only_affected_real_vectors(tmp_path):
    conn = open_db(tmp_path / "library.db")
    lance = LanceStore(tmp_path / "vectors")
    ids = store.save_entry(conn, _entry(["A.", "B."]))
    neighbor, = store.save_entry(conn, replace(_entry(["C."]), entity_id="other"))
    original = store.entries_for(conn, ["alias", "other"])
    vector = [0.25] * EMBED_DIM
    lance.upsert_codex([{"id": sid, "vector": vector} for sid in [*ids, neighbor]])
    # This extra write represents a later unrelated Lance commit. A global
    # checkout/restore of the earlier table version would erase it.
    conn.executescript("""
        CREATE TEMP TABLE parent (id INTEGER PRIMARY KEY);
        CREATE TEMP TABLE child (id INTEGER REFERENCES parent(id) DEFERRABLE INITIALLY DEFERRED);
        CREATE TEMP TRIGGER reject_delete AFTER DELETE ON main.codex_summaries
            BEGIN INSERT INTO child VALUES (1); END;
    """)
    def remove(removed):
        assert sorted(removed) == sorted(ids)
        lance.delete_codex(removed)
        # Direct low-level write deliberately lies outside this SQL transaction.
        table = lance._db.open_table("codex")
        table.merge_insert("id").when_matched_update_all().execute(
            [{"id": neighbor, "vector": [0.75] * EMBED_DIM}])

    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        store.delete_entities(conn, ["alias"], delete_vectors=remove)
    assert store.entries_for(conn, ["alias", "other"]) == original
    table = lance._db.open_table("codex")
    assert {r["id"]: r["vector"] for r in table.to_arrow().to_pylist()} == {
        ids[0]: vector, ids[1]: vector, neighbor: [0.75] * EMBED_DIM}
    conn.close()


@pytest.mark.parametrize(("published", "lose_restore_ack"), [(False, False), (True, False),
                                                            (True, True)])
def test_lost_lance_acknowledgement_restores_exact_prior_vector_state(
        tmp_path, monkeypatch, published, lose_restore_ack):
    conn = open_db(tmp_path / "library.db")
    lance = LanceStore(tmp_path / "vectors")
    old_id, = store.save_entry(conn, _entry(["Old."]))
    old_vector = [0.25] * EMBED_DIM
    lance.upsert_codex([{"id": old_id, "vector": old_vector}])
    version = lance._db.open_table("codex").version
    real_merge = lance._merge_codex_rows
    attempts = []

    def lose_ack(batch, removed):
        attempts.append(True)
        if len(attempts) == 1:
            if published:
                real_merge(batch, removed)
            raise OSError("unconfirmed vector write")
        real_merge(batch, removed)
        if lose_restore_ack:
            raise OSError("unconfirmed compensation")

    monkeypatch.setattr(lance, "_merge_codex_rows", lose_ack)
    with pytest.raises(OSError, match="unconfirmed"):
        store.save_entry(conn, _entry(["New."]), sync_vectors=lambda ids, removed:
                         lance.upsert_codex([{"id": ids[0], "vector": [0.75] * EMBED_DIM}],
                                            removed=removed))
    assert store.statement_ids(conn, ["alias"]) == [old_id]
    table = lance._db.open_table("codex")
    assert table.to_arrow().to_pylist() == [{"id": old_id, "vector": old_vector}]
    assert table.version == version + (2 if published else 0)
    conn.close()


def test_vector_compensation_refuses_to_overwrite_a_third_state(tmp_path):
    conn = open_db(tmp_path / "library.db")
    lance = LanceStore(tmp_path / "vectors")
    entry = _entry(["One statement."])
    sid, = store.save_entry(conn, entry)
    lance.upsert_codex([{"id": sid, "vector": [0.25] * EMBED_DIM}])
    original = store.entries_for(conn, ["alias"])

    def publish(ids, removed):
        assert ids == [sid] and not removed
        lance.upsert_codex([{"id": sid, "vector": [0.5] * EMBED_DIM}])
        # An unenlisted writer changed the same id after publication.
        table = lance._db.open_table("codex")
        table.merge_insert("id").when_matched_update_all().execute(
            [{"id": sid, "vector": [0.75] * EMBED_DIM}])
        raise OSError("abort")

    with pytest.raises(RuntimeError, match="changed during recovery"):
        store.save_entry(conn, replace(entry, summary="Changed."), sync_vectors=publish)
    assert store.entries_for(conn, ["alias"]) == original
    assert lance._db.open_table("codex").to_arrow().to_pylist() == [
        {"id": sid, "vector": [0.75] * EMBED_DIM}]
    conn.close()


@pytest.mark.parametrize("committed", [False, True])
def test_released_sqlite_transaction_checks_commit_witness(tmp_path, committed):
    path = tmp_path / "library.db"
    initial = open_db(path)
    old_id, = store.save_entry(initial, _entry(["Old."]))
    initial.close()
    lance = LanceStore(tmp_path / "vectors")
    lance.upsert_codex([{"id": old_id, "vector": [0.25] * EMBED_DIM}])

    class NoAcknowledgement(sqlite3.Connection):
        def commit(self):
            if committed:
                super().commit()
            else:
                self.rollback()
            raise sqlite3.OperationalError("no commit acknowledgement")

    writer = sqlite3.connect(path, factory=NoAcknowledgement)
    calls = []
    def save():
        def publish(ids, removed):
            calls.append(ids[0])
            lance.upsert_codex([{"id": ids[0], "vector": [0.75] * EMBED_DIM}], removed=removed)
        return store.save_entry(writer, _entry(["New."]), sync_vectors=publish)

    try:
        if committed:
            assert save() == calls
            sid, value = calls[0], 0.75
        else:
            with pytest.raises(sqlite3.OperationalError, match="no commit acknowledgement"):
                save()
            sid, value = old_id, 0.25
        assert len(calls) == 1
        assert store.statement_ids(writer, ["alias"]) == [sid]
        assert lance._db.open_table("codex").to_arrow().to_pylist() == [
            {"id": sid, "vector": [value] * EMBED_DIM}]
    finally:
        writer.close()
