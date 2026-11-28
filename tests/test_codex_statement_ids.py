import sqlite3
from pathlib import Path

import pytest

from lore.codex import store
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
