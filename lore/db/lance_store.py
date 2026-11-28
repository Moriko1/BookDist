"""Embedded LanceDB vector store. EMBED_DIM matches nomic-embed-text-v1.5."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import lancedb
import pyarrow as pa
import pyarrow.compute as pc

from lore.codex.store import vector_undos

EMBED_DIM = 768

_CHUNKS_SCHEMA = pa.schema([
    pa.field("vector", pa.list_(pa.float32(), EMBED_DIM)),
    pa.field("chunk_id", pa.string()),
    pa.field("book_id", pa.string()),
    pa.field("chapter_seq", pa.int64()),
    pa.field("text", pa.string()),
    pa.field("entity_ids", pa.list_(pa.string())),
])

_ENTITIES_SCHEMA = pa.schema([
    pa.field("vector", pa.list_(pa.float32(), EMBED_DIM)),
    pa.field("entity_id", pa.string()),
    pa.field("name", pa.string()),
    pa.field("kind", pa.string()),
])

_BEATS_SCHEMA = pa.schema([
    pa.field("vector", pa.list_(pa.float32(), EMBED_DIM)),
    pa.field("id", pa.string()),
    pa.field("book_id", pa.string()),
])


_CODEX_SCHEMA = pa.schema([
    pa.field("vector", pa.list_(pa.float32(), EMBED_DIM)),
    pa.field("id", pa.string()),
])


def _quoted(values) -> str:
    return ", ".join("'" + v.replace("'", "''") + "'" for v in sorted(set(values)))


def _capped(caps: dict[str, int] | None) -> str:
    """` AND NOT (book_id = 'b' AND chapter_seq > n)` for each book read only
    up to a chapter (a reading position); "" for none."""
    return "".join(
        f" AND NOT (book_id = '{b.replace(chr(39), chr(39) * 2)}' AND chapter_seq > {int(n)})"
        for b, n in sorted((caps or {}).items()))


class LanceStore:
    def __init__(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self._db = lancedb.connect(str(path))
        existing = self.table_names()
        if "chunks" not in existing:
            self._db.create_table("chunks", schema=_CHUNKS_SCHEMA)
        if "entities" not in existing:
            self._db.create_table("entities", schema=_ENTITIES_SCHEMA)
        if "beats" not in existing:
            self._db.create_table("beats", schema=_BEATS_SCHEMA)
        if "codex" not in existing:
            self._db.create_table("codex", schema=_CODEX_SCHEMA)

    def table_names(self) -> set[str]:
        return set(self._db.list_tables().tables)

    def add_chunks(self, rows: list[dict]) -> None:
        self._db.open_table("chunks").add(rows)

    def search_chunks(self, vector: list[float], limit: int = 5) -> list[dict]:
        table = self._db.open_table("chunks")
        return table.search(vector).limit(limit).to_list()

    def search_chunks_in_book(
        self, vector: list[float], book_id: str, limit: int = 5,
        max_chapters: dict[str, int] | None = None,
    ) -> list[dict]:
        """Nearest chunks of ONE book. The filter runs inside the search.

        `prefilter=True` is explicit: filtering the global top-`limit`
        afterwards returns fewer rows than asked for, or none, when the
        book's chunks are not among the library's nearest.
        """
        escaped = book_id.replace("'", "''")
        return (
            self._db.open_table("chunks")
            .search(vector)
            .where(f"book_id = '{escaped}'{_capped(max_chapters)}", prefilter=True)
            .limit(limit)
            .to_list()
        )

    def search_chunks_in_books(
        self, vector: list[float], book_ids: list[str], limit: int = 5,
        max_chapters: dict[str, int] | None = None,
    ) -> list[dict]:
        """Nearest chunks of these books (a world's), prefiltered like
        `search_chunks_in_book`. No books, no rows."""
        if not book_ids:
            return []
        return (
            self._db.open_table("chunks")
            .search(vector)
            .where(f"book_id IN ({_quoted(book_ids)}){_capped(max_chapters)}", prefilter=True)
            .limit(limit)
            .to_list()
        )

    def book_has_chunks(self, book_id: str) -> bool:
        """Whether ONE book has any chunk rows at all.

        Chunks are embedded only by `lore graph load`, so a book that was
        chunked but never loaded has none, and a book-filtered search of it
        is empty for that reason rather than because nothing matched. The
        filter is quoted the same way as everywhere else in this class.
        """
        escaped = book_id.replace("'", "''")
        return self._db.open_table("chunks").count_rows(
            f"book_id = '{escaped}'") > 0

    def add_entities(self, rows: list[dict]) -> None:
        self._db.open_table("entities").add(rows)

    def chunk_entity_vectors(
        self, book_ids: list[str]
    ) -> list[tuple[str, list[str], list[float]]]:
        """(chunk_id, entity_ids, vector) for every chunk row in these books.

        The graph loader recomputes an entity's centroid from every chunk
        that mentions it, which for an entity shared between books means
        chunk rows another book wrote. `limit(None)` is explicit: a query
        builder default would silently truncate a long book to its first
        page of chunks and produce a quietly wrong centroid.
        """
        if not book_ids:
            return []
        quoted = ", ".join(
            "'" + b.replace("'", "''") + "'" for b in sorted(set(book_ids))
        )
        rows = (
            self._db.open_table("chunks")
            .search()
            .where(f"book_id IN ({quoted})")
            .select(["chunk_id", "entity_ids", "vector"])
            .limit(None)
            .to_list()
        )
        return [
            (row["chunk_id"], list(row["entity_ids"] or []), list(row["vector"]))
            for row in rows
        ]

    def chunk_vectors(self, chunk_ids: list[str]) -> dict[str, list[float]]:
        """chunk_id -> stored vector, for the ids that have a row.

        The query agent ranks a template's candidate passages against the
        question with these. An unknown id is simply absent. `limit(None)`
        is explicit for the same reason as in `chunk_entity_vectors`: the
        builder's default page would leave most candidates unscored, and an
        unscored candidate ranks last.
        """
        if not chunk_ids:
            return {}
        quoted = ", ".join(
            "'" + c.replace("'", "''") + "'" for c in sorted(set(chunk_ids))
        )
        rows = (
            self._db.open_table("chunks")
            .search()
            .where(f"chunk_id IN ({quoted})")
            .select(["chunk_id", "vector"])
            .limit(None)
            .to_list()
        )
        return {row["chunk_id"]: list(row["vector"]) for row in rows}

    def delete_chunks_for_book(self, book_id: str) -> None:
        escaped = book_id.replace("'", "''")
        self._db.open_table("chunks").delete(f"book_id = '{escaped}'")

    def present_chunks(self, chunk_ids: list[str]) -> set[str]:
        """The ones among `chunk_ids` that have a row."""
        if not chunk_ids:
            return set()
        rows = (self._db.open_table("chunks").search()
                .where(f"chunk_id IN ({_quoted(chunk_ids)})")
                .select(["chunk_id"]).limit(None).to_list())
        return {row["chunk_id"] for row in rows}

    def delete_chunks(self, chunk_ids: list[str]) -> None:
        if chunk_ids:
            self._db.open_table("chunks").delete(f"chunk_id IN ({_quoted(chunk_ids)})")

    def delete_entities(self, entity_ids: list[str]) -> None:
        if not entity_ids:
            return
        quoted = ", ".join("'" + e.replace("'", "''") + "'" for e in entity_ids)
        self._db.open_table("entities").delete(f"entity_id IN ({quoted})")

    def upsert_beats(self, rows: list[dict]) -> None:
        """Rows {id, book_id, vector}; an existing id is replaced."""
        if not rows:
            return
        self.delete_beats([r["id"] for r in rows])
        self._db.open_table("beats").add(rows)

    def delete_beats(self, beat_ids: list[str]) -> None:
        if beat_ids:
            self._db.open_table("beats").delete(f"id IN ({_quoted(beat_ids)})")

    def search_beats(
        self, vector: list[float], beat_ids: list[str], k: int
    ) -> list[dict]:
        """The `k` nearest of THESE beats. Beats carry no entity column (the
        entity links change on every relink), so the caller passes the ids
        it got from `beats_for_entities`. The filter runs inside the search.
        """
        if not beat_ids or k <= 0:
            return []
        return (
            self._db.open_table("beats")
            .search(vector)
            .where(f"id IN ({_quoted(beat_ids)})", prefilter=True)
            .limit(k)
            .to_list()
        )

    def upsert_codex(self, rows: list[dict], *, removed: Sequence[str] = ()) -> None:
        """Publish one profile's vector changes in a single Lance transaction.

        The caller supplies exactly the obsolete statement ids it owned in
        SQLite. Every other profile shares this table.
        """
        ids = [row["id"] for row in rows]
        if any(not isinstance(sid, str) or not sid for sid in (*ids, *removed)):
            raise ValueError("codex vector ids must be nonempty strings")
        if len(set(ids)) != len(ids) or set(ids).intersection(removed):
            raise ValueError("codex vector ids must be unique and disjoint from removals")
        if not rows and not removed:
            return
        batch = pa.Table.from_pylist(rows, schema=_CODEX_SCHEMA)
        if rows:
            vectors = batch.column("vector").combine_chunks()
            if (vectors.null_count or vectors.values.null_count
                    or not pc.all(pc.is_finite(vectors.values)).as_py()):
                raise ValueError("codex vectors must contain finite coordinates")
        affected = set(ids).union(removed)
        undo = vector_undos.get()
        if undo is not None:
            before = self._codex_rows(affected)
            before_ids = set(before.column("id").to_pylist())
            if len(before_ids) != before.num_rows:
                raise ValueError("duplicate stored codex vector id")
            expected = batch.sort_by("id")

            def restore():
                # Reopen at the latest Lance version. Unrelated profile writes
                # are harmless; never revert changes to the same ids by others.
                observed = self._codex_rows(affected)
                if observed.equals(before):
                    return
                if not observed.equals(expected):
                    raise RuntimeError("codex vector rows changed during recovery")
                try:
                    self._merge_codex_rows(before, sorted(affected - before_ids))
                except Exception:
                    if not self._codex_rows(affected).equals(before):
                        raise
                    return
                if not self._codex_rows(affected).equals(before):
                    raise RuntimeError("codex vector restoration could not be verified")

            # A write may commit but lose its acknowledgement. The inverse
            # inspects actual rows, so it is safe to register before publishing.
            undo.append(restore)
        self._merge_codex_rows(batch, removed)

    def _merge_codex_rows(self, batch: pa.Table, removed: Sequence[str]) -> None:
        table = self._db.open_table("codex")
        if batch.num_rows:
            merge = table.merge_insert("id").when_matched_update_all().when_not_matched_insert_all()
            if removed:
                merge = merge.when_not_matched_by_source_delete(f"id IN ({_quoted(removed)})")
            merge.execute(batch)
        elif removed:
            table.delete(f"id IN ({_quoted(removed)})")

    def _codex_rows(self, ids: set[str]) -> pa.Table:
        return (self._db.open_table("codex").search().where(f"id IN ({_quoted(ids)})")
                .limit(None).to_arrow().select(_CODEX_SCHEMA.names).sort_by("id"))

    def delete_codex(self, statement_ids: list[str]) -> None:
        self.upsert_codex([], removed=statement_ids)

    def search_codex(
        self, vector: list[float], statement_ids: list[str], k: int
    ) -> list[dict]:
        """The `k` nearest of THESE codex statements. Like `search_beats`, the
        caller passes the ids it got from SQLite (an entry's entity link moves
        on relink, so the vector rows carry none). The filter runs inside the
        search."""
        if not statement_ids or k <= 0:
            return []
        return (
            self._db.open_table("codex")
            .search(vector)
            .where(f"id IN ({_quoted(statement_ids)})", prefilter=True)
            .limit(k)
            .to_list()
        )

    def count(self, table: str) -> int:
        return self._db.open_table(table).count_rows()
