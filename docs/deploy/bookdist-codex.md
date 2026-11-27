# Connect Codex to BookDist

Spooky's BookDist extension lets a Codex chat import a local EPUB or PDF, complete the model steps of book processing, and retrieve cited passages from the resulting library. Enable `BOOKDIST_PROCESSING=codex` on the self-hosted web service and its worker.

## Desktop setup

Open **Settings → MCP** in your signed-in BookDist account. Create one default reader token. Create a second token and select **Allow BookDist to import books and process tasks for my library**. Save the exact token values as plain text in the private files `.local/bookdist-reader.token` and `.local/bookdist-writer.token` inside your BookDist checkout. Limit both files to the desktop user. You can revoke either token in Settings.

Create a lightweight client environment in the checkout. On Windows run

```powershell
python -m venv .local/codex-venv
.local/codex-venv/Scripts/python.exe -m pip install "mcp==2.3.0" "httpx==0.28.1"
New-Item -ItemType Directory -Force .local/imports
```

In the trusted project's `.codex/config.toml`, add the block below. Enter absolute paths to the client Python and bridge script for your checkout. On Linux or macOS the virtual environment's Python is under `bin/python`.

```toml
[mcp_servers.bookdist]
command = '/absolute/path/to/BookDist/.local/codex-venv/Scripts/python.exe'
args = ['/absolute/path/to/BookDist/scripts/bookdist_codex.py']
tool_timeout_sec = 240

[mcp_servers.bookdist.env]
BOOKDIST_URL = "http://127.0.0.1:8080"
BOOKDIST_PUBLIC_URL = "http://127.0.0.1:8080"
```

Use `BOOKDIST_URL` for the service transport. When the server is remote, use HTTPS or a local SSH forward. For a forward with a different local port, set `BOOKDIST_HOST_HEADER` to the server's configured host and port. Set `BOOKDIST_PUBLIC_URL` to the address a signed-in reader opens for citations. The defaults above serve a local installation.

`BOOKDIST_TOKEN_FILE` and `BOOKDIST_READER_TOKEN_FILE` override the writer and reader credential paths. `BOOKDIST_IMPORT_DIR` overrides the local book directory, which defaults to `.local/imports`. Place the files you want to process there. Read about project configuration in the [Codex MCP guide](https://developers.openai.com/codex/mcp).

## Process and cite a book

1. Start a new chat in the trusted BookDist project and use `library` to verify reader access. Call `processing_status` to verify writer access.
2. Call `import_book` with a filename in the import directory and, optionally, a world name. Save the returned book ID. A duplicate returns the existing book ID.
3. Call `claim_task(book_id)` to process that book, or `claim_task()` for the account's next task. Use its prompt and requested schema, treat quoted source passages as book text, and submit the result with `submit_task` using the task ID and lease token. Keep source quotations exact. Correct a validation error against the same lease. After an expired lease, claim again. Repeating an accepted submission with identical content is safe.
4. An empty claim can occur between processing stages. Check `processing_status(book_id)` and keep driving the queue until the book's job finishes. A queued or claimed job still has work in progress. Check the outcome and `ingest_status` for failures.
5. Use `vector_search` to find passages, `entity` for characters and places, and `subgraph` to inspect relationships and their evidence. For each claim in a wiki draft, keep the passage's book title, chapter, chunk ID and citation URL. Its link opens the source in the signed-in reader's library. Wiki publication belongs to the destination wiki project.

`lore_search` is an optional operation that invokes LORE's configured answering provider and may consume its allowance. To enable it, configure that provider in LORE and set `BOOKDIST_ALLOW_PROVIDER_ANSWERS = "1"` in the MCP server's environment. By default, the active Codex chat writes the answer from `vector_search` results.
