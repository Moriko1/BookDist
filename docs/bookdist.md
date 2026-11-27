# BookDist

Spooky maintains BookDist downstream of [LORE](https://github.com/Jatin-Roopchandani/LORE). The first baseline is upstream v0.2.0.

## Native deployment

Build the web assets with Node 22 using `npm ci` and `npm run build` in `web/`. From the repository root, build the Python wheel with `uv build --wheel`. The wheel includes the compiled web assets. Use Python 3.12 and the committed lockfiles.

On a Debian amd64 guest, review the packages from an apt installation simulation for curl and zstd. Supply the sorted missing `package=version` lines as `BOOKDIST_APT_PLAN` to `deploy/native/bootstrap.sh`. The script installs the pinned Python and Ollama runtimes, creates two service accounts, and verifies the embedding model digest. Ollama listens on loopback.

Stage the wheel in `dist/` under a versioned `/opt/bookdist/releases/<revision>/` directory with `pyproject.toml`, `uv.lock`, `lore.toml`, and `deploy/native/`. Run the release's `install-release.sh` from that directory. Copy `bookdist.env.example` to `/etc/bookdist/bookdist.env` and set the bind address, port and base URL to their deployment values. Then run `deploy/native/activate.sh` from the staged release. Persistent library and account data lives under `/var/lib/bookdist`.

Open the web UI and use LORE's one-time setup code to establish the administrator. Check the web and worker units, `/healthz`, and an actual passage lookup. To stop a first release, stop and disable the web, worker and embedding units. For subsequent releases, switch to the preceding release only after checking migration compatibility. Preserve the data directory.

## Processing a book

Follow the [Codex connection guide](deploy/bookdist-codex.md) to create reader and writer credentials and connect the project-local MCP bridge.

Use **Codex processing** on the self-host with `BOOKDIST_PROCESSING=codex`. Give the connected BookDist chat a file from its configured import folder, or upload it in the library. Codex claims work, reads the supplied passages and submits results. The guest validates the results, computes local embeddings, and builds the library index. When a chat closes, the next session can continue from accepted results.

For a question, use passage search and entity lookups, then cite the book and chapter with the returned passage link. The reader's progress applies to searches. Wiki projects receive evidence and maintain their own editorial review and publishing decisions. To run traditional model-driven processing, use LORE’s [server provider settings](self-hosting.md) and disable Codex processing in the service configuration.

## Updating upstream

`main` follows `upstream/main`. `bookdist` is the default development branch. Fetch upstream branches and tags, merge the chosen upstream revision into a branch off `bookdist`, and open a pull request against `bookdist`. Review database migrations, job resumption, the provider interface and reader permissions. Run the upstream regression suite and the BookDist import, task and citation tests before merging. Tag each deployed downstream commit and record its upstream baseline.
