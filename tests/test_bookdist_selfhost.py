"""Linux web/worker path: an explicit writer uses the normal upload and enqueue operation."""
from fastapi.testclient import TestClient

from lore.central.models import User
from lore.config import LoreConfig
from tests.auth_fixtures import BASE_URL, make_app, make_settings, sign_in
from tests.central_fixtures import central_sessions
from tests.test_web_upload import epub_bytes, send


def test_selfhost_writers_import_only_their_own_valid_books(tmp_path, monkeypatch):
    monkeypatch.setenv("BOOKDIST_PROCESSING", "codex")
    sessions, _ = central_sessions(tmp_path)
    with sessions() as db:
        db.get(User, "alice").role = "admin"
        db.commit()
    app = make_app(LoreConfig(data_dir=tmp_path / "library"), sessions,
                   selfhost=True, auth=make_settings(selfhost=True), providers={})
    account = sign_in(app, sessions, "alice")
    assert account.get("/api/mcp").json()["bookdist_writer"] is True
    mint = "/api/me/mcp-tokens"
    created = account.post(mint, json={"name": "Desktop writer", "purpose": "bookdist_writer"})
    assert created.status_code == 201
    token = created.json()["token"]
    reader = account.post(mint, json={"name": "Desktop reader"}).json()["token"]
    client = TestClient(app, base_url=BASE_URL)
    def auth(raw):
        return {"Authorization": "Bearer " + raw}
    assert client.post(mint, json={"name": "more"}, headers=auth(token)).status_code == 401
    assert client.get("/api/bookdist/status", headers=auth(reader)).status_code == 401
    assert send(client, b"no book here", headers=auth(reader)).status_code == 401
    assert send(client, b"no book here", headers=auth(token)).json()["error"]["code"] == "not_a_book"
    payload = epub_bytes(tmp_path)
    added = send(client, payload, world="Local test world", headers=auth(token))
    assert added.status_code == 202, added.text
    book_id = added.json()["book_id"]
    assert added.json()["world"]["name"] == "Local test world"
    assert send(client, payload, headers=auth(token)).json()["book_id"] == book_id
    status = client.get("/api/bookdist/status", params={"book_id": book_id}, headers=auth(token)).json()
    assert status["job"] == {"state": "queued", "outcome": None}
    assert account.delete(mint + "/" + created.json()["id"]).status_code == 200
    assert client.post("/api/bookdist/tasks/claim", headers=auth(token)).status_code == 401
