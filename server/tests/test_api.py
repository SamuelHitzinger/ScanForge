"""API tests: pairing/auth, resumable uploads with chunk checksums, review/scale validation.
Runs against a throw-away SCANFORGE_HOME so it never touches real jobs."""
from __future__ import annotations

import hashlib
import importlib
import os
import sys

import pytest


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SCANFORGE_HOME", str(tmp_path))
    for mod in [m for m in sys.modules if m.startswith("scanforge_server")]:
        del sys.modules[mod]
    from fastapi.testclient import TestClient
    app_mod = importlib.import_module("scanforge_server.app")
    c = TestClient(app_mod.app, base_url="https://testserver")
    c.token = app_mod.settings.token()
    c.app_mod = app_mod
    return c


def pair(client):
    r = client.post("/api/pair", json={"token": client.token})
    assert r.status_code == 200


def test_requires_pairing(client):
    assert client.get("/api/jobs").status_code == 401
    assert client.get("/api/health").status_code == 200
    assert client.post("/api/pair", json={"token": "wrong"}).status_code == 403
    pair(client)
    assert client.get("/api/jobs").status_code == 200


def test_bearer_token_works(client):
    r = client.get("/api/jobs", headers={"Authorization": f"Bearer {client.token}"})
    assert r.status_code == 200


def test_resumable_upload_flow(client):
    pair(client)
    job = client.post("/api/jobs", json={"name": "t", "input_type": "photos", "prompt": "mug"}).json()
    data = os.urandom(3_000_000)
    fp = hashlib.sha256(b"fingerprint" + data[:10]).hexdigest()
    reg = client.post(f"/api/jobs/{job['id']}/files", json={"name": "a.jpg", "size": len(data), "fingerprint": fp}).json()
    fid = reg["file_id"]
    assert reg["received"] == 0

    def put(off, chunk, sha=None):
        return client.put(f"/api/jobs/{job['id']}/files/{fid}?offset={off}", content=chunk,
                          headers={"X-Chunk-SHA256": sha or hashlib.sha256(chunk).hexdigest()})

    c1, c2 = data[:1_000_000], data[1_000_000:]
    assert put(0, c1, sha="0" * 64).status_code == 400            # corrupted chunk rejected
    assert put(0, c1).json()["received"] == 1_000_000
    assert put(0, c1).json()["received"] == 1_000_000             # duplicate is harmless
    assert put(2_000_000, c2).status_code == 409                  # gap rejected
    # resume: re-registering returns progress so far
    again = client.post(f"/api/jobs/{job['id']}/files", json={"name": "a.jpg", "size": len(data), "fingerprint": fp}).json()
    assert again == {"file_id": fid, "received": 1_000_000, "complete": False}
    assert client.post(f"/api/jobs/{job['id']}/start").status_code == 409   # not finished
    assert put(1_000_000, c2).json()["received"] == len(data)
    assert client.post(f"/api/jobs/{job['id']}/files/{fid}/complete").status_code == 200
    stored = client.app_mod.store.get(job["id"])["files"][fid]
    assert stored["complete"] and stored["sha256"] == hashlib.sha256(data).hexdigest()
    files = list((client.app_mod.store.dir(job["id"]) / "upload").rglob("a.jpg"))
    assert len(files) == 1 and files[0].read_bytes() == data


def test_path_traversal_blocked(client):
    pair(client)
    job = client.post("/api/jobs", json={"name": "t", "input_type": "photos"}).json()
    r = client.get(f"/api/jobs/{job['id']}/output/..%2Fjob.json")
    assert r.status_code == 404
    assert client.get("/api/jobs/..%2F..%2Fdata").status_code == 404


def test_web_app_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "ScanForge" in r.text
    assert client.get("/vendor/model-viewer.min.js").status_code == 200
