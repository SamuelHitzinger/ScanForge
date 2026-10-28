import importlib
import hashlib
import io
import json
import sys
import zipfile

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("SCANFORGE_HOME", str(tmp_path))
    for name in list(sys.modules):
        if name.startswith("scanforge_server"):
            del sys.modules[name]
    module = importlib.import_module("scanforge_server.app")
    client = TestClient(module.app, base_url="https://testserver")
    root = tmp_path / "data/models"
    root.mkdir(parents=True)
    return client, module, root


def install(root, name="Example.mlpackage"):
    package = root / name
    (package / "Data/com.apple.CoreML").mkdir(parents=True)
    (package / "Manifest.json").write_text(json.dumps({"fileFormatVersion": "1.0.0"}))
    (package / "Data/com.apple.CoreML/model.mlmodel").write_bytes(b"test-model\0\xff")
    return package


def pair(c, m):
    c.headers["Authorization"] = "Bearer " + m.settings.token()


def test_requires_pairing_for_both_routes(api):
    c, m, root = api
    install(root)
    assert c.get("/api/models").status_code == 401
    assert c.get("/api/models/Example.mlpackage").status_code == 401
    pair(c, m)
    assert c.get("/api/models").status_code == 200


def test_empty_and_stored_zip_contract(api):
    c, m, root = api
    pair(c, m)
    assert c.get("/api/models").json() == {"models": []}
    p = install(root)
    (root / "secret.txt").write_text("never served")
    listing = c.get("/api/models").json()["models"]
    assert len(listing) == 1
    info = listing[0]
    assert info["bytes"] == sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    assert len(info["revision"]) == 64
    response = c.get(info["url"])
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        assert len(z.infolist()) == 2
        assert z.testzip() is None
        for entry in z.infolist():
            assert entry.compress_type == zipfile.ZIP_STORED
            assert not entry.flag_bits & 8  # client does not support data descriptors
            assert entry.filename.startswith("Example.mlpackage/")
        assert z.read("Example.mlpackage/Data/com.apple.CoreML/model.mlmodel") == b"test-model\0\xff"
    (p / "Manifest.json").write_text("changed")
    assert c.get("/api/models").json()["models"][0]["revision"] != info["revision"]


@pytest.mark.parametrize("name", ["missing.mlpackage", "secret.txt", "..%5Csecret.mlpackage", "C:%5Csecret.mlpackage", "%2E%2E%2Fsecret.mlpackage", "bad.mlpackage.zip"])
def test_safe_names(api, name):
    c, m, _ = api
    pair(c, m)
    assert c.get("/api/models/" + name).status_code == 404


def test_incomplete_not_listed(api):
    c, m, root = api
    pair(c, m)
    (root / "Incomplete.mlpackage").mkdir()
    assert c.get("/api/models").json() == {"models": []}
    assert c.get("/api/models/Incomplete.mlpackage").status_code == 409


def test_revision_uses_portable_case_sensitive_path_order(api):
    c, m, root = api
    pair(c, m)
    p = install(root)
    (p / "a").write_bytes(b"lowercase")
    (p / "B").write_bytes(b"uppercase")
    digest = hashlib.sha256()
    names = sorted(f.relative_to(p).as_posix() for f in p.rglob("*") if f.is_file())
    for name in names:
        digest.update(name.encode() + b"\0" + (p / name).read_bytes())
    assert c.get("/api/models").json()["models"][0]["revision"] == digest.hexdigest()


def test_symlink_rejected(api, tmp_path):
    c, m, root = api
    pair(c, m)
    p = install(root)
    external = tmp_path / "external"
    external.write_text("secret")
    try:
        (p / "escape").symlink_to(external)
    except OSError:
        pytest.skip("OS does not allow unprivileged symlinks")
    assert c.get("/api/models").json() == {"models": []}
    assert c.get("/api/models/Example.mlpackage").status_code == 409
