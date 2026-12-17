import pytest

from scanforge_server.handheld.recon import sfm


def test_installed_colmap_precedence_and_revision(tmp_path, monkeypatch):
    monkeypatch.setattr(sfm.settings, "home", tmp_path)
    monkeypatch.delenv("SCANFORGE_COLMAP", raising=False)
    monkeypatch.setattr(sfm.shutil, "which", lambda _: None)
    assert sfm.runtime_identity() == {"available": False}

    stock = tmp_path / "tools/colmap/bin/colmap.exe"
    fast = tmp_path / "tools/colmap-461a92f2/bin/colmap.exe"
    stock.parent.mkdir(parents=True)
    stock.write_bytes(b"original")
    original = sfm.runtime_identity()
    assert sfm.colmap_executable() == stock
    fast.parent.mkdir(parents=True)
    fast.write_bytes(b"merged")
    assert sfm.colmap_executable() == fast
    assert sfm.pose_executable((640, 480)) == stock
    assert sfm.pose_executable((1024, 768)) == fast
    assert sfm.pose_executable((3024, 4032)) == fast
    assert sfm.runtime_identity()["small_pose_binary"] == original["binary"]
    assert sfm.runtime_identity() != original
    monkeypatch.setenv("SCANFORGE_COLMAP", str(fast))
    assert sfm.pose_executable((480, 640)) == fast
    monkeypatch.setenv("SCANFORGE_COLMAP", str(stock))
    assert sfm.runtime_identity() == original
    monkeypatch.setenv("SCANFORGE_COLMAP", str(tmp_path / "missing.exe"))
    with pytest.raises(sfm.ToolError, match="SCANFORGE_COLMAP"):
        sfm.colmap_executable()
