"""The batched LightGlue matcher (recon/lightglue.py): padding must not change any pair's result, the weights must
come out of COLMAP's ONNX export under the right names, and the database must look as after COLMAP's matcher."""

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from scanforge_server.handheld.recon import lightglue as LG


def random_weights(seed=0):
    rng = np.random.default_rng(seed)
    D = LG.DIM
    shapes = {"input_proj": (D, 128), "posenc.Wr": (32, 2)}
    for i in range(LG.LAYERS):
        shapes |= {f"transformers.{i}.self_attn.Wqkv": (3 * D, D), f"transformers.{i}.self_attn.out_proj": (D, D),
                   f"transformers.{i}.cross_attn.to_qk": (D, D), f"transformers.{i}.cross_attn.to_v": (D, D),
                   f"transformers.{i}.cross_attn.to_out": (D, D)}
        for block in ("self_attn", "cross_attn"):
            shapes |= {f"transformers.{i}.{block}.ffn.0": (2 * D, 2 * D), f"transformers.{i}.{block}.ffn.3": (D, 2 * D)}
    shapes |= {f"log_assignment.{LG.LAYERS - 1}.final_proj": (D, D), f"log_assignment.{LG.LAYERS - 1}.matchability": (1, D)}
    weights = {}
    for name, (out, inp) in shapes.items():
        weights[f"{name}.weight"] = (rng.standard_normal((out, inp)) / np.sqrt(inp)).astype(np.float32)
        if name != "posenc.Wr":
            weights[f"{name}.bias"] = (0.01 * rng.standard_normal(out)).astype(np.float32)
    for i in range(LG.LAYERS):
        for block in ("self_attn", "cross_attn"):
            weights[f"transformers.{i}.{block}.ffn.1.weight"] = np.ones(2 * D, np.float32)
            weights[f"transformers.{i}.{block}.ffn.1.bias"] = np.zeros(2 * D, np.float32)
    return weights


def features(rng, count):
    """Keypoints that come in look-alike pairs between images: shared points with small noise, so matches exist."""
    base = rng.uniform(0, 1, (40, 2)) * [640, 480]
    desc = rng.standard_normal((40, 128)).astype(np.float32)
    kpts, descs = {}, {}
    for i, n in count.items():
        take = rng.permutation(40)[:min(n, 40)]
        extra = n - len(take)
        k = np.concatenate([base[take] + rng.normal(0, 0.5, (len(take), 2)), rng.uniform(0, 1, (extra, 2)) * [640, 480]])
        d = np.concatenate([desc[take] + 0.05 * rng.standard_normal((len(take), 128)), rng.standard_normal((extra, 128))])
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        kpts[i], descs[i] = k.astype(np.float32), d.astype(np.float32)
    return kpts, descs


def test_padding_in_a_batch_changes_no_pair():
    """Pairs of different sizes in one padded batch come out exactly as each pair alone."""
    rng = np.random.default_rng(3)
    count = {1: 23, 2: 57, 3: 31, 4: 64, 5: 0}
    kpts, descs = features(rng, count)
    sizes = {i: (640, 480) for i in count}
    ids = sorted(count)
    pairs = LG.exhaustive_pairs(ids)
    weights = random_weights()
    together = LG.match_pairs(ids, kpts, descs, sizes, pairs, weights=weights, device="cpu", min_matches=0,
                              min_score=0.0)
    for pair in pairs:
        alone = LG.match_pairs(ids, kpts, descs, sizes, [pair], weights=weights, device="cpu", min_matches=0,
                               min_score=0.0)[pair]
        assert np.array_equal(together[pair], alone), pair
    assert len(together[(1, 2)]) > 0 and len(together[(1, 5)]) == 0
    few = LG.match_pairs(ids, kpts, descs, sizes, pairs, weights=weights, device="cpu", min_matches=10 ** 6,
                         min_score=0.0)
    assert all(len(m) == 0 for m in few.values())                 # under the minimum a pair keeps no matches


def colmap_database(path: Path, count, kpts, descs):
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER, params BLOB,
                              prior_focal_length INTEGER);
        CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER);
        CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);
        CREATE TABLE descriptors (image_id INTEGER PRIMARY KEY, type INTEGER, rows INTEGER, cols INTEGER, data BLOB);
        CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);
        CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB,
                              config INTEGER, F BLOB, E BLOB, H BLOB, qvec BLOB, tvec BLOB, camera1 BLOB, camera2 BLOB);
        INSERT INTO cameras VALUES (1, 1, 640, 480, NULL, 1);""")
    for i in count:
        con.execute("INSERT INTO images VALUES (?, ?, 1)", (i, f"f_{i:06d}.jpg"))
        k6 = np.zeros((len(kpts[i]), 6), np.float32)
        k6[:, :2] = kpts[i]
        con.execute("INSERT INTO keypoints VALUES (?, ?, 6, ?)", (i, len(k6), k6.tobytes() if len(k6) else None))
        con.execute("INSERT INTO descriptors VALUES (?, 1, ?, 512, ?)",
                    (i, len(descs[i]), descs[i].tobytes() if len(descs[i]) else None))
    con.commit()
    con.close()


def test_database_gets_raw_matches_and_empty_geometries_like_colmap(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    count = {1: 30, 2: 35, 3: 0}
    kpts, descs = features(rng, count)
    db = tmp_path / "database.db"
    colmap_database(db, count, kpts, descs)
    ids, k, d, sizes = LG.read_features(db)
    assert ids == [1, 2, 3] and sizes[1] == (640, 480) and np.array_equal(d[2], descs[2])
    weights = random_weights()
    monkeypatch.setattr(LG, "read_onnx_weights", lambda path: weights)
    with sqlite3.connect(db) as con:                               # a pair matched earlier keeps its matches
        con.execute("INSERT INTO matches VALUES (?, 1, 2, ?)", (1 * LG.PAIR_BASE + 3, np.array([[0, 0]], np.uint32).tobytes()))
    record = LG.match_database(db, model_path=Path("unused"), device="cpu", min_score=0.0, min_matches=1)
    assert record["pairs"] == 2
    con = sqlite3.connect(db)
    rows = dict(con.execute("SELECT pair_id, rows FROM matches"))
    geometries = dict(con.execute("SELECT pair_id, config FROM two_view_geometries"))
    con.close()
    assert rows[1 * LG.PAIR_BASE + 2] > 0 and rows[1 * LG.PAIR_BASE + 3] == 1 and rows[2 * LG.PAIR_BASE + 3] == 0
    assert geometries == {2 * LG.PAIR_BASE + 3: 1}                # only the empty pair is settled before verification


def test_weights_come_out_of_colmaps_export_under_their_names():
    cache = Path.home() / ".cache" / "colmap"
    path = next(iter(sorted(cache.glob("*-aliked-lightglue.onnx"))), None) if cache.is_dir() else None
    if path is None:
        pytest.skip("COLMAP's LightGlue network is not in its cache on this machine")
    weights = LG.read_onnx_weights(path)
    reference = random_weights()
    assert set(weights) == set(reference)
    for name, value in reference.items():
        assert weights[name].shape == value.shape, name



def test_network_identity_follows_its_content(tmp_path):
    """Weights replaced under the same file name are another matcher: the solve's fingerprint must see it."""
    import os

    from scanforge_server.handheld.recon import sfm

    path = tmp_path / "x-aliked-lightglue.onnx"
    path.write_bytes(b"weights one")
    first = sfm.model_identity(path)
    path.write_bytes(b"weights two")
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000))
    assert sfm.model_identity(path) != first and first.startswith(path.name + "@")


def test_database_edge_cases_feature_rows_missing_repeated_pairs_and_old_geometries(tmp_path, monkeypatch):
    """An image without feature rows matches nothing; repeated and self pairs are matched once or not at all; a
    geometry row left by an earlier tool is replaced, not a crash; no pairs left means no network (Neon's review)."""
    rng = np.random.default_rng(6)
    count = {1: 30, 2: 35}
    kpts, descs = features(rng, count)
    db = tmp_path / "database.db"
    colmap_database(db, count, kpts, descs)
    with sqlite3.connect(db) as con:
        con.execute("INSERT INTO images VALUES (3, 'f_000003.jpg', 1)")              # no keypoint/descriptor rows
        con.execute("INSERT INTO two_view_geometries (pair_id, rows, cols, data, config) VALUES (?, 0, 2, NULL, 1)",
                    (2 * LG.PAIR_BASE + 3,))
    weights = random_weights()
    monkeypatch.setattr(LG, "read_onnx_weights", lambda path: weights)
    record = LG.match_database(db, model_path=Path("unused"), pairs=[(1, 1), (2, 1), (1, 2), (2, 3)], device="cpu",
                               min_score=0.0, min_matches=1)
    assert record["pairs"] == 2
    with sqlite3.connect(db) as con:
        assert sorted(pid for (pid,) in con.execute("SELECT pair_id FROM matches")) == [
            1 * LG.PAIR_BASE + 2, 2 * LG.PAIR_BASE + 3]
    assert LG.match_database(db, model_path=Path("unused"), device="cpu")["pairs"] == 1   # only (1, 3) was left
    monkeypatch.setattr(LG, "read_onnx_weights", lambda path: (_ for _ in ()).throw(AssertionError("loaded")))
    assert LG.match_database(db, model_path=Path("unused"), device="cpu")["pairs"] == 0
