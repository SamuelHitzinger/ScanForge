"""Silhouette carving of the BundleSDF route mesh (poses/silhouette_carve.py). CPU only: a plane
object with a sheet sticking out sideways, seen by a camera turning around it."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

H, W, F = 100, 120, 100.
K = np.array([[F, 0, (W - 1) / 2], [0, F, (H - 1) / 2], [0, 0, 1]])
Z, BACK = .3, .5
HALF = (.05, .04)          # the object: a 10 x 8 cm plane (object z = 0)
# At f = 100 px the default 8 px boundary band is 2.4 cm wide at 0.3 m; 3 px (~9 mm) is closer to
# the real grid's 8 px (~5 mm at f = 468). Surface inside the band is kept by design.
P = {"boundary_px": 3}
SHEET = (.05, .09, .02)    # x from .05 to .09, |y| < .02: surface the cameras see through


def pose(deg):
    a = np.radians(deg)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, (0, 0, Z)
    return T


def render(T):
    """Depth (the plane, else the background at BACK) and the object mask for object->camera T."""
    v, u = np.indices((H, W), dtype=float)
    rays = np.stack([(u - K[0, 2]) / F, (v - K[1, 2]) / F, np.ones_like(u)], -1)
    R, t = T[:3, :3], T[:3, 3]
    n = R[:, 2]                       # plane normal (object z) in the camera
    s = (n @ t) / (rays @ n)          # ray parameter of the plane hit
    X = rays * s[..., None]
    obj = (X - t) @ R                 # back into the object frame
    mask = (s > 0) & (np.abs(obj[..., 0]) < HALF[0]) & (np.abs(obj[..., 1]) < HALF[1])
    depth = np.where(mask, X[..., 2], BACK)
    return depth, mask


def grid(x0, x1, y0, y1, n=12):
    xs, ys = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    V = np.c_[xs.ravel(), ys.ravel(), np.zeros(n * n)]
    Fc = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            Fc += [[a, a + 1, a + n], [a + 1, a + n + 1, a + n]]
    return V, Fc


def scene(tmp_path, angles=range(-40, 41, 5), hole=None, no_background_depth=False):
    seq = Path(tmp_path) / "seq"
    for folder in ("depth", "masks", "occluders", "unavailable"):
        (seq / folder).mkdir(parents=True)
    views = {}
    for fid, deg in enumerate(angles):
        T = pose(deg)
        depth, mask = render(T)
        if no_background_depth:
            depth = np.where(mask, depth, 0)
        if hole is not None and fid in hole:   # the segmentation misses part of the object
            mask = mask.copy()
            mask[40:60, 50:70] = False
        name = f"f_{fid:06d}.png"
        cv2.imwrite(str(seq / "depth" / name), np.rint(depth * 1000).astype(np.uint16))
        cv2.imwrite(str(seq / "masks" / name), (mask * 255).astype(np.uint8))
        cv2.imwrite(str(seq / "occluders" / name), np.zeros((H, W), np.uint8))
        cv2.imwrite(str(seq / "unavailable" / name), ((depth == 0) * 255).astype(np.uint8))
        views[fid] = T
    Vp, Fp = grid(-HALF[0], HALF[0], -HALF[1], HALF[1])
    Vs, Fs = grid(SHEET[0] + .005, SHEET[1], -SHEET[2], SHEET[2], 6)
    V = np.vstack([Vp, Vs])
    faces = Fp + [[a + len(Vp) for a in f] for f in Fs]
    return seq, views, V, faces, len(Fp)


def outer(V, faces, n_plane):
    """Sheet faces wholly beyond the boundary band (x > 6.5 cm)."""
    return np.array([all(V[i, 0] > .065 for i in f) for f in faces[n_plane:]])


def test_the_sheet_is_carved_and_the_object_kept(tmp_path):
    from scanforge_server.handheld.poses import silhouette_carve as sc
    seq, views, V, faces, n_plane = scene(tmp_path)
    remove, report = sc.carve_faces(V, faces, seq, views, K, P)
    assert report["viewpoint_groups"] >= 4
    assert not remove[:n_plane].any()
    assert remove[n_plane:][outer(V, faces, n_plane)].all()


def test_a_missed_mask_alone_never_carves_surface_the_depth_sees(tmp_path):
    """Every frame's segmentation misses a patch of the plane: depth there is the plane's, not
    background behind it, so it is no evidence of empty space."""
    from scanforge_server.handheld.poses import silhouette_carve as sc
    seq, views, V, faces, n_plane = scene(tmp_path, hole=set(range(17)))
    remove, _ = sc.carve_faces(V, faces, seq, views, K, P)
    assert not remove[:n_plane].any() and remove[n_plane:][outer(V, faces, n_plane)].all()


def test_missing_background_depth_is_unknown_not_empty(tmp_path):
    from scanforge_server.handheld.poses import silhouette_carve as sc
    seq, views, V, faces, _ = scene(tmp_path, no_background_depth=True)
    remove, _ = sc.carve_faces(V, faces, seq, views, K, P)
    assert not remove.any()


def test_one_viewpoint_group_cannot_carve(tmp_path):
    """Neighbouring frames repeat each other's errors: evidence counts per viewing direction."""
    from scanforge_server.handheld.poses import silhouette_carve as sc
    seq, views, V, faces, _ = scene(tmp_path, angles=[0, 1, 2, 3, 4])
    remove, report = sc.carve_faces(V, faces, seq, views, K, P)
    assert report["viewpoint_groups"] == 1 and not remove.any()


def _obj(path, V, faces):
    import trimesh
    trimesh.Trimesh(V, np.array(faces), process=False).export(path)
    return path


def test_views_whose_depth_does_not_fit_the_mesh_are_not_used(tmp_path):
    from scanforge_server.handheld.poses import silhouette_carve as sc
    seq, views, V, faces, _ = scene(tmp_path)
    obj = _obj(tmp_path / "mesh.obj", V, faces)
    bad = dict(views)
    bad[3] = bad[3].copy()
    bad[3][2, 3] += .02   # 2 cm off along the optical axis: another phase's pose
    accepted, report = sc.select_views(obj, seq, bad, K)
    assert 3 not in accepted and report["views_used"] == len(views) - 1 and report["rejected_sample"] == [3]


def test_carve_computes_faces_and_needs_two_views(tmp_path):
    from scanforge_server.handheld.poses import silhouette_carve as sc
    seq, views, V, faces, n_plane = scene(tmp_path)
    obj = _obj(tmp_path / "mesh.obj", V, faces)
    remove, report = sc.carve(obj, seq, views, K, P)
    assert report["status"] == "computed" and 0 < report["carvable_area_fraction_of_mesh"] < .5
    assert remove is not None and not remove[:n_plane].any()
    remove, report = sc.carve(obj, seq, {0: views[0]}, K)
    assert remove is None and report["status"] == "too_few_views"


def test_a_refused_carve_keeps_the_support_clipped_product(tmp_path):
    """The carve is judged against the support-clipped product; refusing it must never hand back
    the unclipped mesh (Sol review)."""
    from scanforge_server.handheld.poses import surface_support
    seq, views, V, faces, n_plane = scene(tmp_path)
    obj = _obj(tmp_path / "mesh.obj", V, faces)
    remove = np.zeros(len(faces), bool)
    remove[n_plane:] = True
    remove[:n_plane // 2] = True   # would leave a quarter of the plane only
    out = surface_support.clip_unsupported(obj, tmp_path / "a.obj", seq, views, K, {"erode_px": 0},
                                           remove_faces=remove, max_carved_fraction=.3)
    assert out["status"] == "applied" and out["carve"]["status"] == "too_much"
    support_only = surface_support.clip_unsupported(obj, tmp_path / "b.obj", seq, views, K, {"erode_px": 0})
    assert out["faces_kept"] == support_only["faces_kept"]
    out = surface_support.clip_unsupported(obj, tmp_path / "c.obj", seq, views, K, {"erode_px": 0, "min_kept_fraction": .9},
                                           remove_faces=remove, max_carved_fraction=.99)
    assert out["carve"]["status"] == "below_support_guard"
    ok = np.zeros(len(faces), bool)
    ok[n_plane:] = True
    out = surface_support.clip_unsupported(obj, tmp_path / "d.obj", seq, views, K, {"erode_px": 0},
                                           remove_faces=ok)
    assert out["carve"]["status"] == "applied" and out["faces_kept"] <= n_plane


def test_viewpoint_groups_do_not_depend_on_the_coordinate_origin(tmp_path):
    """Moving the mesh's origin (and compensating every pose) changes nothing (Sol review)."""
    from scanforge_server.handheld.poses import silhouette_carve as sc
    seq, views, V, faces, _ = scene(tmp_path)
    remove, report = sc.carve_faces(V, faces, seq, views, K, P)
    shift = np.array([.4, -.3, .2])
    S = np.eye(4)
    S[:3, 3] = -shift
    moved = {fid: T @ S for fid, T in views.items()}   # x_C = T (x_O' - shift)
    remove2, report2 = sc.carve_faces(V + shift, faces, seq, moved, K, P)
    assert report2["viewpoint_groups"] == report["viewpoint_groups"] and (remove2 == remove).all()


def test_two_groups_are_not_enough_when_the_views_are_close(tmp_path):
    """0, 14 and 16 deg make two greedy groups, but 14 and 16 deg are not independent evidence."""
    from scanforge_server.handheld.poses import silhouette_carve as sc
    seq, views, V, faces, _ = scene(tmp_path, angles=[0, 14, 16])
    _, _, n_groups, separated = sc.point_states(V, seq, {k: v for k, v in views.items() if k}, K,
                                                {**P, "group_deg": 15})
    assert not separated.any()


@pytest.mark.parametrize("registration, carve_cfg, status", [("inconsistent", {}, "skipped_registration_inconsistent"),
                                                            ("consistent", None, "off")])
def test_the_route_carves_only_a_consistent_result(tmp_path, monkeypatch, registration, carve_cfg, status):
    from scanforge_server.handheld.poses import bundlesdf_route as route, registration_check, silhouette_carve
    from test_hh_route import native_route, route_job
    root = route_job(tmp_path)
    manifest = route.prepare_route_input(root, root / "hh/work/input")
    out = root / "hh/work/output"
    native_route(manifest, out)
    monkeypatch.setattr(registration_check, "registration_consistency",
                        lambda *a, **k: {"status": registration, "agreeing_fraction": .9 if registration == "consistent" else .2,
                                         "agree_mm": 5., "longest_disagreeing_span": None})
    monkeypatch.setattr(silhouette_carve, "carve", lambda *a, **k: pytest.fail("must not carve"))
    result = route.convert_route_output(manifest, out, {"silhouette_carve": carve_cfg})
    assert result.component(0).diagnostics["silhouette_carve"] == {"status": status}
