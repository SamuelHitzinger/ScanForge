"""MeshRenderer (recon/render.py): casting only the rays that can hit changes no pixel."""

import numpy as np


def test_cropped_ray_casting_renders_exactly_the_whole_image():
    """MeshRenderer casts only the rays inside the mesh's projected box; every image must equal a whole-image cast,
    also with the mesh partly behind the camera or outside the image."""
    import trimesh

    from scanforge_server.handheld.recon.render import MeshRenderer

    ellipsoid = trimesh.creation.icosphere(subdivisions=3, radius=0.05)
    ellipsoid.vertices[:, 0] *= 1.6
    torus = trimesh.creation.torus(major_radius=0.05, minor_radius=0.015)    # not convex: inner vertices are no corner
    for mesh in (ellipsoid, torus):
        check(MeshRenderer(mesh.vertices, mesh.faces), mesh is torus)


def check(renderer, concave):
    import open3d as o3d
    from scipy.spatial.transform import Rotation

    K = np.array([[500.0, 0, 160], [0, 500.0, 120], [0, 0, 1]])
    rng = np.random.default_rng(1)

    def whole(T):
        w, h = 320, 240
        xs, ys = np.meshgrid(np.arange(w), np.arange(h))
        d_cam = np.stack([xs.ravel(), ys.ravel(), np.ones(w * h)], axis=1) @ np.linalg.inv(K).T
        origin = -T[:3, :3].T @ T[:3, 3]
        d_obj = d_cam @ T[:3, :3]
        rays = np.concatenate([np.broadcast_to(origin, d_obj.shape), d_obj], axis=1).astype(np.float32)
        hit = renderer.scene.cast_rays(o3d.core.Tensor(rays))
        z = hit["t_hit"].numpy().reshape(h, w)
        return np.where(np.isfinite(z), z, 0).astype(np.float32), hit["primitive_ids"].numpy().reshape(h, w)

    for distance in (0.4, 0.4, 0.4, 0.12, 0.03, -0.2):            # far, close, camera inside, behind
        T = np.eye(4)
        T[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        T[:3, 3] = [rng.uniform(-0.06, 0.06), rng.uniform(-0.05, 0.05), distance]
        z, ids = renderer.depth(K, T, (320, 240), with_ids=True)
        z0, ids0 = whole(T)
        assert np.array_equal(z, z0) and np.array_equal(ids, ids0), distance
    if concave:
        assert 8 <= len(renderer._corners) < len(renderer.used)      # the window came from the hull's vertices


def test_stereo_commands_keep_the_old_single_run_and_split_the_passes_on_request(tmp_path):
    """The pre-2026-12-03 stereo settings give the exact COLMAP command every older depth map was made with (so their
    stamps still match); fewer geometric iterations or several processes run the two passes as separate COLMAP runs,
    the photometric one as COLMAP runs it itself (no geometric term, no filter)."""
    from scanforge_server.handheld.recon import mvs as M

    legacy = M.MvsConfig(window_step=1, geometric_iterations=None)
    single = M._commands(tmp_path, legacy, (0.1, 0.5))
    assert len(single) == 2 and single[1][2][0] == "patch_match_stereo"
    args = single[1][2]
    assert args[args.index("--PatchMatchStereo.geom_consistency") + 1] == "1" and "--PatchMatchStereo.window_step" not in args
    assert M._settings(legacy) == M._settings(M.MvsConfig(window_step=1, geometric_iterations=None, processes=1))
    assert not {"geometric_iterations", "window_step", "processes", "num_samples"} & set(M._settings(legacy))
    default = M._commands(tmp_path, M.MvsConfig(), (0.1, 0.5))                 # window step 2, 3 geometric iterations
    assert len(default) == 3 and M._settings(M.MvsConfig())["geometric_iterations"] == 3

    split = M._commands(tmp_path, M.MvsConfig(geometric_iterations=2, window_step=2), (0.1, 0.5))
    [photo], [geo] = split[1][2], split[2][2]
    value = lambda a, k: a[a.index(k) + 1]
    assert value(photo, "--PatchMatchStereo.geom_consistency") == "0" and value(photo, "--PatchMatchStereo.filter") == "0"
    assert value(photo, "--PatchMatchStereo.num_iterations") == "5" and value(geo, "--PatchMatchStereo.num_iterations") == "2"
    assert value(geo, "--PatchMatchStereo.geom_consistency") == "1" and value(geo, "--PatchMatchStereo.window_step") == "2"

    parts = M._commands(tmp_path, M.MvsConfig(processes=3), (0.1, 0.5))
    assert len(parts[1][2]) == 3 and value(parts[1][2][2], "--config_path").endswith("part2.cfg")
    M.write_partner_lists(tmp_path, [f"v{i}.png" for i in range(7)], M.MvsConfig(processes=3, sources=12))
    assert (tmp_path / "part1.cfg").read_text() == "v1.png\n__auto__, 12\nv4.png\n__auto__, 12\n"
    assert (tmp_path / "patch-match.cfg").read_text().count("__auto__") == 7


def test_float32_rounding_far_from_the_origin_falls_back_to_the_whole_image():
    """Open3D intersects float32 triangles from a float32 camera centre. Far from the origin that rounding moves the
    projected box by pixels, so the window must not cut off a hit the whole-image cast finds (Sol's review)."""
    from scanforge_server.handheld.recon.render import MeshRenderer

    x = 100_000_000.0
    v = np.array([[x + 3, -50, 1], [x + 200, -50, 1], [x + 3, 200, 1], [x + 200, 200, 1]], float) * [1, 0.01, 1]
    f = np.array([[0, 1, 2], [1, 3, 2]])
    r = MeshRenderer(v, f)
    K = np.array([[100.0, 0, 0], [0, 100.0, 50], [0, 0, 1]])
    T = np.eye(4)
    T[0, 3] = -x
    assert r._window(K, T, 160, 120) == (0, 0, 160, 120)


def test_equivalent_stereo_settings_keep_one_fingerprint():
    from scanforge_server.handheld.recon import mvs as M

    legacy = M._settings(M.MvsConfig(window_step=1, geometric_iterations=None))
    assert M._settings(M.MvsConfig(window_step=1, geometric_iterations=5, iterations=5)) == legacy
