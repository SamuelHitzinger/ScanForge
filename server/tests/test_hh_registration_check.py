"""Registration consistency of a route result: depth under each pose against the surface."""
import numpy as np
from PIL import Image
import trimesh

from scanforge_server.handheld.poses.registration_check import registration_consistency


def sphere_frames(root, count=12, radius=.05, distance=.3, size=(80, 60), f=100.):
    """Depth (mm) and masks of a sphere at the object origin seen from ``distance``; T_CO = translation."""
    w, h = size
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.]])
    for folder in ("depth", "masks"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(u - K[0, 2]) / f, (v - K[1, 2]) / f, np.ones_like(u, float)], -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    centre = np.array([0, 0, distance])
    b = rays @ centre
    disc = b ** 2 - (centre @ centre - radius ** 2)
    hit = disc > 0
    t = np.where(hit, b - np.sqrt(np.clip(disc, 0, None)), 0)
    depth = (t * rays[..., 2] * 1000).astype(np.uint16) * hit
    poses = {}
    for fid in range(count):
        Image.fromarray(depth.astype(np.uint16)).save(root / f"depth/f_{fid:06d}.png")
        Image.fromarray((hit * 255).astype(np.uint8)).save(root / f"masks/f_{fid:06d}.png")
        T = np.eye(4)
        T[:3, 3] = centre
        poses[fid] = T
    return K, poses


def test_consistent_poses_agree_and_a_shifted_block_is_a_disagreeing_run(tmp_path):
    K, poses = sphere_frames(tmp_path / "seq")
    mesh_path = tmp_path / "sphere.obj"
    trimesh.creation.icosphere(subdivisions=4, radius=.05).export(mesh_path)
    good = registration_consistency(mesh_path, tmp_path / "seq", poses, K)
    assert good["status"] == "consistent" and good["agreeing_fraction"] == 1 and good["median_mm"] < 2
    shifted = {fid: P.copy() for fid, P in poses.items()}
    for fid in range(4, 9):
        shifted[fid][:3, 3] += [.03, 0, 0]  # these frames registered 30 mm off
    bad = registration_consistency(mesh_path, tmp_path / "seq", shifted, K)
    assert bad["status"] == "inconsistent" and bad["agreeing_fraction"] == round(7 / 12, 3)
    assert bad["longest_disagreeing_run"] == 5 and bad["longest_disagreeing_span"] == [4, 8]


def test_frames_without_depth_are_unmeasured(tmp_path):
    (tmp_path / "seq").mkdir()
    mesh_path = tmp_path / "sphere.obj"
    trimesh.creation.icosphere(radius=.05).export(mesh_path)
    assert registration_consistency(mesh_path, tmp_path / "seq", {0: np.eye(4)}, np.eye(3))["status"] == "unmeasured"
