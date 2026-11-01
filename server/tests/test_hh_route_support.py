"""keep_supported (scripts/bundlesdf/scanforge_route.py): only the object's surface goes on to texturing."""
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'bundlesdf'))
from scanforge_route import keep_supported  # noqa: E402


def test_far_debris_and_small_islands_are_removed_and_the_object_kept(capsys):
    sc = 6.4                                   # normalised space: metres x sc_factor
    duck = trimesh.creation.icosphere(subdivisions=3, radius=.04 * sc)
    cloud = duck.sample(3000, seed=0)          # the object's own depth points
    debris = [trimesh.creation.icosphere(subdivisions=1, radius=.01 * sc).apply_translation(c)
              for c in np.random.default_rng(0).uniform(-.8, .8, (40, 3))]
    debris = [d for d in debris if np.linalg.norm(d.centroid) > .08 * sc]
    mesh = trimesh.util.concatenate([duck, *debris])
    kept = keep_supported(mesh, cloud, sc)
    assert len(kept.faces) == len(duck.faces)
    assert np.allclose(kept.extents, duck.extents, atol=1e-6)
    assert 'SCANFORGE_SUPPORT' in capsys.readouterr().out


def test_nothing_near_the_object_points_keeps_the_mesh():
    sc = 6.4
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=.04 * sc)
    far_cloud = np.full((100, 3), 5.)
    assert keep_supported(mesh, far_cloud, sc) is mesh
