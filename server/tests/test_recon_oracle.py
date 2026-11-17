"""The oracle-pose / oracle-mask harness (scripts/recon/evaluation_inputs.py): truth replaces an input,
never an observation, and its hooks cannot outlive the run they were set for."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from scanforge_server.handheld.recon import gt_eval, pipeline, sfm as F

path = Path(__file__).resolve().parents[1] / "scripts/recon/evaluation_inputs.py"
spec = importlib.util.spec_from_file_location("evaluation_inputs", path)
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)


def test_oracle_poses_join_by_id_and_must_be_metric_and_rigid(tmp_path):
    path = tmp_path / "poses.json"
    a, b = np.eye(4), np.eye(4)
    a[0, 3], b[0, 3] = .1, .2
    rows = [{"id": 90, "T_CO": b.ravel().tolist()}, {"id": 7, "T_CO": a.ravel().tolist()}]
    path.write_text(json.dumps({"frames": rows}))
    poses = E.read_oracle_poses(path, [7, 90], units="m")
    assert poses[7][0, 3] == .1 and list(poses) == [7, 90]
    with pytest.raises(ValueError, match="metres"):
        E.read_oracle_poses(path, [7], units="mm")
    with pytest.raises(ValueError, match="Missing"):
        E.read_oracle_poses(path, [8], units="m")
    path.write_text(json.dumps({"frames": rows + rows[:1]}))
    with pytest.raises(ValueError, match="Duplicate"):
        E.read_oracle_poses(path, [7], units="m")
    sheared = a.copy()
    sheared[0, 1] = 0.3
    path.write_text(json.dumps({"frames": [{"id": 7, "T_CO": sheared.ravel().tolist()}]}))
    with pytest.raises(ValueError, match="rigid"):
        E.read_oracle_poses(path, [7], units="m")


def three_views():
    K = np.array([[100., 0, 50], [0, 100., 50], [0, 0, 1]])
    pts = np.array([[-.02, -.02, .3], [.02, -.02, .3], [-.02, .02, .31], [.02, .02, .29]])
    poses, observations = {}, {}
    for fid, x in [(8, -.03), (11, 0), (44, .03)]:
        T = np.eye(4)
        T[0, 3] = -x
        poses[fid] = T
        cam = pts @ T[:3, :3].T + T[:3, 3]
        uv = cam @ K.T
        observations[fid] = (uv[:, :2] / uv[:, 2:], np.arange(4))
    return K, pts, poses, observations


def test_truth_replaces_the_poses_not_the_observed_pixels_or_points():
    K, pts, poses, observations = three_views()
    # The template's own points are in other units and wrong; only its pixel tracks are used.
    template = F.SfmResult((100, 100), K, poses, pts * 100, np.ones(4) * 99, observations)
    solved = E.oracle_solve(template, poses)
    np.testing.assert_allclose(solved.points, pts, atol=1e-10)
    assert solved.point_error_px.max() < 1e-10 and solved.stats["diagnostic_oracle_poses"]
    template.observations[8][0][:] += 40                # tracks that do not fit the true poses abstain
    with pytest.raises(ValueError, match="too few compatible"):
        E.oracle_solve(template, poses)


def test_hooks_are_undone_after_a_failure_and_keep_the_route():
    K, pts, poses, observations = three_views()
    injected = F.SfmResult((100, 100), K, poses, pts, np.zeros(4), observations)
    before = (F.select_frames, pipeline.stationary.solve_poses, pipeline.stationary.object_poses,
              pipeline.S.metric_scale)
    with pytest.raises(RuntimeError):
        with E.diagnostic_inputs([9, 17, 21], injected, route="object"):
            assert F.select_frames(None, None, None) == [9, 17, 21]
            assert pipeline.S.metric_scale(None, None)["metres_per_unit"] == 1
            solved, record = pipeline.stationary.solve_poses(None, 1, None, None)
            assert solved is injected and record["used"] == "object" and record["oracle_diagnostic"]
            # what the pipeline does to its record must not leak into the next call
            record["second_pass"] = {}
            assert "second_pass" not in pipeline.stationary.solve_poses(None, 1, None, None)[1]
            raise RuntimeError("cancel")
    assert before == (F.select_frames, pipeline.stationary.solve_poses, pipeline.stationary.object_poses,
                      pipeline.S.metric_scale)
    with pytest.raises(ValueError, match="route"):
        with E.diagnostic_inputs(None, injected, route="board"):
            pass
    with pytest.raises(ValueError, match="distinct"):
        with E.diagnostic_inputs([1, 1, 2]):
            pass


def test_completeness_is_also_reported_per_octant():
    # a cube; the estimate lacks its top face, so only the upper octants miss surface
    V = np.array([[x, y, z] for x in (0, .01) for y in (0, .01) for z in (0, .01)], float)
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    keep = [f for f in range(len(faces)) if not np.all(V[faces[f], 2] == .01)]   # drop the z = 1 cm face
    out = gt_eval.compare(V, faces[keep], V, faces, samples=20_000)
    regions = out["regional_completeness"]
    assert set(regions) == {str(i) for i in range(8)}
    lower = max(regions[str(i)]["median_mm"] for i in range(4))          # z below the centre
    upper = min(regions[str(i)]["p90_mm"] for i in range(4, 8))          # z above it
    assert lower < 1e-6 < upper
