"""Handheld pose contract v1.1 (plan §3, IMPL §6/§11).

Build PoseResult/Component/FramePose with one common PINHOLE camera. Backend adapters use
from_colmap/to_colmap/colmap_points/reprojection_check. Geomcheck uses component_scale and
change_gauge; its provisional scale is not an export calibration certificate.

Runner example (root = job_dir / 'poses')::

    path = write_revision(result, root, input_fingerprint=input_hashes,
                          model_revisions=model_versions, code_version=code_revision,
                          artifacts={'colmap/0/cameras.txt': camera_path, ...})
    write_selected(root, result.backend['name'], result.revision, component,
                   pass_number=1, manual=False)
    selected = read_selected(root)
    result = read_revision(root, selected['backend'], selected['revision'])
    frames = result.component_frames(selected['component'])
    geometry_dir = revision_path(root, selected['backend'], selected['revision']).parent

All paths take the poses directory, never the job directory. Include geometry and COLMAP
files in artifacts. resolve_selected(root) is the convenience full-PoseResult resolver.
read_revision(root, backend) follows current.json, with a legacy poses.json fallback only
when current.json is absent. Publication never changes selection automatically.
"""
from .contract import (  # noqa: F401
    Component, FramePose, Points, PoseContractError, PoseResult, backend_block,
    change_gauge, colmap_points, config_hash, from_colmap, pose_output_digest,
    read_revision, read_selected, reprojection_check, resolve_selected, revision_id,
    revision_path, to_colmap, write_revision, write_selected,
)
from .metrics import transition_metrics  # noqa: F401
