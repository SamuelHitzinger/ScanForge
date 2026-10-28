"""Pose back-ends for handheld scans (plan §3, IMPL §6). Every back-end writes the same output
contract (`contract.py`): per-frame object->camera poses T_CO, components, units and scale
status, the intrinsics used, and a COLMAP export for the dense stages. `metrics.py` scores a
result against ground truth (E1)."""
from .contract import Component, FramePose, Points, PoseContractError, PoseResult  # noqa: F401
