"""Tests use v2 defaults. GPU integrations require explicit SCANFORGE_SLOW=1."""
import os

import pytest


@pytest.fixture(autouse=True)
def _shape_prior_needs_slow(monkeypatch):
    """The reconstruction's shape prior (recon/prior.py) is on by default and runs a GPU model in its own environment
    for minutes; ordinary tests reconstruct without it unless SCANFORGE_SLOW=1."""
    if os.environ.get("SCANFORGE_SLOW") != "1":
        monkeypatch.setenv("SCANFORGE_SHAPE_PRIOR", "off")


@pytest.fixture(autouse=True)
def _colmap_matches_in_tests(monkeypatch):
    """Pose-solve tests drive a COLMAP stand-in: the in-process GPU matcher (recon/lightglue.py) is left out unless a
    test asks for it, so that the commands do not depend on the machine's GPU or COLMAP cache."""
    monkeypatch.setenv("SCANFORGE_LIGHTGLUE_ONNX", "<none>")


def pytest_configure(config):
    config.addinivalue_line("markers", "default_off: run with the shipped defaults of experiment switches (test_scan_request.py)")
