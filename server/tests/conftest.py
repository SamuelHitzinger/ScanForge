"""Shared test defaults."""
import pytest


@pytest.fixture(autouse=True)
def classic_handheld_route_by_default(monkeypatch):
    """New handheld jobs default to the BundleSDF route (settings.handheld_route). Most tests
    describe the classic route's stages, so they create classic jobs; BundleSDF-route tests
    pass hh_route="bundlesdf" or restore the setting explicitly."""
    # Some tests re-import scanforge_server (fresh settings): set the environment default too.
    monkeypatch.setenv("SCANFORGE_HH_ROUTE", "classic")
    from scanforge_server.config import settings
    monkeypatch.setattr(settings, "handheld_route", "classic")
