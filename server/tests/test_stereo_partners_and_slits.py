import numpy as np
import trimesh

from scanforge_server.handheld.recon import mvs as M
from scanforge_server.handheld.recon import support


def test_direction_partners_nearest_and_min_angle():
    a = np.radians(np.arange(0, 360, 10))
    centres = np.c_[np.cos(a), np.sin(a), np.zeros_like(a)]
    names = [f"v{i}" for i in range(36)]
    partners = M.direction_partners(names, centres, [0, 0, 0], 4, 15)
    assert partners["v0"] == ["v2", "v34", "v3", "v33"]          # 20 and 30 deg away, the 10 deg ones skipped
    assert M.partner_list(["v0"], M.MvsConfig(), partners) == "v0\nv2, v34, v3, v33\n"


def test_default_partner_settings_keep_old_fingerprint_keys():
    assert M.MvsConfig().partners == "directions"               # the default since 2026-12-15
    settings = M._settings(M.MvsConfig(partners="auto"))
    assert settings["partners"] == "auto" and "partner_min_deg" not in settings
    assert list(settings)[-2:] == ["partners", "each_side"]


def test_small_unseen_keeps_slits_not_large_regions():
    m = trimesh.creation.icosphere(4)
    c = m.triangles_center
    seen = np.ones(len(m.faces), bool)
    cap, slit = c[:, 2] > 0.7, c[:, 0] > 0.99
    seen[cap | slit] = False
    keep = support.small_unseen(m.vertices, m.faces, seen, 0.01)
    assert not keep[cap].any() and keep[slit].all()
    assert not support.small_unseen(m.vertices, m.faces, seen, 0.0).any()
