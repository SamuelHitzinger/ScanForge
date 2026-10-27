import numpy as np
from scipy.spatial.transform import Rotation

from scanforge_server.pipeline.scale import robust_similarity, umeyama


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(30, 3))
    R = Rotation.random(random_state=1).as_matrix()
    s, t = 0.0137, np.array([0.3, -2.0, 5.0])
    dst = (s * (R @ src.T)).T + t
    s2, R2, t2 = umeyama(src, dst)
    assert abs(s2 - s) / s < 1e-9
    assert np.allclose(R2, R, atol=1e-9)
    assert np.allclose(t2, t, atol=1e-9)


def test_robust_similarity_with_outliers_and_noise():
    rng = np.random.default_rng(2)
    # camera centres on an orbit ~0.3 m (ARKit, metres) vs arbitrary COLMAP units
    ang = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    dst = np.stack([0.3 * np.cos(ang), 0.3 * np.sin(ang), 0.15 + 0.05 * np.sin(3 * ang)], 1)
    R = Rotation.random(random_state=3).as_matrix()
    s_true = 7.5  # colmap units per metre -> we fit colmap -> arkit, so expect 1/7.5
    src = (s_true * (R @ dst.T)).T + np.array([1.0, 2.0, 3.0])
    dst_noisy = dst + rng.normal(0, 0.002, dst.shape)      # 2 mm tracking noise
    dst_noisy[:5] += rng.normal(0, 0.2, (5, 3))             # 5 tracking glitches
    fit = robust_similarity(src, dst_noisy)
    assert fit is not None and fit["inliers"] >= 54
    assert abs(fit["scale"] * s_true - 1) < 0.005           # better than 0.5 %
