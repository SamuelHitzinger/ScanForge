"""Check numerical meaning of the bounded diagnostic, never a production pose test."""
import numpy as np
import cv2

from scripts.capture_pose_support import pnp


def test_local_pnp_direction_scale_and_withheld_matches():
    rng = np.random.default_rng(6)
    points = rng.uniform([-.05,-.04,.2],[.05,.04,.35], (120,3))
    rotation = cv2.Rodrigues(np.array([.02,-.01,.03]))[0]
    translation = np.array([.005,-.003,.01])
    transformed = points@rotation.T+translation
    target = transformed[:,:2]/transformed[:,2:]
    target += rng.normal(0,.1/1400,target.shape)
    # These are held out: changing them must not change the fitted transform.
    report, pose = pnp(points,target,1400)
    assert report['held_out'] == 30 and report['training'] == 90
    assert report['held_out_error_common_native_px']['median'] < .3
    assert np.linalg.norm(pose[0]-rotation) < .003
    assert np.linalg.norm(pose[1]-translation) < .001
    changed = target.copy(); changed[::4] += .01
    worse, unchanged = pnp(points,changed,1400)
    np.testing.assert_array_equal(unchanged[0],pose[0])
    np.testing.assert_array_equal(unchanged[1],pose[1])
    assert worse['held_out_error_common_native_px']['median'] > 10


def test_minimal_correspondences_never_become_valid_global_poses():
    report, pose = pnp(np.zeros((12,3)),np.zeros((12,2)),1400)
    assert pose is None
    assert report['status'] == 'insufficient_depth_matches'
