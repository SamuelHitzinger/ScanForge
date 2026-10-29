"""Deterministic identity tests; no downloaded models or GPU required."""
import cv2
import numpy as np

from scanforge_server.handheld.identity import Candidate, IdentityTracker, Observation, IDENTITY_CONFIG, local_similarity


def observation(frame, *, other=False, depth=.4, area=.15, quality=.95):
    return Observation(frame, frame * .1, area, np.array([0., 1.] if other else [1., 0.]),
                       np.array([0., 1.] if other else [1., 0.]),
                       np.empty((0, 2)), None, depth, .01, quality, 0.5)


def tracker():
    tr = IdentityTracker()
    tr.anchor(observation(0))
    tr.add_negative(observation(0, other=True))
    return tr


def test_distractor_swap_is_rejected_without_memory_update():
    tr = tracker()
    before = tr.memory_ids
    row = tr.step([Candidate('wrong', observation(1, other=True))], frame_id=1)
    assert row['identity_status'] == 'lost'
    assert tr.memory_ids == before
    assert row['scores']['reason'] in ('negative_margin', 'below_low')


def test_missing_depth_is_neutral_and_depth_can_only_veto():
    tr = tracker()
    row = tr.step([Candidate('target', observation(1, depth=None))], frame_id=1)
    assert row['identity_status'] == 'tracking'
    assert row['scores']['depth_veto'] is False
    row = tr.step([Candidate('target', observation(2, depth=2.))], frame_id=2)
    assert row['identity_status'] == 'lost'
    assert row['scores']['depth_veto'] is True


def textured_observation(frame, *, offset=0.):
    from dataclasses import replace
    rng = np.random.default_rng(7)
    xyz = rng.uniform([-.8, -.6, 2.], [.8, .6, 4.], (50, 3))
    xyz += [frame * .01, 0, 0]
    xy = xyz[:, :2] / xyz[:, 2:] * 500 + [250 + offset, 250]
    return replace(observation(frame), xy=(xy - xy.min(0)) / np.ptp(xy, axis=0),
                   pixel_xy=xy, image_size=(1000, 500),
                   descriptors=rng.normal(size=(50, 128)).astype(np.float32))


def test_reacquisition_requires_margin_and_consecutive_confirmation():
    tr = tracker()
    tr.anchor(textured_observation(0))
    tr.step([], frame_id=1)
    row = tr.step([Candidate('a', observation(2)), Candidate('b', observation(2))], frame_id=2)
    assert row['identity_status'] == 'uncertain'
    assert row['scores']['runner_up_margin'] == 0
    for fid in range(3, 3 + IDENTITY_CONFIG['confirm_frames']):
        row = tr.step([Candidate('a', textured_observation(fid))], frame_id=fid)
        if fid < 2 + IDENTITY_CONFIG['confirm_frames']:
            assert row['identity_status'] == 'reacquire_pending'
            assert tr.memory_ids == (0, 0)
    assert row['identity_status'] == 'tracking'
    assert row['tracklet_id'] != 't0'


def test_reverse_reacquisition_requires_the_same_local_and_spatial_confirmation():
    tr = IdentityTracker()
    tr.anchor(textured_observation(9))
    tr.step([], frame_id=8)
    for fid in (7, 6, 5):
        row = tr.step([Candidate('target', textured_observation(fid))], frame_id=fid)
    assert row['identity_status'] == 'tracking'
    assert tr.memory_ids == (9,)  # pending proposals never enter appearance memory


def test_verified_target_points_require_local_support_and_spatial_continuity():
    from scanforge_server.handheld.identity import verified_target_points
    current, trusted = textured_observation(2), textured_observation(1)
    points = verified_target_points(current, trusted)
    assert len(points) == 50
    assert np.allclose(points, current.pixel_xy)
    assert verified_target_points(textured_observation(2, offset=300), trusted) == []
    assert verified_target_points(observation(2), trusted) == []


def test_reacquisition_without_local_evidence_never_confirms_alternating_candidates():
    tr = tracker()
    tr.step([], frame_id=1)
    for fid, key in enumerate(('left', 'right', 'left'), 2):
        row = tr.step([Candidate(key, observation(fid))], frame_id=fid)
        assert row['identity_status'] != 'tracking'
        assert row['scores']['reason'] == 'insufficient_local_evidence'
        assert tr.pending_count == 0
    assert tr.memory_ids == (0,)


def test_reacquisition_requires_spatial_association_even_with_matching_texture():
    tr = IdentityTracker()
    tr.anchor(textured_observation(0))
    tr.step([], frame_id=1)
    for fid, offset in enumerate((0., 600., 0.), 2):
        obs = textured_observation(fid, offset=offset)
        assert local_similarity(obs, tr.seeds[0])['status'] == 'verified'
        row = tr.step([Candidate('reused-proposal-key', obs)], frame_id=fid)
        assert row['identity_status'] == 'reacquire_pending'
        assert tr.pending_count == 1


def test_reacquisition_insufficient_pair_correspondences_reset_confirmation():
    from dataclasses import replace
    tr = IdentityTracker()
    tr.anchor(textured_observation(0))
    # Both candidates match an immutable seed, but not one another.
    other = replace(textured_observation(0), descriptors=np.random.default_rng(88).normal(size=(50, 128)).astype(np.float32))
    tr.anchor(other)
    tr.step([], frame_id=1)
    for fid in range(2, 5):
        obs = textured_observation(fid)
        if fid == 3:
            obs = replace(obs, descriptors=other.descriptors)
        assert tr.step([Candidate('a', obs)], frame_id=fid)['identity_status'] == 'reacquire_pending'
        assert tr.pending_count == 1


def test_ambiguous_disappearance_requires_review():
    tr = tracker()
    tr.step([], frame_id=1, ambiguous=True)
    assert tr.finish()['status'] == 'needs_review'
    assert tr.status == 'needs_review'


def test_rotating_silhouette_area_only_blocks_gallery_not_identity():
    from dataclasses import replace
    tr = IdentityTracker({'memory_every': 1, 'gallery_novelty': .01})
    tr.anchor(observation(0))
    row = tr.step([Candidate('target', replace(observation(1, area=.23), patch=np.array([.98, .199])))], frame_id=1)
    assert row['identity_status'] == 'tracking'
    assert not row['scores']['area_ok']
    assert tr.memory_ids == (0,)


def test_local_evidence_diagnostics_distinguish_missing_features_from_verified_match():
    tr = IdentityTracker()
    tr.anchor(textured_observation(0))
    verified = tr.score(textured_observation(1))
    assert verified['local_evidence']['positive'][0]['status'] == 'verified'
    assert verified['local_evidence']['positive'][0]['inliers'] >= 40
    missing = tr.score(observation(2))
    assert missing['local_feature_count'] == 0
    assert missing['local_evidence']['positive'][0]['status'] == 'insufficient'


def test_unmeasured_iou_never_updates_gallery():
    from dataclasses import replace
    tr = IdentityTracker({'memory_every': 1, 'gallery_novelty': .01})
    tr.anchor(observation(0))
    row = tr.step([Candidate('target', replace(observation(1, quality=None), patch=np.array([.98, .199])))], frame_id=1)
    assert row['identity_status'] == 'tracking'
    assert tr.memory_ids == (0,)


def test_too_few_local_matches_are_insufficient_not_different():
    result = local_similarity(observation(0), observation(1), IDENTITY_CONFIG)
    assert result['score'] is None
    assert result['status'] == 'insufficient'


def test_seed_exemplars_are_immutable_and_owned():
    tr = IdentityTracker()
    seed = observation(0)
    tr.anchor(seed)
    seed.patch[:] = 0
    assert np.allclose(tr.seeds[0].patch, [1, 0])
    assert not tr.seeds[0].patch.flags.writeable


def test_fundamental_ransac_requires_spread_and_handles_nonplanar_motion():
    from dataclasses import replace
    rng = np.random.default_rng(7)
    xyz = rng.uniform([-.8, -.6, 2.], [.8, .6, 4.], (50, 3))
    p = xyz[:, :2] / xyz[:, 2:] * 500 + 250
    q3 = xyz + [.3, .02, .1]
    q = q3[:, :2] / q3[:, 2:] * 500 + 250
    desc = rng.normal(size=(50, 128)).astype(np.float32)
    def obs(fid, xy):
        span = np.ptp(xy, axis=0)
        return replace(observation(fid), xy=(xy - xy.min(0)) / span, pixel_xy=xy,
                       descriptors=desc.copy(), image_size=(500, 500))
    score = local_similarity(obs(0, p), obs(1, q))
    assert score['status'] == 'verified' and score['inliers'] >= 40
    narrow = replace(obs(1, q), xy=np.full((50, 2), .5))
    assert local_similarity(obs(0, p), narrow)['status'] == 'insufficient'


def _bar(shape, centre, length, width, angle_deg):
    mask = np.zeros(shape, np.uint8)
    box = cv2.boxPoints(((float(centre[0]), float(centre[1])), (float(length), float(width)), float(angle_deg)))
    cv2.fillPoly(mask, [np.round(box).astype(np.int32)], 1)
    return mask.astype(bool)


def _uniform_observation(fid, mask):
    from scanforge_server.handheld.identity import extract_observation
    rgb = np.zeros((*mask.shape, 3), np.uint8)
    rgb[mask] = [180, 70, 30]
    return extract_observation(fid, fid * .1, rgb, mask, np.array([1., 0.]))


def test_rotating_moving_silhouette_is_tracked_but_touching_merge_is_uncertain():
    """A merge with a touching look-alike is caught without restoring the area veto."""
    shape = (240, 320)
    tr = IdentityTracker()
    tr.anchor(_uniform_observation(0, _bar(shape, (120, 120), 80, 24, 0)))
    # Rotation (20 degrees per frame), a flat face turning towards the camera (+50 %
    # area) and a 30 px translation are in-envelope motion of the same silhouette.
    for fid, mask in enumerate([_bar(shape, (120, 120), 80, 24, 20), _bar(shape, (120, 120), 80, 36, 40),
                                _bar(shape, (150, 120), 80, 36, 40)], 1):
        row = tr.step([Candidate('propagation', _uniform_observation(fid, mask))], frame_id=fid)
        assert row['identity_status'] == 'tracking', row['scores']
        assert row['scores']['continuity']['measured'] and row['scores']['continuity']['ok']
    before_areas, before_memory = list(tr.areas), tr.memory_ids
    merged = _bar(shape, (150, 120), 80, 36, 40) | _bar(shape, (215, 120), 60, 50, 0)
    assert cv2.connectedComponents(merged.astype(np.uint8))[0] == 2  # background + one touching region
    row = tr.step([Candidate('propagation', _uniform_observation(4, merged))], frame_id=4)
    assert row['identity_status'] == 'uncertain'
    assert row['scores']['reason'] == 'continuity'
    assert row['scores']['continuity']['novel_fraction'] > IDENTITY_CONFIG['continuity_max_novel_fraction']
    # A failed frame's area never enters the gallery median window, nor memory.
    assert list(tr.areas) == before_areas and tr.memory_ids == before_memory


def test_missing_silhouette_is_no_continuity_evidence():
    tr = tracker()
    row = tr.step([Candidate('target', observation(1))], frame_id=1)
    assert row['identity_status'] == 'tracking'
    assert row['scores']['continuity'] == {'measured': False, 'ok': True, 'novel_fraction': None}


def test_anchor_vetoes_implausible_depth_spread():
    from dataclasses import replace
    tr = IdentityTracker()
    row = tr.anchor(replace(observation(0), depth_spread=IDENTITY_CONFIG['depth_max_spread_m'] * 2))
    assert row['identity_status'] == 'lost'
    assert row['scores']['reason'] == 'depth_veto' and row['scores']['depth_veto'] is True
    assert tr.memory_ids == ()


def test_new_identity_settings_default_for_stored_configs_and_are_validated():
    import pytest
    from scanforge_server.handheld.identity import config_with
    stored = {k: v for k, v in IDENTITY_CONFIG.items()
              if k not in ('continuity_band_ratio', 'continuity_max_novel_fraction', 'seed_extent_ratio')}
    cfg = config_with(stored)
    assert cfg['continuity_band_ratio'] == IDENTITY_CONFIG['continuity_band_ratio']
    assert cfg['seed_extent_ratio'] == IDENTITY_CONFIG['seed_extent_ratio']
    for bad in ({'continuity_band_ratio': 0}, {'continuity_max_novel_fraction': 0},
                {'continuity_max_novel_fraction': 1.5}, {'seed_extent_ratio': .9}):
        with pytest.raises(ValueError):
            config_with(bad)


def test_calibration_status_requires_a_matching_freeze_certificate_not_a_label():
    from scanforge_server.handheld.experiments import gates
    from scanforge_server.handheld.identity import calibration_status, config_with
    raw = {'tau_hi': .8}
    payload = {'version': 1, 'config': config_with(raw), 'dev': ['a'], 'eval': ['b'], 'real_test_set': None}
    certificate = {'payload': payload, 'freeze': {'config_sha256': gates.digest(payload)}}
    assert calibration_status(config_with(raw), certificate) == 'frozen'
    assert calibration_status(config_with(raw)) == 'provisional'
    assert calibration_status(config_with({**raw, 'calibration': 'frozen'})) == 'provisional'
    assert calibration_status(config_with({'tau_hi': .9}), certificate) == 'provisional'
    tampered = {'payload': {**payload, 'eval': ['c']}, 'freeze': certificate['freeze']}
    assert calibration_status(config_with(raw), tampered) == 'provisional'
    assert calibration_status(config_with(raw), {'payload': payload, 'freeze': None}) == 'provisional'


def test_gallery_adds_only_diverse_high_quality_tracking_observations():
    from dataclasses import replace
    tr = IdentityTracker({'memory_every': 2, 'gallery_novelty': .01})
    tr.anchor(observation(0))
    for fid in (1, 2):
        obs = replace(observation(fid), patch=np.array([.98, .199]))
        assert tr.step([Candidate('target', obs)], frame_id=fid)['identity_status'] == 'tracking'
    assert tr.memory_ids == (0, 2)
    assert tr.events[-1]['memory_change'] == 'gallery_add'
    tr.step([], frame_id=3)
    for fid in (4, 5):
        tr.step([Candidate('target', observation(fid))], frame_id=fid)
    assert tr.memory_ids == (0, 2)
