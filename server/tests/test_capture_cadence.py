import numpy as np
import pytest

from scanforge_server.handheld.capture_cadence import cadence, capture_cadence
from scanforge_server.handheld.bundle import _gaps


def test_jittered_double_slots_and_legacy_unchanged():
    t = np.r_[0., np.cumsum([1/30, 1/30, 2/30-1e-10, 1/30, 2/30+1e-10, 1/30])]
    got = cadence(t, 30)
    assert got['slot_model']['gap_intervals'] == 2
    assert got['slot_model']['inferred_missing_slots'] == 2
    assert got['median_interval_fps'] == pytest.approx(30)
    assert got['effective_fps'] == pytest.approx(22.5)
    assert _gaps(t.tolist(), list(range(len(t))))['count'] == 1


def test_variable_rate_off_grid_and_explicit_fixed_cadence_assumption():
    t = np.r_[0., np.cumsum([1/30, .05, .044, 1/15, 1/30])]
    got = cadence(t, 30)['slot_model']
    assert got['off_grid_intervals'] == 2
    assert got['inferred_missing_slots'] == 1  # 15 fps may mimic one missing 30 fps slot
    assert 'variable rate' in got['interpretation']
    vfr = cadence([0, .033, .099, .149], 30, [.033, .066, .05, .05])['slot_model']
    assert vfr['variable_sample_durations']
    assert vfr['inferred_missing_slots'] == vfr['off_grid_intervals'] == 0
    assert vfr['expected_slots'] == 3


def test_discontinuities_and_boundaries():
    got = cadence([10., 10+1/30, 11., 11+1/30, 11+1/30, 9., 9+1/30], 30)
    assert got['effective_fps'] is None
    assert got['segmented_effective_fps'] == pytest.approx(30)
    assert got['discontinuity_intervals'] == 1
    assert got['nonincreasing_intervals'] == 2
    assert got['slot_model']['inferred_missing_slots'] == 0
    assert cadence([10, 10+1/30], 30)['slot_model']['inferred_missing_slots'] == 0
    assert cadence([])['effective_fps'] is None
    assert cadence([1])['slot_model']['gap_intervals'] is None
    assert cadence([0, float('nan'), 1], 30)['effective_fps'] is None
    assert cadence([0, .1, .2, .3])['slot_model']['source'] == 'observed_positive_median'


def test_flags_absence_and_phase_timestamp_semantics():
    class FakeBundle:
        manifest = {'rgb_format': {'fps': 30, 'locks': {'t_verified': 1.}}, 'stats': {'depth_source_dropped': 1}}
        depth_format = {'fps': 30}
        phases = [{'name': 'settle', 't0': 0., 't1': 1.}, {'name': 'scan', 't0': 1., 't1': 2.}]
        frames = [dict(id=0, seg=0, t_rgb=.99, chunk=0, t_depth=1., depth_sync_state='delivered'),
                  dict(id=1, seg=0, t_rgb=1., depth_sync_state='nil_synchronized_data'),
                  dict(id=2, depth_sync_state='flagged_drop', rgb_storage_state='encoder_rejected'),
                  dict(id=3, seg=0, t_rgb=2.)]
        def depth_frames(self):
            return [f for f in self.frames if 'chunk' in f]
    got = capture_cadence(FakeBundle())
    scan = got['post_verified_lock_scan'][0]
    assert scan['rgb']['samples'] == scan['depth']['samples'] == 1
    assert scan['timestamp_pairing']['paired_rgb_samples'] == 1  # different callback rows
    assert got['recorded_states']['depth'] == dict(nil_synchronized_data=1, flagged_source_drops=1, state_not_recorded=1,
        all_states={'delivered':1, 'nil_synchronized_data':1, 'flagged_drop':1, 'not_recorded':1})
    assert got['recorded_states']['rgb']['encoder_rejected'] == 1
    assert got['recorded_states']['manifest_source_writer_counts']['rgb_writer_dropped'] is None


@pytest.mark.parametrize('rgb_format', ['invalid', ['not_a_mapping'], {'locks':'invalid'}, {'locks':{'t_verified':True}}])
def test_optional_metadata_cannot_make_diagnostic_raise(tmp_path, rgb_format):
    from scanforge_server.handheld.bundle import Bundle
    b = Bundle(tmp_path, {'rgb_format':rgb_format,'phases':[{'name':'scan','t0':0,'t1':2}]}, [])
    got = capture_cadence(b)
    assert got['status'] == 'complete'
    assert got['post_verified_lock_scan'] == []
    assert got['whole']['rgb']['effective_fps'] is None


def test_invalid_timestamp_sync_states_are_counted(tmp_path):
    from scanforge_server.handheld.bundle import Bundle
    b = Bundle(tmp_path, {}, [dict(id=0,depth_sync_state='unusable_invalid_timestamp'),dict(id=1,depth_sync_state=42)])
    got = capture_cadence(b)
    assert got['recorded_states']['depth']['all_states'] == {'unusable_invalid_timestamp':1,'invalid_metadata':1}
