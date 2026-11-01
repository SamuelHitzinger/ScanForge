"""Fast-tier cases: short real slices with expected presence (docs/PIPELINE-ROBUSTNESS-PLAN.md).

Expected presence is annotated by eye from the frames (overlay grids of the reviewed revisions)
and, where it exists, the hand-checked GT of the duck job (%TEMP%/sf-seg/gt). Intervals are
inclusive frame-id ranges. ``hand_view``: a hand is somewhere in view (detector calls there are
allowed, an occluder label is optional); ``hand_hold``: the hand holds or covers the object (the
occluder must be found). Every other frame is hand-free: no detector call, no occluder pixel.
``object_absent``: the object is not visible; ``object_unknown``: partial or ambiguous, not scored.
"""
from __future__ import annotations

DUCK = '20261031-012757-6ba849'
REC2 = '20261101-012908-c52ec0'
REFERENCE = {DUCK: 'd30b6e7339229c22', REC2: '379b8d0544de06c2'}

REAL_CASES = [
    {'name': 'duck_start', 'job': DUCK, 'first': 0, 'last': 289, 'seed': 196,
     'covers': 'covered lens, background only, no object at the start, object entering cut by the border, '
               'a hand pushing it in, lying on the sheet',
     'object_absent': [[0, 76]], 'object_unknown': [[77, 86]],
     'hand_view': [[88, 118]], 'hand_hold': []},
    {'name': 'duck_pickup', 'job': DUCK, 'first': 893, 'last': 1108, 'seed': 929,
     'covers': 'lying on the sheet, the hand comes in and picks it up, turned in the hand',
     'object_absent': [], 'object_unknown': [],
     'hand_view': [[930, 975]], 'hand_hold': [[976, 1108]]},
    {'name': 'rec2_start', 'job': REC2, 'first': 0, 'last': 277, 'seed': 74,
     'covers': 'underexposed first frame, lying on the sheet, a resting hand at the border that never '
               'touches it, then no hand at all',
     'object_absent': [], 'object_unknown': [[0, 3]],
     'hand_view': [[0, 62]], 'hand_hold': []},
    {'name': 'rec2_pickup', 'job': REC2, 'first': 252, 'last': 470, 'seed': 252,
     'covers': 'no hand, the hand enters and picks the object up, turned in the hand',
     'object_absent': [], 'object_unknown': [],
     'hand_view': [[286, 305]], 'hand_hold': [[306, 470]]},
    {'name': 'rec2_inhand', 'job': REC2, 'first': 830, 'last': 1000, 'seed': 878,
     'covers': 'turned in the hand: the frames the user had to tap (847-888)',
     'object_absent': [], 'object_unknown': [],
     'hand_view': [], 'hand_hold': [[830, 1000]]},
]


def in_ranges(fid, ranges):
    return any(a <= fid <= b for a, b in ranges)
