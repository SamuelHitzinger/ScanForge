"""A static reference: something other than the object that tells where the camera was.

The object's own pixels pose the camera relative to the object, and that is all a turned,
hand-held object offers. Whatever stands still behind or under it tells more: where the camera
was in the room, in every frame, independently of the object. Two things can serve as that
reference, and both are handed on in the same shape:

``board``       a printed fiducial board in view (``fiducial.py``): exact and metric from its
                known geometry, one pose per frame in which enough of it is seen;
``background``  the static scene behind the object (``room.py``): a sparse pose solve of the
                background label, checked against the phone's gyro and scaled by the depth sensor.

A reference pose is ``T_CR``: reference frame -> camera (OpenCV axes), like ``T_CO`` of the object
solve. What the two say together is in ``room.relate``: wherever the object keeps one rigid
relation to the reference (it stands on the board, lies on the table, is fixed to a carrier
plate), its pose follows from the reference alone; where it does not, it was moved.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ReferenceTrack:
    source: str                                   # "board" | "background"
    poses: dict[int, np.ndarray]                  # frame id -> T_CR (4x4): reference -> camera
    metric: bool                                  # translations are metres (else arbitrary units of one solve)
    quality: dict[int, dict] = field(default_factory=dict)   # frame id -> e.g. {"rms_px", "points"}
    stats: dict = field(default_factory=dict)     # how it was made and checked (goes into the report)
    # Whether the reference itself stood still in the room is a separate question from what it is: a
    # board on the table does, a carrier plate turned in the hand does not, and the gyro can vouch
    # for the first only. "room_fixed" | "moving" | "unknown" (stats says how it was judged).
    kind: str = "unknown"

    def centres(self, frame_ids=None) -> dict[int, np.ndarray]:
        """Camera centres in the reference frame."""
        ids = sorted(self.poses) if frame_ids is None else [i for i in frame_ids if i in self.poses]
        return {i: -self.poses[i][:3, :3].T @ self.poses[i][:3, 3] for i in ids}
