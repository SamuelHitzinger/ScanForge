"""Point/box mapping between raw sensor pixels and upright images must agree with the array
rotation used for masks, for every EXIF orientation we support (iPhone portrait photos are 6)."""
import numpy as np
import pytest
from PIL import Image, ImageOps

from scanforge_server.pipeline.segment import raw_pt_to_upright, to_raw, to_upright, upright_pt_to_raw


@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_points_follow_pixels(orientation):
    w, h = 40, 30
    raw = np.zeros((h, w), dtype=np.uint8)
    x, y = 7, 21
    raw[y, x] = 255
    up = to_upright(raw, orientation)
    uy, ux = np.argwhere(up == 255)[0]
    # pixel centres: raw (x+0.5, y+0.5) must map onto upright (ux+0.5, uy+0.5)
    mapped = raw_pt_to_upright(np.array([x + 0.5, y + 0.5]), orientation, w, h)
    assert np.allclose(mapped, [ux + 0.5, uy + 0.5])
    back = upright_pt_to_raw(mapped, orientation, w, h)
    assert np.allclose(back, [x + 0.5, y + 0.5])
    assert np.array_equal(to_raw(up, orientation), raw)


@pytest.mark.parametrize("orientation", [3, 6, 8])
def test_matches_pillow_exif_transpose(orientation):
    rng = np.random.default_rng(orientation)
    raw = rng.integers(0, 255, (30, 40, 3), dtype=np.uint8)
    im = Image.fromarray(raw)
    exif = im.getexif()
    exif[274] = orientation
    im.info["exif"] = exif.tobytes()
    im = Image.open(_roundtrip(im, exif))
    pil_up = np.asarray(ImageOps.exif_transpose(im))
    assert np.array_equal(to_upright(np.asarray(im), orientation), pil_up)


def _roundtrip(im, exif):
    import io
    buf = io.BytesIO()
    im.save(buf, format="PNG", exif=exif.tobytes())
    buf.seek(0)
    return buf
