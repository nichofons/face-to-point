"""Geometry tests with made-up landmarks; MediaPipe is not needed."""
import numpy as np
import pytest

from face_to_point.landmarks import CHEEK_L, CHEEK_R, NOSE, NUM_LANDMARKS
from face_to_point.normalize import alignment_matrix, apply_matrix, normalize, to_original
from face_to_point.pointmap import render_pointmap


def fake_face(angle_deg=20.0, nose_right=False, seed=0):
    """Random points in an ellipse, rotated, with cheeks and nose placed."""
    rng = np.random.default_rng(seed)
    pts = np.column_stack([rng.uniform(-40, 40, NUM_LANDMARKS),
                           rng.uniform(-60, 60, NUM_LANDMARKS),
                           rng.uniform(-10, 10, NUM_LANDMARKS)])
    pts[CHEEK_L, :2] = [-45, 0]
    pts[CHEEK_R, :2] = [45, 0]
    pts[NOSE, :2] = [15 if nose_right else -15, 5]
    a = np.radians(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts[:, :2] = pts[:, :2] @ rot.T + [150, 120]
    return pts


def test_alignment_levels_cheeks():
    pts = fake_face(angle_deg=27)
    m, angle = alignment_matrix(pts)
    out = apply_matrix(m, pts)
    assert out[CHEEK_L, 1] == pytest.approx(out[CHEEK_R, 1], abs=1e-9)
    assert out[CHEEK_L, 0] < out[CHEEK_R, 0]
    assert angle == pytest.approx(27)


@pytest.mark.parametrize("flip,warp", [(False, False), (True, False), (False, True), (True, True)])
def test_normalize_frame_and_inverse(flip, warp):
    pts = fake_face(angle_deg=-15, nose_right=True)
    img = np.full((300, 300, 3), 200, np.uint8)
    out_img, out, t = normalize(img, pts, size=128, flip=flip, warp=warp)
    assert out_img.shape == (128, 128, 3)
    assert out[:, :2].min() >= -1e-9 and out[:, :2].max() <= 127 + 1e-9
    if flip:
        assert t.flipped and out[NOSE, 0] <= 63.5
    if warp:
        assert out[NOSE, 1] == pytest.approx(64)
    np.testing.assert_allclose(to_original(out, t), pts, atol=1e-6)


def test_out_of_frame_crop_is_black_not_wrapped():
    pts = fake_face(angle_deg=0)
    pts[:, 0] -= 140                      # push the face off the left edge
    img = np.full((300, 300, 3), 200, np.uint8)
    out_img, _, _ = normalize(img, pts)
    assert out_img[:, 0].max() == 0      # left column came from outside the photo


def test_pointmap_depth_and_collisions():
    pts = np.array([[10, 10, 5.0], [10, 10, -5.0], [20, 30, 0.0]])
    pmap, info = render_pointmap(pts, size=64)
    assert info == {"points": 3, "drawn": 2, "collisions": 1, "off_frame": 0,
                    "z_min": -5.0, "z_max": 5.0}
    assert tuple(pmap[10, 10]) == (255, 128, 255)   # nearer point (index 1) wins
    assert pmap[30, 20, 2] == 255 and pmap[0, 0].max() == 0
