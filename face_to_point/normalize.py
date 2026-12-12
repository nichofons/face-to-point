"""
Step 2 of face-to-point: put every face into the same square frame.

    align   rotate about the nose so the two ear-side points are level
    crop    take the bounding box of the landmarks (optionally with a margin)
    scale   stretch that box to size x size (x and y separately)
    flip    optional: mirror so the nose is always on the left half
    warp    optional: stretch the halves above and below the nose so the
            nose row lands on the middle row (the original FCMEO step)

align, crop, scale and flip are all affine, so they are combined into one
3x3 matrix and the image is resampled once. Applying that same matrix to the
landmarks keeps image and points in exact agreement, and storing it (in a
Transform) means any output point can be mapped back to the original photo
with to_original().

Functions here are pure numpy/OpenCV; they do not need MediaPipe.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .landmarks import CHEEK_L, CHEEK_R, NOSE


@dataclass
class Transform:
    """Everything needed to go from original-photo pixels to output pixels."""
    matrix: np.ndarray            # 3x3 affine: original (x, y, 1) -> output
    size: int                     # output is size x size
    angle_deg: float              # rotation applied by align
    box: tuple                    # (x0, y0, x1, y1) crop box in aligned coords
    z_scale: float                # output z = original z * z_scale
    flipped: bool = False
    nose_row: float | None = None  # pre-warp nose row, if warp was applied
    steps: dict = field(default_factory=dict)  # per-step 3x3 matrices


# ---------------------------------------------------------------- matrices --

def _to3(m2x3: np.ndarray) -> np.ndarray:
    return np.vstack([m2x3, [0.0, 0.0, 1.0]])


def apply_matrix(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 affine to the x, y columns of pts; other columns pass through."""
    out = np.array(pts, dtype=np.float64, copy=True)
    xy1 = np.column_stack([out[:, 0], out[:, 1], np.ones(len(out))])
    out[:, :2] = (xy1 @ m.T)[:, :2]
    return out


def alignment_matrix(pts: np.ndarray) -> tuple[np.ndarray, float]:
    """Rotation about the nose that makes the CHEEK_L -> CHEEK_R line level.

    Returns (3x3 matrix, angle in degrees). atan2 is used rather than
    arctan(slope) so a vertical cheek line cannot divide by zero.
    """
    (xl, yl), (xr, yr) = pts[CHEEK_L, :2], pts[CHEEK_R, :2]
    angle = float(np.degrees(np.arctan2(yr - yl, xr - xl)))
    nose = (float(pts[NOSE, 0]), float(pts[NOSE, 1]))
    return _to3(cv2.getRotationMatrix2D(nose, angle, 1.0)), angle


def crop_scale_matrix(pts: np.ndarray, size: int = 128,
                      margin: float = 0.0) -> tuple[np.ndarray, tuple]:
    """Map the landmarks' bounding box (grown by `margin` of its width/height
    on every side) onto [0, size-1] in x and y. Returns (3x3, box)."""
    x0, y0 = pts[:, :2].min(axis=0)
    x1, y1 = pts[:, :2].max(axis=0)
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    x0, x1, y0, y1 = x0 - mx, x1 + mx, y0 - my, y1 + my
    sx, sy = (size - 1) / (x1 - x0), (size - 1) / (y1 - y0)
    m = np.array([[sx, 0, -x0 * sx], [0, sy, -y0 * sy], [0, 0, 1]], dtype=np.float64)
    return m, (float(x0), float(y0), float(x1), float(y1))


def flip_matrix(size: int = 128) -> np.ndarray:
    """Horizontal mirror of a size x size frame."""
    return np.array([[-1, 0, size - 1], [0, 1, 0], [0, 0, 1]], dtype=np.float64)


# -------------------------------------------------------------------- warp --

def _warp_rows(y, nose_row: float, size: int):
    """Forward warp of row coordinates: nose_row -> size/2."""
    c, last = size / 2, size - 1
    y = np.asarray(y, dtype=np.float64)
    return np.where(y <= nose_row, y * c / nose_row,
                    c + (y - nose_row) * (last - c) / (last - nose_row))


def _unwarp_rows(y, nose_row: float, size: int):
    """Inverse of _warp_rows."""
    c, last = size / 2, size - 1
    y = np.asarray(y, dtype=np.float64)
    return np.where(y <= c, y * nose_row / c,
                    nose_row + (y - c) * (last - nose_row) / (last - c))


def warp_about_nose(image: np.ndarray, pts: np.ndarray,
                    nose_row: float | None = None):
    """Stretch rows so the nose row becomes the middle row (size/2).

    Rows above the nose fill the top half, rows below fill the bottom half.
    Returns (image, pts, nose_row). Unlike the original code, the nose row is
    not rounded to a whole pixel, so the nose lands exactly on size/2.
    """
    size = image.shape[0]
    if nose_row is None:
        nose_row = float(pts[NOSE, 1])
    nose_row = float(np.clip(nose_row, 1.0, size - 2.0))
    cols, rows = np.meshgrid(np.arange(size, dtype=np.float32),
                             np.arange(size, dtype=np.float32))
    map_y = _unwarp_rows(rows, nose_row, size).astype(np.float32)
    warped = cv2.remap(image, cols, map_y, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    out = np.array(pts, dtype=np.float64, copy=True)
    out[:, 1] = _warp_rows(out[:, 1], nose_row, size)
    return warped, out, nose_row


# ---------------------------------------------------------------- pipeline --

def normalize(rgb: np.ndarray, pts: np.ndarray, size: int = 128,
              margin: float = 0.0, flip: bool = False, warp: bool = False):
    """Run align -> crop -> scale -> (flip) -> (warp) on an image and its points.

    Returns (image, points, Transform). The image is resampled once for the
    affine steps (and once more if warp=True). Parts of the crop box that
    fall outside the photo are filled with black instead of wrapping around.
    """
    m_align, angle = alignment_matrix(pts)
    aligned = apply_matrix(m_align, pts)
    m_crop, box = crop_scale_matrix(aligned, size, margin)
    m = m_crop @ m_align
    steps = {"align": m_align, "crop_scale": m_crop}

    out_pts = apply_matrix(m, pts)
    flipped = False
    if flip and out_pts[NOSE, 0] > (size - 1) / 2:
        m_flip = flip_matrix(size)
        m = m_flip @ m
        steps["flip"] = m_flip
        out_pts = apply_matrix(m_flip, out_pts)
        flipped = True

    z_scale = float(m_crop[0, 0])   # keep z in the same units as output x
    out_pts[:, 2] = pts[:, 2] * z_scale
    image = cv2.warpAffine(rgb, m[:2], (size, size), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    nose_row = None
    if warp:
        image, out_pts, nose_row = warp_about_nose(image, out_pts)

    t = Transform(matrix=m, size=size, angle_deg=angle, box=box,
                  z_scale=z_scale, flipped=flipped, nose_row=nose_row, steps=steps)
    return image, out_pts, t


def to_original(pts: np.ndarray, t: Transform) -> np.ndarray:
    """Map output-frame points back to pixels of the original photo."""
    out = np.array(pts, dtype=np.float64, copy=True)
    if t.nose_row is not None:
        out[:, 1] = _unwarp_rows(out[:, 1], t.nose_row, t.size)
    out = apply_matrix(np.linalg.inv(t.matrix), out)
    if out.shape[1] > 2:
        out[:, 2] = out[:, 2] / t.z_scale
    return out
