"""
Step 1 of face-to-point: find a face in a photo and return its 3-D landmarks.

MediaPipe's Face Landmarker gives 478 points per face: 468 face-mesh points
plus 10 iris points (468-477). Point numbers are fixed, so a number always
refers to the same place on the face.

Coordinates are returned in *pixels* of the input image:
    x: column, y: row, z: depth relative to the face centre, in the same
       units as x (MediaPipe scales z like x). Smaller z = closer to camera.
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# Points the pipeline relies on (see MediaPipe's canonical face model).
NOSE = 5        # on the nose, just above the tip; the face's centre point
CHEEK_L = 234   # beside the ear, subject's right / image left
CHEEK_R = 454   # beside the ear, subject's left / image right
NUM_MESH = 468  # face-mesh points; 468-477 are the iris points
NUM_LANDMARKS = 478

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/latest/face_landmarker.task")
DEFAULT_MODEL = Path(os.environ.get(
    "FACE_TO_POINT_MODEL",
    Path.home() / ".cache" / "face_to_point" / "face_landmarker.task"))


def ensure_model(path: str | Path = DEFAULT_MODEL) -> Path:
    """Return the model path, downloading the model there first if missing."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(path)
    return path


def read_rgb(path: str | Path) -> np.ndarray:
    """Read an image file as an RGB uint8 array."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class LandmarkDetector:
    """Wraps MediaPipe's Face Landmarker. Load once, call on many images.

    Use as a context manager, or call close() when finished:

        with LandmarkDetector() as detect:
            points = detect(image)   # (478, 3) array, or None if no face
    """

    def __init__(self, model_path: str | Path = DEFAULT_MODEL,
                 min_confidence: float = 0.5):
        # Imported here so the geometry modules work without MediaPipe.
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model(model_path))),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=min_confidence,
            min_face_presence_confidence=min_confidence,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def __call__(self, rgb: np.ndarray) -> np.ndarray | None:
        """Return a (478, 3) float array of pixel landmarks, or None."""
        h, w = rgb.shape[:2]
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect(image)
        if not result.face_landmarks:
            return None
        pts = np.array([[p.x, p.y, p.z] for p in result.face_landmarks[0]],
                       dtype=np.float64)
        return pts * np.array([w, h, w])

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "LandmarkDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
