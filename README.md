# face-to-point

Convert photos of faces into **point maps**: 128 × 128 images with one pixel per
face landmark. Each face is levelled and cropped to the same square first.

The steps come from the pre-processing in *Face Completion with Multi-Estimator
Output* (FCMEO), rebuilt as a standalone tool with its bugs fixed. See
[`explainer.ipynb`](explainer.ipynb) for a step-by-step walkthrough with pictures.

## What it does

| step | module | |
|---|---|---|
| 1 | `face_to_point/landmarks.py` | MediaPipe Face Landmarker finds 478 3-D landmarks |
| 2 | `face_to_point/normalize.py` | rotate so the face is level, crop to the landmarks, scale to 128 × 128; optional mirror (`--flip`) and nose-centred stretch (`--warp`) |
| 3 | `face_to_point/pointmap.py` | draw the point map, save everything; also the command-line tool |

Point map channels: **R** = depth (255 = nearest point of that face), **G** = landmark
number scaled to 0–255, **B** = 255 where a landmark is.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

On a minimal Linux machine (servers, containers) MediaPipe also needs the EGL/GLES
libraries: `sudo apt-get install libegl1 libgles2`.

The MediaPipe model (`face_landmarker.task`, about 4 MB) downloads automatically to
`~/.cache/face_to_point/` on first use. Set `FACE_TO_POINT_MODEL` to use another path.

## Use

```bash
python -m face_to_point.pointmap examples output
python -m face_to_point.pointmap photos/ more.jpg output --margin 0.1 --flip --warp
```

| option | default | effect |
|---|---|---|
| `--size N` | 128 | output size |
| `--margin F` | 0 | border around the face, as a fraction of the face box |
| `--flip` | off | mirror faces so the nose is on the left half |
| `--warp` | off | stretch so the nose row is the middle row (FCMEO style) |
| `--mesh-only` | off | drop the 10 iris points, keeping the 468 mesh points |

Output:

```
output/
├── images/<name>.png      normalized face
├── pointmaps/<name>.png   point map
├── points/<name>.npz      exact points + the transform that undoes the steps
└── metadata.csv           one row per input, including ones with no face found
```

From Python:

```python
from face_to_point import LandmarkDetector, convert, read_rgb, to_original

with LandmarkDetector() as detector:
    result = convert(read_rgb("examples/000001.jpg"), detector)

result.pointmap                                # 128x128x3 uint8
result.points                                  # (478, 3) exact positions in the 128x128 frame
to_original(result.points, result.transform)   # back to pixels of the photo
```

## Tests

```bash
pytest
```

The tests cover the geometry and point-map drawing with made-up landmarks, so they
don't need MediaPipe or a model download.

## Example images

`examples/` holds the five extra test photos from FCMEO. Two of them (`000001.jpg`,
`000189.jpg`) come from the CelebA dataset, which may only be used for
non-commercial research.
