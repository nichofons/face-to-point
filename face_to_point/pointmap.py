"""
Step 3 of face-to-point: turn normalized landmarks into a point map, and run
the whole photo -> point map conversion from the command line.

A point map is a size x size RGB image with one pixel per landmark:
    R  depth: 255 = closest point of this face, 1 = farthest (per-face scale)
    G  landmark number, scaled to 0-255 (0 = point 0, 255 = last point)
    B  255 wherever a landmark is drawn, 0 elsewhere (occupancy)
When two landmarks round to the same pixel, the one closer to the camera is
kept and the collision is counted. The image is a picture of the points;
the exact values are always saved alongside it in points/<name>.npz.

Usage:
    python -m face_to_point.pointmap INPUT [INPUT ...] OUT_DIR [options]

INPUT may be image files or folders of images. Output:
    OUT_DIR/images/<name>.png      normalized face image
    OUT_DIR/pointmaps/<name>.png   point map
    OUT_DIR/points/<name>.npz      exact points + the transform to undo it
    OUT_DIR/metadata.csv           one row per input, including failures
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .landmarks import NUM_MESH, LandmarkDetector, read_rgb
from .normalize import Transform, normalize

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CSV_FIELDS = ["file", "status", "width", "height", "angle_deg",
              "box_x0", "box_y0", "box_x1", "box_y1", "flipped", "nose_row",
              "points", "drawn", "collisions", "off_frame", "z_min", "z_max"]


def render_pointmap(pts: np.ndarray, size: int = 128) -> tuple[np.ndarray, dict]:
    """Draw points (N, 3) in output-frame pixels onto a size x size RGB map."""
    n = len(pts)
    z = pts[:, 2]
    z_min, z_max = float(z.min()), float(z.max())
    span = (z_max - z_min) or 1.0
    depth = 1 + np.rint(254 * (z_max - z) / span)          # near -> 255
    index = np.rint(np.arange(n) * 255 / max(n - 1, 1))
    cols, rows = np.rint(pts[:, 0]).astype(int), np.rint(pts[:, 1]).astype(int)
    inside = (cols >= 0) & (cols < size) & (rows >= 0) & (rows < size)

    pmap = np.zeros((size, size, 3), dtype=np.uint8)
    order = np.argsort(-z)                                   # far first, near last wins
    order = order[inside[order]]
    pmap[rows[order], cols[order]] = np.column_stack(
        [depth[order], index[order], np.full(len(order), 255)]).astype(np.uint8)

    drawn = int((pmap[..., 2] > 0).sum())
    info = {"points": n, "drawn": drawn, "collisions": int(inside.sum()) - drawn,
            "off_frame": int((~inside).sum()), "z_min": z_min, "z_max": z_max}
    return pmap, info


@dataclass
class Result:
    """Everything produced for one photo."""
    image: np.ndarray          # normalized RGB face, size x size
    points: np.ndarray         # (N, 3) landmarks in the output frame
    pointmap: np.ndarray       # rendered point map, size x size x 3
    original_points: np.ndarray  # (N, 3) landmarks in the original photo
    transform: Transform
    info: dict


def convert(rgb: np.ndarray, detector: LandmarkDetector, size: int = 128,
            margin: float = 0.0, flip: bool = False, warp: bool = False,
            mesh_only: bool = False) -> Result | None:
    """Photo (RGB array) -> Result, or None if no face is found."""
    pts = detector(rgb)
    if pts is None:
        return None
    if mesh_only:
        pts = pts[:NUM_MESH]
    image, out_pts, t = normalize(rgb, pts, size=size, margin=margin,
                                  flip=flip, warp=warp)
    pmap, info = render_pointmap(out_pts, size)
    return Result(image, out_pts, pmap, pts, t, info)


def save(result: Result, out_dir: Path, name: str) -> None:
    """Write one Result as images/, pointmaps/ and points/ files."""
    for sub in ("images", "pointmaps", "points"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "images" / f"{name}.png"),
                cv2.cvtColor(result.image, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir / "pointmaps" / f"{name}.png"),
                cv2.cvtColor(result.pointmap, cv2.COLOR_RGB2BGR))
    t = result.transform
    np.savez_compressed(
        out_dir / "points" / f"{name}.npz",
        points=result.points, original_points=result.original_points,
        matrix=t.matrix, size=t.size, z_scale=t.z_scale, angle_deg=t.angle_deg,
        box=np.array(t.box), flipped=t.flipped,
        nose_row=np.nan if t.nose_row is None else t.nose_row)


def load_transform(npz_path: str | Path) -> tuple[np.ndarray, Transform]:
    """Read a saved points/<name>.npz back as (points, Transform)."""
    d = np.load(npz_path)
    nose = float(d["nose_row"])
    t = Transform(matrix=d["matrix"], size=int(d["size"]),
                  angle_deg=float(d["angle_deg"]), box=tuple(d["box"]),
                  z_scale=float(d["z_scale"]), flipped=bool(d["flipped"]),
                  nose_row=None if np.isnan(nose) else nose)
    return d["points"], t


def find_images(inputs: list[str | Path]) -> list[Path]:
    """Expand files and folders into a sorted list of image paths."""
    found = []
    for item in map(Path, inputs):
        if item.is_dir():
            found += sorted(p for p in item.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        else:
            found.append(item)
    return found


def run(inputs: list[str | Path], out_dir: str | Path, **options) -> list[dict]:
    """Convert every input image, save outputs, and write metadata.csv.

    options are passed to convert(): size, margin, flip, warp, mesh_only.
    Returns the metadata rows. Images with no face, or that cannot be read,
    get a row with status "no_face" / "unreadable" instead of being skipped.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with LandmarkDetector() as detector:
        for path in find_images(inputs):
            row = {"file": path.name}
            try:
                rgb = read_rgb(path)
            except FileNotFoundError:
                rows.append({**row, "status": "unreadable"})
                continue
            row.update(width=rgb.shape[1], height=rgb.shape[0])
            result = convert(rgb, detector, **options)
            if result is None:
                rows.append({**row, "status": "no_face"})
                continue
            save(result, out_dir, path.stem)
            t = result.transform
            row.update(status="ok", angle_deg=round(t.angle_deg, 3),
                       box_x0=round(t.box[0], 2), box_y0=round(t.box[1], 2),
                       box_x1=round(t.box[2], 2), box_y1=round(t.box[3], 2),
                       flipped=t.flipped,
                       nose_row="" if t.nose_row is None else round(t.nose_row, 2),
                       **{k: (round(v, 3) if isinstance(v, float) else v)
                          for k, v in result.info.items()})
            rows.append(row)

    with open(out_dir / "metadata.csv", "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m face_to_point.pointmap",
        description="Convert face photos into normalized images and point maps.")
    parser.add_argument("inputs", nargs="+", help="image files or folders")
    parser.add_argument("out_dir", help="output folder")
    parser.add_argument("--size", type=int, default=128, help="output size (default 128)")
    parser.add_argument("--margin", type=float, default=0.0,
                        help="extra border around the landmarks, as a fraction "
                             "of the face box (default 0, as in FCMEO)")
    parser.add_argument("--flip", action="store_true",
                        help="mirror faces so the nose is on the left half")
    parser.add_argument("--warp", action="store_true",
                        help="stretch so the nose row is the middle row (FCMEO style)")
    parser.add_argument("--mesh-only", action="store_true",
                        help="drop the 10 iris points (keep 468 mesh points)")
    args = parser.parse_args(argv)

    rows = run(args.inputs, args.out_dir, size=args.size, margin=args.margin,
               flip=args.flip, warp=args.warp, mesh_only=args.mesh_only)
    ok = sum(r["status"] == "ok" for r in rows)
    print(f"{ok}/{len(rows)} converted -> {args.out_dir}")
    for r in rows:
        if r["status"] != "ok":
            print(f"  {r['file']}: {r['status']}")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
