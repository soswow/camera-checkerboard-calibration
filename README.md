# Camera calibration (checkerboard)

Estimate camera **intrinsics** from a folder of photos of a black-and-white checkerboard.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to count the board

OpenCV wants **inner corners**, not squares:

| What you count | Example |
| --- | --- |
| Squares across | 7 |
| Squares up | 10 |
| `--cols` / `--rows` | `6` / `9` |

`--square-size` is the physical edge length of one square (e.g. `25` for 25 mm). Any unit is fine as long as you stay consistent; it only scales the extrinsic translation, not the focal lengths in pixels.

For the sample board in `input/set1`, detection succeeds with **6 × 9** inner corners.

## Usage

```bash
source .venv/bin/activate

python calibrate_cli.py input/set1 \
  --cols 6 \
  --rows 9 \
  --square-size 25 \
  --preview-dir output/previews
```

Optional flags:

- `--output path` — JSON output (default: `output/intrinsics.json`)
- `--export-ros-yaml path` — also write OpenCV/ROS `camera_info` YAML (`K`, `D`, identity `R`, `P`). See [ros-camera-info-yaml.md](ros-camera-info-yaml.md) for the format.
- `--camera-name name` — `camera_name` field in the ROS YAML (default: `camera`)
- `--preview-dir path` — write images with detected corners drawn
- `--detect-scale 0.35` — preferred downscale for corner detection (falls back to other scales for distant boards)
- `--model simple|full|k1` — distortion model (default: `simple` = k1,k2 only). Use `full` only if you have many well-distributed poses; `full` often overfits `k3` and makes corners worse after undistort.
- `--auto-select` — fit on all detections, drop high-residual / hard close-tilt outliers while keeping pose diversity, then refit. Optional: `--auto-select-max-keep N`, `--auto-select-error-factor 1.5`, `--auto-select-error-floor 2.0`.

Portrait and landscape shots of the same sensor (e.g. `2160x3840` and `3840x2160`) are auto-rotated to one common orientation. True different resolutions are still skipped.

Example with auto-select:

```bash
python calibrate_cli.py input/set2-1x-my-camera \
  --cols 9 --rows 6 --square-size 35 \
  --model simple --auto-select \
  --output output/intrinsics-1x-auto.json
```

## Output

The CLI prints focal lengths and principal point, plus distortion coefficients, and writes JSON like:

```json
{
  "image_size": [2160, 3840],
  "camera_matrix": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
  "distortion_coefficients": [k1, k2, p1, p2, k3],
  "rms_reprojection_error": 0.42,
  "hfov_deg": 71.5,
  "vfov_deg": 104.2,
  "dfov_deg": 112.0,
  "focal_length_35mm_equiv": 28.0,
  "used_images": ["..."],
  "failed_images": [],
  "rotated_images": ["..."],
  "pattern_size": [6, 9],
  "square_size": 25.0
}
```

Meaning of the main fields:

- `fx`, `fy` — focal length in pixels
- `cx`, `cy` — principal point in pixels, with origin at the **top-left** of the image (`x` right, `y` down). The CLI also prints the offset from the geometric image center `(width/2, height/2)`, e.g. `cx = 1060.09 (-19.91 from center 1080.0)`.
- distortion — radial (`k1`, `k2`, `k3`) and tangential (`p1`, `p2`) Brown–Conrady / OpenCV `plumb_bob`
- `fitzgibbon_lambda` — one-parameter **division model** λ (Fitzgibbon 2001), fitted with the same `K` and zero Brown distortion on poses: `x_d = x_u / (1 + λ r_u²)` in the normalized camera plane. Also written into ROS YAML as a non-standard extension (stock loaders ignore unknown keys).
- `fitzgibbon_rms_reprojection_error` — RMS when reconstructing with **λ only** (Brown–Conrady unused); CLI + JSON only (not in ROS YAML)
- RMS error — average reprojection error in pixels (lower is better; under ~1 px is typically good)
- `hfov_deg` / `vfov_deg` / `dfov_deg` — horizontal / vertical / diagonal FOV from the pinhole model (`K`)
- `focal_length_35mm_equiv` — focal length (mm) that would match the same diagonal FOV on a 36×24 mm full-frame sensor

## Undistort

After calibration, remove lens distortion from a photo or a folder:

```bash
# Single image
python undistort_cli.py path/to/photo.jpg \
  --calibration output/intrinsics.json \
  --output output/undistorted/photo.jpg

# Whole folder
python undistort_cli.py input/set1 \
  --calibration output/intrinsics.json \
  --output output/undistorted
```

- `--alpha 0` (default) crops away black borders after undistortion
- `--alpha 1` keeps every source pixel (may leave black edges)
- Source images must match the calibrated resolution (or the transposed portrait/landscape size — rotate to match before undistorting, or shoot in the same orientation as calibration)

## Diagnose coverage

If RMS stays high, check what the set is missing (frame location, tilt, distance, outliers):

```bash
python diagnose_cli.py input/set2-1x-my-camera \
  --calibration output/intrinsics-1x-my-camera.json \
  --output output/diagnosis.json \
  --viz output/diagnosis.png
```

This reports:

- per-image reprojection error (worst views first)
- where board centers sit (quadrants / edges)
- tilt and distance variety
- a coarse spatial heatmap of where corners were observed
- concrete gaps vs an ideal set (edges + corners of the frame, tilted poses, near/far mix)
- a PNG summary (`--viz`, on by default): board placements, corner density, tilt/distance, worst views

## Tips

- Use 10–20 images with the board at different angles and distances, filling different parts of the frame.
- Keep the board as flat as possible (a rigid board beats paper held by hand).
- The whole pattern must be visible and sharp in every image you expect to use.
- Mix of portrait/landscape is fine; the calibrator rotates them to one size.
- Corner detection already uses OpenCV adaptive threshold + normalize — extra contrast preprocessing is rarely needed. Failures are usually orientation mismatch, blur, glare, occlusion, or a board that is tiny/soft in the frame.
- If undistorted images look *worse* near corners (lines bend more), re-calibrate with `--model simple` (default) or `--model k1`, use a rigid flat board, and put the board near the frame edges in some poses. A ~15 mm-equivalent / ultrawide lens may need a fisheye model instead of pinhole.

## Project layout

```
calibrate/           # calibration + undistort + diagnose business logic
calibrate_cli.py     # calibrate CLI
undistort_cli.py     # undistort CLI
diagnose_cli.py      # coverage / quality diagnosis CLI
input/set1/          # example images
output/              # generated intrinsics / previews / undistorted / diagnosis
```
