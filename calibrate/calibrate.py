"""Business logic for checkerboard-based camera calibration."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Distortion models for calibrateCamera flags.
# "full" often overfits k3 on small/noisy sets and bends corners after undistort.
DISTORTION_MODELS = {
    "full": 0,
    # Fit only k1,k2 — usually more stable for phone lenses.
    "simple": cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST,
    # Mildest radial-only model.
    "k1": cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST,
}

# Full-frame (35mm film) sensor size used for equivalent-focal-length conversion.
FULL_FRAME_WIDTH_MM = 36.0
FULL_FRAME_HEIGHT_MM = 24.0
FULL_FRAME_DIAGONAL_MM = math.hypot(FULL_FRAME_WIDTH_MM, FULL_FRAME_HEIGHT_MM)


@dataclass
class CalibrationResult:
    """Intrinsic camera parameters estimated from checkerboard images."""

    image_size: tuple[int, int]  # (width, height)
    camera_matrix: list[list[float]]
    distortion_coefficients: list[float]
    rms_reprojection_error: float
    used_images: list[str]
    failed_images: list[str]
    pattern_size: tuple[int, int]  # (cols, rows) inner corners
    square_size: float
    distortion_model: str = "full"
    rotated_images: list[str] | None = None
    # Populated when --auto-select is used.
    auto_select_rejected: list[str] | None = None
    auto_select_threshold_px: float | None = None
    initial_rms_reprojection_error: float | None = None
    # Fitzgibbon one-parameter division model (alongside Brown–Conrady).
    fitzgibbon_lambda: float | None = None
    fitzgibbon_rms_reprojection_error: float | None = None

    @property
    def fx(self) -> float:
        return self.camera_matrix[0][0]

    @property
    def fy(self) -> float:
        return self.camera_matrix[1][1]

    @property
    def cx(self) -> float:
        return self.camera_matrix[0][2]

    @property
    def cy(self) -> float:
        return self.camera_matrix[1][2]

    @property
    def hfov_deg(self) -> float:
        """Horizontal field of view in degrees (pinhole model from K)."""
        width, _ = self.image_size
        return math.degrees(2.0 * math.atan(width / (2.0 * self.fx)))

    @property
    def vfov_deg(self) -> float:
        """Vertical field of view in degrees (pinhole model from K)."""
        _, height = self.image_size
        return math.degrees(2.0 * math.atan(height / (2.0 * self.fy)))

    @property
    def dfov_deg(self) -> float:
        """Diagonal field of view in degrees (pinhole model from K)."""
        width, height = self.image_size
        half_diag = math.hypot(width / (2.0 * self.fx), height / (2.0 * self.fy))
        return math.degrees(2.0 * math.atan(half_diag))

    @property
    def focal_length_35mm_equiv(self) -> float:
        """
        35mm-equivalent focal length (mm).

        Matches the calibrated diagonal FOV on a 36×24 mm full-frame sensor.
        """
        return (FULL_FRAME_DIAGONAL_MM / 2.0) / math.tan(
            math.radians(self.dfov_deg) / 2.0
        )

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload.update(
            {
                "hfov_deg": self.hfov_deg,
                "vfov_deg": self.vfov_deg,
                "dfov_deg": self.dfov_deg,
                "focal_length_35mm_equiv": self.focal_length_35mm_equiv,
            }
        )
        return payload

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    def to_ros_yaml(self, camera_name: str = "camera") -> str:
        """
        OpenCV/ROS camera_info YAML (plumb_bob / Brown-Conrady).

        Compatible with ROS camera_calibration_parsers and many tools that
        expect ~/.ros/camera_info/<name>.yaml style files.
        """
        width, height = self.image_size
        # OpenCV calibrateCamera returns 5 coeffs for the default model;
        # pad/truncate to plumb_bob length if needed.
        dist = list(self.distortion_coefficients[:5])
        while len(dist) < 5:
            dist.append(0.0)

        def matrix_block(name: str, rows: int, cols: int, data: list[float]) -> str:
            values = ", ".join(repr(float(value)) for value in data)
            return (
                f"{name}:\n"
                f"  rows: {rows}\n"
                f"  cols: {cols}\n"
                f"  data: [{values}]\n"
            )

        k_data = [
            self.fx, 0.0, self.cx,
            0.0, self.fy, self.cy,
            0.0, 0.0, 1.0,
        ]
        # Identity rectification; monocular projection = [K | 0].
        r_data = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        p_data = [
            self.fx, 0.0, self.cx, 0.0,
            0.0, self.fy, self.cy, 0.0,
            0.0, 0.0, 1.0, 0.0,
        ]

        body = (
            f"image_width: {width}\n"
            f"image_height: {height}\n"
            f"camera_name: {camera_name}\n"
            f"{matrix_block('camera_matrix', 3, 3, k_data)}"
            f"distortion_model: plumb_bob\n"
            f"{matrix_block('distortion_coefficients', 1, 5, dist)}"
            f"{matrix_block('rectification_matrix', 3, 3, r_data)}"
            f"{matrix_block('projection_matrix', 3, 4, p_data)}"
        )
        # Non-standard extension: Fitzgibbon one-parameter division model.
        # Standard ROS/OpenCV loaders ignore unknown keys.
        if self.fitzgibbon_lambda is not None:
            body += f"fitzgibbon_lambda: {repr(float(self.fitzgibbon_lambda))}\n"
        return body

    def save_ros_yaml(self, path: Path, camera_name: str = "camera") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_ros_yaml(camera_name=camera_name))

    @classmethod
    def from_dict(cls, data: dict) -> CalibrationResult:
        """Rebuild from JSON produced by save_json / to_dict."""
        return cls(
            image_size=(int(data["image_size"][0]), int(data["image_size"][1])),
            camera_matrix=data["camera_matrix"],
            distortion_coefficients=data["distortion_coefficients"],
            rms_reprojection_error=float(data["rms_reprojection_error"]),
            used_images=list(data.get("used_images", [])),
            failed_images=list(data.get("failed_images", [])),
            pattern_size=(int(data["pattern_size"][0]), int(data["pattern_size"][1])),
            square_size=float(data["square_size"]),
            distortion_model=str(data.get("distortion_model", "full")),
            rotated_images=list(data["rotated_images"]) if data.get("rotated_images") else [],
            auto_select_rejected=(
                list(data["auto_select_rejected"]) if data.get("auto_select_rejected") else None
            ),
            auto_select_threshold_px=(
                float(data["auto_select_threshold_px"])
                if data.get("auto_select_threshold_px") is not None
                else None
            ),
            initial_rms_reprojection_error=(
                float(data["initial_rms_reprojection_error"])
                if data.get("initial_rms_reprojection_error") is not None
                else None
            ),
            fitzgibbon_lambda=(
                float(data["fitzgibbon_lambda"])
                if data.get("fitzgibbon_lambda") is not None
                else None
            ),
            fitzgibbon_rms_reprojection_error=(
                float(data["fitzgibbon_rms_reprojection_error"])
                if data.get("fitzgibbon_rms_reprojection_error") is not None
                else None
            ),
        )

    @classmethod
    def from_json(cls, path: Path) -> CalibrationResult:
        return cls.from_dict(json.loads(path.read_text()))


def list_images(folder: Path) -> list[Path]:
    """Return sorted image paths under folder (non-recursive)."""
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def choose_canonical_image_size(images: list[Path]) -> tuple[int, int]:
    """
    Pick the (width, height) used for calibration.

    Phone sets often mix portrait and landscape of the same sensor
    (e.g. 2160x3840 and 3840x2160). We pick the more common orientation
    and later rotate the others to match.
    """
    from collections import Counter

    counts: Counter[tuple[int, int]] = Counter()
    for image_path in images:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        height, width = image.shape[:2]
        counts[(width, height)] += 1

    if not counts:
        raise FileNotFoundError("Could not read any images to determine size")

    # Prefer the most frequent size; break ties toward portrait (height >= width).
    return max(counts.items(), key=lambda item: (item[1], item[0][1] >= item[0][0]))[0]


def orient_image_to_size(
    image: np.ndarray,
    target_size: tuple[int, int],
) -> tuple[np.ndarray, bool] | None:
    """
    Return image in target (width, height), rotating 90° if needed.

    Returns None when the frame is a true different resolution (not just rotated).
    """
    height, width = image.shape[:2]
    target_width, target_height = target_size
    if (width, height) == (target_width, target_height):
        return image, False
    # Same pixel grid, swapped axes — landscape ↔ portrait on a phone.
    if (width, height) == (target_height, target_width):
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE), True
    return None


def _object_points(cols: int, rows: int, square_size: float) -> np.ndarray:
    """3D points of the checkerboard in the board's local coordinate frame."""
    points = np.zeros((cols * rows, 3), dtype=np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    points[:, :2] = grid * square_size
    return points


def find_corners(
    gray: np.ndarray,
    pattern_size: tuple[int, int],
    detect_scale: float = 0.35,
) -> tuple[np.ndarray, tuple[int, int]] | None:
    """
    Detect and refine checkerboard inner corners.

    Large phone photos are slow at full resolution, so detection tries a
    downscaled image first, then falls back to other scales (far-away boards
    shrink too much at an aggressive downscale). OpenCV's adaptive threshold
    + normalize flags handle modest contrast variation already.

    Returns (corners, pattern_size_used) or None if not found. pattern_size_used
    may be the swapped orientation when the board is rotated in the frame.
    """
    cols, rows = pattern_size
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE

    # Try the requested scale first, then safer fallbacks for distant boards.
    scales: list[float] = []
    if max(gray.shape) > 1600:
        scales.append(detect_scale)
        for candidate_scale in (0.5, 0.25, 1.0):
            if candidate_scale not in scales:
                scales.append(candidate_scale)
    else:
        scales.append(1.0)

    candidates = [(cols, rows)]
    if cols != rows:
        candidates.append((rows, cols))

    found_corners: np.ndarray | None = None
    used_size = pattern_size
    used_scale = 1.0
    for scale in scales:
        search = gray
        if scale < 1.0:
            search = cv2.resize(
                gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
        for candidate in candidates:
            found, corners = cv2.findChessboardCorners(search, candidate, flags)
            if found:
                found_corners = corners
                used_size = candidate
                used_scale = scale
                break
        if found_corners is not None:
            break

    if found_corners is None:
        return None

    if used_scale < 1.0:
        found_corners = found_corners / used_scale

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    refined = cv2.cornerSubPix(gray, found_corners, (11, 11), (-1, -1), criteria)
    return refined, used_size


def draw_detected_corners(
    image: np.ndarray,
    pattern_size: tuple[int, int],
    corners: np.ndarray,
) -> np.ndarray:
    """Return a copy of image with detected corners drawn on it."""
    annotated = image.copy()
    cv2.drawChessboardCorners(annotated, pattern_size, corners, True)
    return annotated


@dataclass
class DetectedView:
    """One successfully detected checkerboard view."""

    name: str
    object_points: np.ndarray
    image_points: np.ndarray
    was_rotated: bool


@dataclass
class DetectionSet:
    """All detections collected from a folder, ready for calibrateCamera."""

    image_size: tuple[int, int]
    pattern_size: tuple[int, int]
    square_size: float
    views: list[DetectedView]
    failed_images: list[str]


def collect_detections(
    folder: Path,
    cols: int,
    rows: int,
    square_size: float,
    detect_scale: float = 0.35,
    preview_dir: Path | None = None,
) -> DetectionSet:
    """Detect checkerboard corners in every image (shared by calibrate / auto-select)."""
    images = list_images(folder)
    if not images:
        raise FileNotFoundError(f"No images found in {folder}")

    requested_size = (cols, rows)
    image_size = choose_canonical_image_size(images)

    views: list[DetectedView] = []
    failed_images: list[str] = []
    detected_pattern_size: tuple[int, int] | None = None

    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)

    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            failed_images.append(image_path.name)
            continue

        oriented = orient_image_to_size(image, image_size)
        if oriented is None:
            failed_images.append(image_path.name)
            continue

        image, was_rotated = oriented
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detection = find_corners(gray, requested_size, detect_scale=detect_scale)
        if detection is None:
            failed_images.append(image_path.name)
            continue

        corners, used_size = detection
        if detected_pattern_size is None:
            detected_pattern_size = used_size
        elif used_size != detected_pattern_size:
            failed_images.append(image_path.name)
            continue

        views.append(
            DetectedView(
                name=image_path.name,
                object_points=_object_points(*used_size, square_size),
                image_points=corners,
                was_rotated=was_rotated,
            )
        )

        if preview_dir is not None:
            annotated = draw_detected_corners(image, used_size, corners)
            cv2.imwrite(str(preview_dir / image_path.name), annotated)

    if len(views) < 3:
        raise RuntimeError(
            f"Need at least 3 successful detections, got {len(views)}. "
            f"Failed: {failed_images}. Check --cols/--rows (inner corners) "
            "and that the board is fully visible and sharp."
        )

    assert detected_pattern_size is not None
    return DetectionSet(
        image_size=image_size,
        pattern_size=detected_pattern_size,
        square_size=square_size,
        views=views,
        failed_images=failed_images,
    )


def fit_intrinsics(
    detections: DetectionSet,
    distortion_model: str = "simple",
) -> CalibrationResult:
    """Run cv2.calibrateCamera on an already-collected DetectionSet."""
    if distortion_model not in DISTORTION_MODELS:
        raise ValueError(
            f"Unknown distortion_model {distortion_model!r}. "
            f"Choose from: {', '.join(DISTORTION_MODELS)}"
        )
    if len(detections.views) < 3:
        raise RuntimeError(
            f"Need at least 3 views to calibrate, got {len(detections.views)}"
        )

    flags = DISTORTION_MODELS[distortion_model]
    object_points = [view.object_points for view in detections.views]
    image_points = [view.image_points for view in detections.views]
    rms, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
        object_points,
        image_points,
        detections.image_size,
        None,
        None,
        flags=flags,
    )

    from .fitzgibbon import estimate_fitzgibbon_lambda

    fitz = estimate_fitzgibbon_lambda(detections, camera_matrix)

    return CalibrationResult(
        image_size=detections.image_size,
        camera_matrix=camera_matrix.tolist(),
        distortion_coefficients=dist_coeffs.ravel().tolist(),
        rms_reprojection_error=float(rms),
        used_images=[view.name for view in detections.views],
        failed_images=list(detections.failed_images),
        pattern_size=detections.pattern_size,
        square_size=detections.square_size,
        distortion_model=distortion_model,
        rotated_images=[view.name for view in detections.views if view.was_rotated],
        fitzgibbon_lambda=fitz.lambda_,
        fitzgibbon_rms_reprojection_error=fitz.rms_reprojection_error,
    )


def calibrate_from_folder(
    folder: Path,
    cols: int,
    rows: int,
    square_size: float,
    detect_scale: float = 0.35,
    preview_dir: Path | None = None,
    distortion_model: str = "simple",
    auto_select: bool = False,
    auto_select_max_keep: int | None = None,
    auto_select_error_factor: float = 1.5,
    auto_select_error_floor: float = 2.0,
) -> CalibrationResult:
    """
    Calibrate a camera from checkerboard images in a folder.

    When auto_select=True, fit once on all detections, drop high-residual /
    hard close-tilt outliers while preserving pose diversity, then refit.
    """
    detections = collect_detections(
        folder=folder,
        cols=cols,
        rows=rows,
        square_size=square_size,
        detect_scale=detect_scale,
        preview_dir=preview_dir,
    )

    if not auto_select:
        return fit_intrinsics(detections, distortion_model=distortion_model)

    from .auto_select import auto_select_and_refit

    result, _selection = auto_select_and_refit(
        detections,
        distortion_model=distortion_model,
        error_factor=auto_select_error_factor,
        error_floor_px=auto_select_error_floor,
        max_keep=auto_select_max_keep,
    )
    return result
