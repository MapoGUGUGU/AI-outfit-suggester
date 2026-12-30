import io
import math
import os
import threading
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)

# Gender-calibrated outer-contour ratio thresholds
THRESHOLDS_BY_GENDER: Dict[str, Dict[str, float]] = {
    "unisex": {
        "s_to_h_inv_tri": 1.15,
        "s_to_h_pear":    0.87,
        "w_to_h_hour":    0.78,
        "w_to_s_hour":    0.80,
        "w_to_h_apple":   0.92,
        "w_to_s_apple":   0.90,
    },
    "female": {
        "s_to_h_inv_tri": 1.10,
        "s_to_h_pear":    0.90,
        "w_to_h_hour":    0.78,
        "w_to_s_hour":    0.80,
        "w_to_h_apple":   0.90,
        "w_to_s_apple":   0.88,
    },
    "male": {
        "s_to_h_inv_tri": 1.28,
        "s_to_h_pear":    0.98,
        "w_to_h_hour":    0.80,
        "w_to_s_hour":    0.72,
        "w_to_h_apple":   0.96,
        "w_to_s_apple":   0.88,
    },
}

# Backwards-compatible default alias
THRESHOLDS: Dict[str, float] = THRESHOLDS_BY_GENDER["unisex"]

FIT_RECOMMENDATIONS: Dict[str, List[str]] = {
    "hourglass":         ["slim fit", "fitted fit", "regular fit", "straight-leg cut", "tapered cut"],
    "inverted_triangle": ["regular fit", "slim fit", "wide-leg cut", "straight-leg cut", "relaxed fit"],
    "pear":              ["relaxed boxy fit", "oversized fit", "regular fit", "straight-leg cut", "tapered cut"],
    "apple":             ["regular fit", "relaxed boxy fit", "straight-leg cut", "tapered cut"],
    "rectangle":         ["slim fit", "regular fit", "relaxed boxy fit", "wide-leg cut"],
}

FIT_RECOMMENDATIONS_BY_SLOT: Dict[str, Dict[str, List[str]]] = {
    "hourglass": {
        "top": ["slim fit", "fitted fit", "regular fit", "tailored fit"],
        "bottom": ["straight-leg cut", "tapered cut", "slim fit", "wide-leg cut"],
    },
    "inverted_triangle": {
        "top": ["regular fit", "slim fit", "fitted fit"],
        "bottom": ["wide-leg cut", "straight-leg cut", "relaxed fit", "baggy fit"],
    },
    "pear": {
        "top": ["relaxed boxy fit", "oversized fit", "regular fit"],
        "bottom": ["straight-leg cut", "tapered cut", "regular fit", "wide-leg cut"],
    },
    "apple": {
        "top": ["regular fit", "relaxed boxy fit"],
        "bottom": ["straight-leg cut", "tapered cut", "regular fit"],
    },
    "rectangle": {
        "top": ["slim fit", "regular fit", "relaxed boxy fit", "oversized fit"],
        "bottom": ["straight-leg cut", "tapered cut", "wide-leg cut", "relaxed fit"],
    },
}

SKIN_PALETTE_RECOMMENDATIONS: Dict[str, List[str]] = {
    "warm": ["off white", "cream", "beige", "camel", "olive green", "terracotta", "dark brown", "navy blue"],
    "cool": ["white", "black", "charcoal", "navy blue", "light blue", "burgundy", "emerald", "light grey"],
    "neutral": ["white", "off white", "black", "grey", "navy blue", "sage green", "taupe", "denim"],
}

_detector_lock = threading.Lock()
_pose_seg_detector: Optional[Any] = None


def _normalize_gender(gender: Optional[str]) -> str:
    val = str(gender or "unisex").strip().lower()
    if val in {"male", "man", "men", "m"}:
        return "male"
    if val in {"female", "woman", "women", "f"}:
        return "female"
    return "unisex"


def _resolve_model_path(auto_download: bool = True) -> Path:
    env_path = os.getenv("POSE_MODEL_PATH")
    candidates = []
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend([
        PROJECT_ROOT / "models" / "pose_landmarker.task",
        PROJECT_ROOT / "pose_landmarker.task",
    ])

    for path in candidates:
        if path.is_file() and path.stat().st_size > 100_000:
            return path

    if auto_download:
        target = PROJECT_ROOT / "models" / "pose_landmarker.task"
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".downloading")
        try:
            print(f"Downloading MediaPipe pose landmarker to {target}...")
            urllib.request.urlretrieve(DEFAULT_MODEL_URL, tmp)
            os.replace(tmp, target)
            return target
        except Exception as exc:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise FileNotFoundError(
                f"Model file 'pose_landmarker.task' was not found and auto-download failed: {exc}"
            ) from exc

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Model file 'pose_landmarker.task' was not found. "
        f"Place it in the project root or models/ folder (searched: {searched})."
    )


def _get_detector() -> Any:
    global _pose_seg_detector
    if _pose_seg_detector is None:
        with _detector_lock:
            if _pose_seg_detector is None:
                from mediapipe.tasks import python
                from mediapipe.tasks.python import vision

                model_path = _resolve_model_path(auto_download=True)
                print(f"Loading MediaPipe Pose model from {model_path}...")
                base_options = python.BaseOptions(model_asset_path=str(model_path))
                options = vision.PoseLandmarkerOptions(
                    base_options=base_options,
                    running_mode=vision.RunningMode.IMAGE,
                    num_poses=1,
                    output_segmentation_masks=True,
                )
                _pose_seg_detector = vision.PoseLandmarker.create_from_options(options)
    return _pose_seg_detector


def build_torso_mask(
    binary_mask: np.ndarray,
    landmarks: Any,
    w: int,
    h: int,
    torso_h: float,
    shoulder_mid_y: float,
    hip_joint_w: float,
) -> np.ndarray:
    """Subtract lower upper-arms, forearms, and hands from the segmentation mask."""
    import cv2

    torso_mask = binary_mask.copy()
    cut_thickness = max(8, int(0.11 * torso_h))
    min_vis = 0.35

    def lm_pt(idx: int) -> Tuple[Tuple[int, int], float]:
        lm = landmarks[idx]
        vis = 1.0 if lm.visibility is None else float(lm.visibility)
        return (int(lm.x * w), int(lm.y * h)), vis

    def erase_segment(p1: Tuple[int, int], p2: Tuple[int, int], start_t: float = 0.0) -> None:
        x1 = int(p1[0] + start_t * (p2[0] - p1[0]))
        y1 = int(p1[1] + start_t * (p2[1] - p1[1]))
        cv2.line(torso_mask, (x1, y1), p2, 0, cut_thickness)
        cv2.circle(torso_mask, p2, cut_thickness // 2, 0, -1)

    arm_chains = [
        (11, 13, 15, 17, 19, 21),  # Person's left arm
        (12, 14, 16, 18, 20, 22),  # Person's right arm
    ]

    for s_idx, e_idx, w_idx, p_idx, i_idx, t_idx in arm_chains:
        s_pt, s_vis = lm_pt(s_idx)
        e_pt, e_vis = lm_pt(e_idx)
        w_pt, w_vis = lm_pt(w_idx)

        if s_vis > min_vis and e_vis > min_vis:
            erase_segment(s_pt, e_pt, start_t=0.35)

        if e_vis > min_vis and w_vis > min_vis:
            erase_segment(e_pt, w_pt, start_t=0.0)

        if w_vis > min_vis:
            for h_idx in (p_idx, i_idx, t_idx):
                h_pt, h_vis = lm_pt(h_idx)
                if h_vis > min_vis:
                    erase_segment(w_pt, h_pt, start_t=0.0)

    # Protect core pelvis box so hands crossing in front of waistband don't carve out hips
    lh_x = landmarks[23].x * w
    rh_x = landmarks[24].x * w
    core_left = max(0, int(min(lh_x, rh_x) - 0.18 * hip_joint_w))
    core_right = min(w - 1, int(max(lh_x, rh_x) + 0.18 * hip_joint_w))
    core_top = max(0, int(shoulder_mid_y + 0.82 * torso_h))
    core_bottom = min(h - 1, int(shoulder_mid_y + 1.18 * torso_h))
    if core_bottom >= core_top and core_right >= core_left:
        torso_mask[core_top:core_bottom + 1, core_left:core_right + 1] = (
            binary_mask[core_top:core_bottom + 1, core_left:core_right + 1]
        )

    return torso_mask


def measure_torso_span(
    mask: np.ndarray,
    y: float,
    x_center: float,
) -> Optional[Tuple[Tuple[int, int], Tuple[int, int], float]]:
    h_m, w_m = mask.shape
    y_idx = max(0, min(h_m - 1, int(y)))
    x_idx = max(0, min(w_m - 1, int(x_center)))
    row = mask[y_idx]
    if row[x_idx] == 0:
        return None
    x_left = x_idx
    while x_left > 0 and row[x_left - 1] == 1:
        x_left -= 1
    x_right = x_idx
    while x_right < w_m - 1 and row[x_right + 1] == 1:
        x_right += 1
    return (x_left, y_idx), (x_right, y_idx), float(x_right - x_left)


def pick_percentile_span(spans: List[Any], pct: float) -> Optional[Any]:
    if not spans:
        return None
    ordered = sorted(spans, key=lambda s: s[2])
    idx = int(round((pct / 100.0) * (len(ordered) - 1)))
    idx = max(0, min(len(ordered) - 1, idx))
    return ordered[idx]


def ramanujan_ellipse_perimeter(width_diameter: float, depth_diameter: float) -> float:
    """Approximate 3D torso circumference from front width and side depth."""
    a = max(1e-6, width_diameter / 2.0)
    b = max(1e-6, depth_diameter / 2.0)
    return math.pi * (3.0 * (a + b) - math.sqrt((3.0 * a + b) * (a + 3.0 * b)))


def _classify_body_shape(
    s_to_h: float,
    w_to_h: float,
    w_to_s: float,
    gender: str = "unisex",
) -> str:
    th = THRESHOLDS_BY_GENDER.get(_normalize_gender(gender), THRESHOLDS)
    if w_to_h >= th["w_to_h_apple"] and w_to_s >= th["w_to_s_apple"]:
        return "apple"
    if (
        th["s_to_h_pear"] < s_to_h < th["s_to_h_inv_tri"]
        and w_to_h <= th["w_to_h_hour"]
        and w_to_s <= th["w_to_s_hour"]
    ):
        return "hourglass"
    if s_to_h >= th["s_to_h_inv_tri"]:
        return "inverted_triangle"
    if s_to_h <= th["s_to_h_pear"]:
        return "pear"
    return "rectangle"


def _evaluate_pose_quality(
    landmarks: Any,
    w: int,
    h: int,
    torso_h: float,
    strict: bool = True,
) -> Dict[str, Any]:
    """Pose validation gate for front-facing full-torso photos."""
    warnings: List[str] = []
    score = 100.0

    def vis(idx: int) -> float:
        v = landmarks[idx].visibility
        return 1.0 if v is None else float(v)

    core_vis = min(vis(11), vis(12), vis(23), vis(24))
    if core_vis < 0.45:
        if strict:
            raise ValueError(
                "Shoulders or hips are not clearly visible. "
                "Step back so your full torso from head to thighs is clearly in frame."
            )
        warnings.append("Low landmark visibility on shoulders or hips.")
        score -= 30.0

    ls_x, ls_y = landmarks[11].x * w, landmarks[11].y * h
    rs_x, rs_y = landmarks[12].x * w, landmarks[12].y * h
    lh_x = landmarks[23].x * w
    rh_x = landmarks[24].x * w

    dx = abs(ls_x - rs_x)
    dy = abs(ls_y - rs_y)
    shoulder_tilt_deg = round(math.degrees(math.atan2(dy, max(dx, 1.0))), 1)
    if shoulder_tilt_deg > 25.0:
        if strict:
            raise ValueError(
                f"Body appears heavily tilted ({shoulder_tilt_deg}°). "
                "Please stand upright facing the camera directly."
            )
        warnings.append(f"Noticeable shoulder tilt ({shoulder_tilt_deg}°).")
        score -= 25.0
    elif shoulder_tilt_deg > 10.0:
        warnings.append(f"Slight shoulder tilt ({shoulder_tilt_deg}°); standing level improves accuracy.")
        score -= 10.0

    shoulder_joint_w = math.hypot(ls_x - rs_x, ls_y - rs_y)
    front_ratio = shoulder_joint_w / max(torso_h, 1.0)
    if front_ratio < 0.28:
        if strict:
            raise ValueError(
                "Photo appears side-facing or angled too sharply. "
                "Please upload a straight front-facing photo."
            )
        warnings.append("Pose looks angled rather than straight front-facing.")
        score -= 30.0
    elif front_ratio < 0.42:
        warnings.append("Body is slightly turned; face straight ahead for best ratio accuracy.")
        score -= 12.0

    # Check A-pose arm clearance (wrists outside hip width)
    hip_min_x, hip_max_x = min(lh_x, rh_x), max(lh_x, rh_x)
    hip_span_x = max(10.0, hip_max_x - hip_min_x)
    lw_x, rw_x = landmarks[15].x * w, landmarks[16].x * w
    lw_clear = (lw_x < hip_min_x - 0.25 * hip_span_x) or (lw_x > hip_max_x + 0.25 * hip_span_x)
    rw_clear = (rw_x < hip_min_x - 0.25 * hip_span_x) or (rw_x > hip_max_x + 0.25 * hip_span_x)
    is_a_pose = bool(lw_clear and rw_clear)
    if not is_a_pose:
        warnings.append(
            "Tip: Hold your arms slightly away from your torso (A-pose) in fitted clothing for highest accuracy."
        )
        score -= 8.0

    return {
        "score": round(max(0.0, min(100.0, score)), 1),
        "is_a_pose": is_a_pose,
        "shoulder_tilt_deg": shoulder_tilt_deg,
        "front_alignment_ratio": round(front_ratio, 2),
        "core_visibility": round(core_vis, 2),
        "warnings": warnings,
    }


def _extract_skin_undertone(
    rgb_image: np.ndarray,
    binary_mask: np.ndarray,
    landmarks: Any,
) -> Dict[str, Any]:
    """Estimate skin undertone (warm / cool / neutral) from face cheek/forehead pixels in CIELAB."""
    import cv2

    h, w = rgb_image.shape[:2]
    nose = landmarks[0]
    left_eye = landmarks[2]
    right_eye = landmarks[5]
    if min(
        1.0 if nose.visibility is None else float(nose.visibility),
        1.0 if left_eye.visibility is None else float(left_eye.visibility),
        1.0 if right_eye.visibility is None else float(right_eye.visibility),
    ) < 0.4:
        return {
            "skin_undertone": "neutral",
            "skin_depth": "unknown",
            "recommended_palette": SKIN_PALETTE_RECOMMENDATIONS["neutral"],
        }

    eye_dist = math.hypot((left_eye.x - right_eye.x) * w, (left_eye.y - right_eye.y) * h)
    if eye_dist < 8.0:
        return {
            "skin_undertone": "neutral",
            "skin_depth": "unknown",
            "recommended_palette": SKIN_PALETTE_RECOMMENDATIONS["neutral"],
        }

    nx, ny = nose.x * w, nose.y * h
    r = max(3, int(eye_dist * 0.28))
    # Sample left cheek, right cheek, and center forehead
    sample_centers = [
        (int(nx - eye_dist * 0.45), int(ny + eye_dist * 0.10)),
        (int(nx + eye_dist * 0.45), int(ny + eye_dist * 0.10)),
        (int(nx), int(ny - eye_dist * 0.70)),
    ]

    skin_pixels = []
    for cx, cy in sample_centers:
        x0, x1 = max(0, cx - r), min(w, cx + r + 1)
        y0, y1 = max(0, cy - r), min(h, cy + r + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        patch = rgb_image[y0:y1, x0:x1]
        m_patch = binary_mask[y0:y1, x0:x1]
        pts = patch[m_patch > 0]
        if len(pts) > 0:
            skin_pixels.append(pts)

    if not skin_pixels:
        return {
            "skin_undertone": "neutral",
            "skin_depth": "unknown",
            "recommended_palette": SKIN_PALETTE_RECOMMENDATIONS["neutral"],
        }

    all_pts = np.vstack(skin_pixels)
    if len(all_pts) < 15:
        return {
            "skin_undertone": "neutral",
            "skin_depth": "unknown",
            "recommended_palette": SKIN_PALETTE_RECOMMENDATIONS["neutral"],
        }

    lab_pts = cv2.cvtColor(all_pts.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    med_l, med_a, med_b = np.median(lab_pts, axis=0)
    l_star = float(med_l) * 100.0 / 255.0
    a_star = float(med_a) - 128.0
    b_star = float(med_b) - 128.0

    # Warm skin has higher yellow (+b*) relative to pink/red (+a*); cool skin has lower b*/a* ratio
    if b_star >= 14.0 and (b_star - a_star) >= 3.5:
        undertone = "warm"
    elif b_star <= 10.5 or (a_star - b_star) >= 2.0:
        undertone = "cool"
    else:
        undertone = "neutral"

    if l_star >= 72.0:
        depth = "fair"
    elif l_star >= 62.0:
        depth = "light"
    elif l_star >= 50.0:
        depth = "medium"
    elif l_star >= 38.0:
        depth = "tan"
    else:
        depth = "deep"

    return {
        "skin_undertone": undertone,
        "skin_depth": depth,
        "recommended_palette": SKIN_PALETTE_RECOMMENDATIONS[undertone],
    }


def _decode_rgb(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise ValueError("Image file is empty.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            pil_image = ImageOps.exif_transpose(img).convert("RGB")
            return np.ascontiguousarray(np.array(pil_image, dtype=np.uint8))
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid image file or unsupported format.") from exc


def _detect_pose_and_mask(rgb_image: np.ndarray) -> Tuple[Any, np.ndarray]:
    import cv2
    import mediapipe as mp

    h, w, _ = rgb_image.shape
    detector = _get_detector()
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

    with _detector_lock:
        result = detector.detect(mp_image)

    if not result.pose_landmarks or not result.segmentation_masks:
        raise ValueError(
            "Pose or segmentation mask could not be detected. "
            "Make sure the photo is well-lit and shows the full torso/body clearly."
        )

    landmarks = result.pose_landmarks[0]
    raw_mask = np.squeeze(result.segmentation_masks[0].numpy_view())
    binary_mask = (raw_mask > 0.5).astype(np.uint8)
    if binary_mask.shape[:2] != (h, w):
        binary_mask = cv2.resize(binary_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return landmarks, binary_mask


def _measure_band(
    mask: np.ndarray,
    y_start: int,
    y_end: int,
    center_x_fn: Any,
    percentile: float,
    fallback_mask: Optional[np.ndarray] = None,
) -> Optional[Tuple[Tuple[int, int], Tuple[int, int], float]]:
    candidates = []
    for y in range(y_start, y_end + 1):
        span = measure_torso_span(mask, y, center_x_fn(y))
        if span and span[2] > 0:
            candidates.append(span)
    if not candidates and fallback_mask is not None:
        for y in range(y_start, y_end + 1):
            span = measure_torso_span(fallback_mask, y, center_x_fn(y))
            if span and span[2] > 0:
                candidates.append(span)
    return pick_percentile_span(candidates, percentile)


def _run_analysis(
    image_bytes: bytes,
    filename: str = "upload.jpg",
    build_preview: bool = False,
    gender: str = "unisex",
    strict_pose: bool = True,
) -> Tuple[Dict[str, Any], Optional[bytes]]:
    import cv2

    rgb_image = _decode_rgb(image_bytes)
    h, w, _ = rgb_image.shape
    landmarks, binary_mask = _detect_pose_and_mask(rgb_image)

    def get_xy(idx: int) -> Tuple[float, float]:
        return landmarks[idx].x * w, landmarks[idx].y * h

    ls_x, ls_y = get_xy(11)
    rs_x, rs_y = get_xy(12)
    lh_x, lh_y = get_xy(23)
    rh_x, rh_y = get_xy(24)

    hip_joint_w = math.hypot(rh_x - lh_x, rh_y - lh_y)
    shoulder_mid_x = (ls_x + rs_x) / 2
    shoulder_mid_y = (ls_y + rs_y) / 2
    hip_mid_x = (lh_x + rh_x) / 2
    hip_mid_y = (lh_y + rh_y) / 2
    torso_h = hip_mid_y - shoulder_mid_y

    if torso_h <= 20 or hip_joint_w <= 5:
        raise ValueError("Torso region is too small or the body is cropped out of frame.")

    pose_quality = _evaluate_pose_quality(landmarks, w, h, torso_h, strict=strict_pose)

    torso_mask = build_torso_mask(
        binary_mask, landmarks, w, h, torso_h, shoulder_mid_y, hip_joint_w
    )

    def center_x_at(y: float) -> float:
        t = max(0.0, min(1.0, (y - shoulder_mid_y) / torso_h))
        return shoulder_mid_x + t * (hip_mid_x - shoulder_mid_x)

    # 1. Band-averaged shoulder span (robust against single-row tilt/neck artifacts)
    sh_start = max(0, int(shoulder_mid_y - 0.04 * torso_h))
    sh_end = min(h - 1, int(shoulder_mid_y + 0.08 * torso_h))
    shoulder_span = _measure_band(binary_mask, sh_start, sh_end, center_x_at, percentile=85)

    # 2. Waist band on arm-removed mask
    waist_start = max(0, int(shoulder_mid_y + 0.45 * torso_h))
    waist_end = min(h - 1, int(shoulder_mid_y + 0.80 * torso_h))
    waist_span = _measure_band(
        torso_mask, waist_start, waist_end, center_x_at, percentile=15, fallback_mask=binary_mask
    )

    # 3. Hip band (0.92..1.16 * torso_h captures widest lower-hip contour while avoiding thighs)
    hip_start = max(0, int(shoulder_mid_y + 0.92 * torso_h))
    hip_end = min(h - 1, int(shoulder_mid_y + 1.16 * torso_h))
    hip_span = _measure_band(
        torso_mask, hip_start, hip_end, center_x_at, percentile=80, fallback_mask=binary_mask
    )
    hip_raw_span = _measure_band(binary_mask, hip_start, hip_end, center_x_at, percentile=80)

    if (
        not shoulder_span or shoulder_span[2] <= 0
        or not waist_span or waist_span[2] <= 0
        or not hip_span or hip_span[2] <= 0
    ):
        raise ValueError("Could not measure all three contours (shoulders, waist, and hips).")

    shoulder_w = shoulder_span[2]
    waist_w = waist_span[2]
    hip_w = hip_span[2]
    hip_raw_w = hip_raw_span[2] if hip_raw_span else hip_w
    arm_removed_px = max(0.0, hip_raw_w - hip_w)

    s_to_h = shoulder_w / hip_w
    w_to_h = waist_w / hip_w
    w_to_s = waist_w / shoulder_w

    norm_gender = _normalize_gender(gender)
    body_shape = _classify_body_shape(s_to_h, w_to_h, w_to_s, gender=norm_gender)
    skin_info = _extract_skin_undertone(rgb_image, binary_mask, landmarks)

    notes: List[str] = list(pose_quality["warnings"])
    if arm_removed_px > 5:
        notes.append(f"Removed ~{arm_removed_px:.1f} px of arm/hand overlap from hip measurement.")

    output: Dict[str, Any] = {
        "filename": filename,
        "gender_calibration": norm_gender,
        "measurement_mode": "single_view_2d",
        "torso_height_px": round(torso_h, 1),
        "shoulder_px": round(shoulder_w, 1),
        "waist_px": round(waist_w, 1),
        "hip_raw_px": round(hip_raw_w, 1),
        "hip_clean_px": round(hip_w, 1),
        "arm_cut_from_hip_px": round(arm_removed_px, 1),
        "shoulder_to_hip": round(s_to_h, 2),
        "waist_to_hip": round(w_to_h, 2),
        "waist_to_shoulder": round(w_to_s, 2),
        "body_shape": body_shape,
        "recommended_fits": FIT_RECOMMENDATIONS[body_shape],
        "recommended_fits_by_slot": FIT_RECOMMENDATIONS_BY_SLOT[body_shape],
        "skin_undertone": skin_info["skin_undertone"],
        "skin_depth": skin_info["skin_depth"],
        "recommended_color_palette": skin_info["recommended_palette"],
        "pose_quality": pose_quality,
        "notes": notes,
    }

    preview_bytes: Optional[bytes] = None
    if build_preview:
        annotated = rgb_image.copy()
        torso_overlay = annotated.copy()
        torso_overlay[torso_mask == 1] = (0, 180, 150)
        annotated = cv2.addWeighted(annotated, 0.78, torso_overlay, 0.22, 0)

        removed_mask = (binary_mask == 1) & (torso_mask == 0)
        arm_overlay = annotated.copy()
        arm_overlay[removed_mask] = (255, 60, 60)
        annotated = cv2.addWeighted(annotated, 0.65, arm_overlay, 0.35, 0)

        thickness = max(2, w // 150)
        for span, color in [
            (shoulder_span, (0, 255, 0)),
            (waist_span, (255, 0, 200)),
            (hip_span, (0, 190, 255)),
        ]:
            cv2.line(annotated, span[0], span[1], color, thickness)
            cv2.circle(annotated, span[0], max(4, thickness + 2), color, -1)
            cv2.circle(annotated, span[1], max(4, thickness + 2), color, -1)

        bgr_annotated = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".png", bgr_annotated)
        if not ok:
            raise RuntimeError("Failed to encode PNG preview image.")
        preview_bytes = buf.tobytes()

    return output, preview_bytes


def _measure_side_depths(side_image_bytes: bytes) -> Dict[str, float]:
    """Extract normalized front-to-back chest, waist, and hip depths from a side-profile photo."""
    rgb_image = _decode_rgb(side_image_bytes)
    h, w, _ = rgb_image.shape
    landmarks, binary_mask = _detect_pose_and_mask(rgb_image)

    shoulder_mid_x = ((landmarks[11].x + landmarks[12].x) / 2.0) * w
    shoulder_mid_y = ((landmarks[11].y + landmarks[12].y) / 2.0) * h
    hip_mid_x = ((landmarks[23].x + landmarks[24].x) / 2.0) * w
    hip_mid_y = ((landmarks[23].y + landmarks[24].y) / 2.0) * h
    torso_h = hip_mid_y - shoulder_mid_y
    if torso_h <= 20:
        raise ValueError("Side-view torso region is too small or cropped.")

    def center_x_at(y: float) -> float:
        t = max(0.0, min(1.0, (y - shoulder_mid_y) / torso_h))
        return shoulder_mid_x + t * (hip_mid_x - shoulder_mid_x)

    chest_span = _measure_band(
        binary_mask,
        max(0, int(shoulder_mid_y + 0.15 * torso_h)),
        min(h - 1, int(shoulder_mid_y + 0.35 * torso_h)),
        center_x_at,
        percentile=75,
    )
    waist_span = _measure_band(
        binary_mask,
        max(0, int(shoulder_mid_y + 0.48 * torso_h)),
        min(h - 1, int(shoulder_mid_y + 0.78 * torso_h)),
        center_x_at,
        percentile=30,
    )
    hip_span = _measure_band(
        binary_mask,
        max(0, int(shoulder_mid_y + 0.92 * torso_h)),
        min(h - 1, int(shoulder_mid_y + 1.16 * torso_h)),
        center_x_at,
        percentile=80,
    )

    if not chest_span or not waist_span or not hip_span:
        raise ValueError("Could not measure side-view chest, waist, and hip depths.")

    # Normalize depths by side torso height so camera distance cancels out against front photo
    return {
        "chest_depth_ratio": chest_span[2] / torso_h,
        "waist_depth_ratio": waist_span[2] / torso_h,
        "hip_depth_ratio": hip_span[2] / torso_h,
    }


def analyze_body_shape(
    image_bytes: bytes,
    filename: str = "upload.jpg",
    gender: str = "unisex",
    strict_pose: bool = True,
) -> Dict[str, Any]:
    result, _ = _run_analysis(
        image_bytes=image_bytes,
        filename=filename,
        build_preview=False,
        gender=gender,
        strict_pose=strict_pose,
    )
    return result


def analyze_body_shape_with_preview(
    image_bytes: bytes,
    filename: str = "upload.jpg",
    gender: str = "unisex",
    strict_pose: bool = True,
) -> Tuple[Dict[str, Any], bytes]:
    """Single-pass analysis + PNG debug overlay (avoids running MediaPipe twice)."""
    result, preview_bytes = _run_analysis(
        image_bytes=image_bytes,
        filename=filename,
        build_preview=True,
        gender=gender,
        strict_pose=strict_pose,
    )
    return result, (preview_bytes or b"")


def analyze_body_shape_two_view(
    front_image_bytes: bytes,
    side_image_bytes: bytes,
    front_filename: str = "front.jpg",
    gender: str = "unisex",
    build_preview: bool = False,
) -> Tuple[Dict[str, Any], Optional[bytes]]:
    """Combine front widths + side depths via Ramanujan's ellipse perimeter for 3D circumference ratios."""
    front_res, preview_bytes = _run_analysis(
        image_bytes=front_image_bytes,
        filename=front_filename,
        build_preview=build_preview,
        gender=gender,
        strict_pose=True,
    )
    side_depths = _measure_side_depths(side_image_bytes)

    front_torso_h = max(1.0, float(front_res["torso_height_px"]))
    sh_w_norm = float(front_res["shoulder_px"]) / front_torso_h
    wa_w_norm = float(front_res["waist_px"]) / front_torso_h
    hi_w_norm = float(front_res["hip_clean_px"]) / front_torso_h

    sh_circ = ramanujan_ellipse_perimeter(sh_w_norm, side_depths["chest_depth_ratio"])
    wa_circ = ramanujan_ellipse_perimeter(wa_w_norm, side_depths["waist_depth_ratio"])
    hi_circ = ramanujan_ellipse_perimeter(hi_w_norm, side_depths["hip_depth_ratio"])

    s_to_h = sh_circ / hi_circ
    w_to_h = wa_circ / hi_circ
    w_to_s = wa_circ / sh_circ

    norm_gender = _normalize_gender(gender)
    body_shape = _classify_body_shape(s_to_h, w_to_h, w_to_s, gender=norm_gender)

    front_res.update({
        "measurement_mode": "two_view_3d_ellipse",
        "shoulder_to_hip": round(s_to_h, 2),
        "waist_to_hip": round(w_to_h, 2),
        "waist_to_shoulder": round(w_to_s, 2),
        "side_depth_ratios": {k: round(v, 3) for k, v in side_depths.items()},
        "body_shape": body_shape,
        "recommended_fits": FIT_RECOMMENDATIONS[body_shape],
        "recommended_fits_by_slot": FIT_RECOMMENDATIONS_BY_SLOT[body_shape],
    })
    front_res["notes"].append(
        "Computed 3D circumference ratios from front + side views using Ramanujan ellipse estimation."
    )
    return front_res, preview_bytes


def render_body_debug_image(
    image_bytes: bytes,
    filename: str = "upload.jpg",
    gender: str = "unisex",
) -> bytes:
    _, preview_bytes = _run_analysis(
        image_bytes=image_bytes,
        filename=filename,
        build_preview=True,
        gender=gender,
        strict_pose=False,
    )
    return preview_bytes or b""
