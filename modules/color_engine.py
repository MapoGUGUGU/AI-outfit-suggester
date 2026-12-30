from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from modules.recommender import COLOR_MAP

# Canonical color names aligned with modules/recommender.py COLOR_MAP (avoid spelling aliases)
CANONICAL_COLOR_NAMES: Tuple[str, ...] = (
    "black",
    "white",
    "off white",
    "cream",
    "beige",
    "khaki",
    "stone",
    "taupe",
    "light grey",
    "grey",
    "charcoal",
    "navy blue",
    "light blue",
    "denim",
    "blue",
    "brown",
    "dark brown",
    "camel",
    "olive green",
    "sage green",
    "forest green",
    "green",
    "red",
    "burgundy",
    "terracotta",
    "orange",
    "butter yellow",
    "yellow",
    "pink",
    "purple",
    "teal",
)


def _rgb_to_lab_float(rgb: Tuple[int, int, int]) -> np.ndarray:
    arr = np.array([[rgb]], dtype=np.uint8)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    return lab


def _lab_float_to_rgb(lab: np.ndarray) -> Tuple[int, int, int]:
    clipped = np.clip(np.round(lab), 0, 255).astype(np.uint8).reshape(1, 1, 3)
    rgb = cv2.cvtColor(clipped, cv2.COLOR_LAB2RGB)[0, 0]
    return int(rgb[0]), int(rgb[1]), int(rgb[2])


def _rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(rgb[0], rgb[1], rgb[2])


def _build_palette_lab() -> List[Tuple[str, Tuple[int, int, int], str, np.ndarray]]:
    palette = []
    for name in CANONICAL_COLOR_NAMES:
        if name not in COLOR_MAP:
            continue
        rgb, group = COLOR_MAP[name]
        palette.append((name, rgb, group, _rgb_to_lab_float(rgb)))
    return palette


_PALETTE_LAB = _build_palette_lab()


def _weighted_lab_distance(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """Perceptual LAB distance favoring chroma/undertone (a, b) over lighting-sensitive lightness (L)."""
    dl = (float(lab1[0]) - float(lab2[0])) * 0.55
    da = (float(lab1[1]) - float(lab2[1])) * 1.65
    db = (float(lab1[2]) - float(lab2[2])) * 1.65
    # Prevent warm light neutrals (cream/off-white/stone, b > 129) from matching cool greys (b < 127)
    warm_cool_penalty = 0.0
    b1, b2 = float(lab1[2]) - 128.0, float(lab2[2]) - 128.0
    if (b1 > 1.0 and b2 < -0.5) or (b1 < -1.0 and b2 > 0.5):
        warm_cool_penalty = 8.0
    return float(np.sqrt(dl * dl + da * da + db * db) + warm_cool_penalty)


def map_lab_to_named_color(lab: np.ndarray) -> Tuple[str, str, float]:
    """Return (nearest_color_name, color_group, distance)."""
    best_name = "grey"
    best_group = "neutral"
    best_dist = float("inf")

    for name, _, group, ref_lab in _PALETTE_LAB:
        dist = _weighted_lab_distance(lab, ref_lab)
        if dist < best_dist:
            best_dist = dist
            best_name = name
            best_group = group

    return best_name, best_group, best_dist


def _classify_brightness(lab_l: float) -> str:
    # OpenCV L is scaled [0..255] -> standard L* is L * 100 / 255
    l_star = lab_l * 100.0 / 255.0
    if l_star < 35.0:
        return "dark"
    if l_star > 72.0:
        return "light"
    return "medium"


def _classify_undertone(lab_a: float, lab_b: float) -> str:
    # OpenCV a, b are centered at 128; +b = warm/yellow, -b = cool/blue
    da = lab_a - 128.0
    db = lab_b - 128.0
    chroma = float(np.hypot(da, db))
    if chroma < 4.5:
        return "neutral"
    if db >= 4.0 or (da >= 5.0 and db >= -1.0):
        return "warm"
    if db <= -4.0:
        return "cool"
    return "neutral"


def extract_dominant_colors(
    rgb_image: np.ndarray,
    binary_mask: Optional[np.ndarray] = None,
    k: int = 3,
    max_samples: int = 20000,
) -> Dict[str, Any]:
    """Extract accurate primary & secondary garment colors via CIELAB K-Means on masked pixels."""
    if rgb_image is None or rgb_image.size == 0:
        raise ValueError("Empty RGB image provided to color engine.")

    h, w = rgb_image.shape[:2]

    if binary_mask is not None:
        mask = (binary_mask > 0).astype(np.uint8)
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        # Erode slightly to drop background halo pixels along garment edges
        erode_px = max(2, min(h, w) // 80)
        kernel = np.ones((erode_px, erode_px), dtype=np.uint8)
        eroded = cv2.erode(mask, kernel, iterations=1)
        if int(eroded.sum()) >= 200:
            mask = eroded

        pixels = rgb_image[mask > 0]
        if len(pixels) < 50:
            pixels = rgb_image.reshape(-1, 3)
    else:
        # Fallback if no mask: focus on inner 60% center region
        y0, y1 = int(h * 0.2), max(int(h * 0.8), int(h * 0.2) + 1)
        x0, x1 = int(w * 0.2), max(int(w * 0.8), int(w * 0.2) + 1)
        pixels = rgb_image[y0:y1, x0:x1].reshape(-1, 3)

    # Uniformly subsample for fast, deterministic clustering
    if len(pixels) > max_samples:
        idx = np.linspace(0, len(pixels) - 1, max_samples, dtype=np.int32)
        pixels = pixels[idx]

    lab_pixels = cv2.cvtColor(pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)

    # Trim extreme specular glare / deep fold shadows only when dynamic range is wide
    l_vals = lab_pixels[:, 0]
    p05, p95 = np.percentile(l_vals, [5, 95])
    if (p95 - p05) > 35.0:
        trimmed = lab_pixels[(l_vals >= p05) & (l_vals <= p95)]
        if len(trimmed) >= 100:
            lab_pixels = trimmed

    num_clusters = min(k, max(1, len(np.unique(lab_pixels, axis=0))))
    if num_clusters == 1:
        centers = np.mean(lab_pixels, axis=0, keepdims=True).astype(np.float32)
        ratios = [1.0]
        primary_cluster_pixels = lab_pixels
    else:
        cv2.setRNGSeed(42)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
        _, labels, centers = cv2.kmeans(
            lab_pixels,
            num_clusters,
            None,
            criteria,
            3,
            cv2.KMEANS_PP_CENTERS,
        )
        counts = np.bincount(labels.flatten(), minlength=num_clusters).astype(np.float32)
        order = np.argsort(-counts)
        centers = centers[order]
        ratios = (counts[order] / counts.sum()).tolist()
        primary_cluster_pixels = lab_pixels[labels.flatten() == int(order[0])]

    # Use upper-mid lightness (p65) inside the dominant cluster to compensate for fabric fold shadows
    primary_lab = centers[0].copy()
    if len(primary_cluster_pixels) >= 50:
        primary_lab[0] = float(np.percentile(primary_cluster_pixels[:, 0], 65))
    primary_rgb = _lab_float_to_rgb(primary_lab)
    primary_hex = _rgb_to_hex(primary_rgb)
    primary_name, primary_group, primary_dist = map_lab_to_named_color(primary_lab)

    # Secondary color if distinct cluster covers >= 18% of the garment
    secondary_name: Optional[str] = None
    secondary_hex: Optional[str] = None
    if len(centers) >= 2 and ratios[1] >= 0.18:
        inter_dist = _weighted_lab_distance(primary_lab, centers[1])
        if inter_dist >= 18.0:
            sec_rgb = _lab_float_to_rgb(centers[1])
            sec_name, _, _ = map_lab_to_named_color(centers[1])
            if sec_name != primary_name:
                secondary_name = sec_name
                secondary_hex = _rgb_to_hex(sec_rgb)

    # Map LAB distance (typically 0..60) into a 0..100 confidence score
    color_conf = round(max(45.0, min(99.5, 100.0 - primary_dist * 0.9)), 1)

    return {
        "primary_color": primary_name,
        "primary_hex": primary_hex,
        "primary_rgb": list(primary_rgb),
        "color_group": primary_group,
        "secondary_color": secondary_name,
        "secondary_hex": secondary_hex,
        "brightness": _classify_brightness(float(primary_lab[0])),
        "undertone": _classify_undertone(float(primary_lab[1]), float(primary_lab[2])),
        "primary_coverage_pct": round(ratios[0] * 100.0, 1),
        "color_confidence": color_conf,
    }
