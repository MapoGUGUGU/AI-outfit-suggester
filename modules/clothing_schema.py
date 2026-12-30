import json
import re
from typing import Any, Dict, List, Optional, Tuple

from modules.recommender import STYLE_PROFILES, normalize_category, normalize_style

CATEGORY_NAMES: Tuple[str, ...] = ("top", "bottom", "outerwear", "footwear")

MAIN_CATEGORIES: Dict[str, List[str]] = {
    "top": [
        "plain t-shirt",
        "boxy oversized t-shirt",
        "polo shirt",
        "knit polo shirt",
        "henley shirt",
        "oxford button-down shirt",
        "flannel plaid shirt",
        "linen shirt",
        "dress shirt",
        "knit sweater",
        "turtleneck",
        "pullover hoodie",
    ],
    "bottom": [
        "denim jeans",
        "pleated trouser",
        "chino pants",
        "cargo pants",
        "tailored suit pants",
        "shorts",
        "sweatpants",
        "track pants",
    ],
    "outerwear": [
        "blazer",
        "denim jacket",
        "leather jacket",
        "bomber jacket",
        "cardigan",
        "trench coat",
        "zip-up jacket",
        "overshirt",
        "chore jacket",
        "vest",
    ],
    "footwear": [
        "white sneakers",
        "running shoes",
        "chunky sneakers",
        "loafers",
        "dress shoes",
        "boots",
        "sandals",
    ],
}

FIT_LABELS_BY_CATEGORY: Dict[str, List[str]] = {
    "top": ["slim fit", "fitted fit", "regular fit", "relaxed boxy fit", "oversized fit"],
    "bottom": [
        "skinny fit",
        "slim fit",
        "tapered cut",
        "straight-leg cut",
        "regular fit",
        "relaxed fit",
        "wide-leg cut",
        "baggy fit",
    ],
    "outerwear": ["slim fit", "tailored fit", "regular fit", "relaxed fit", "oversized fit"],
    "footwear": [],
}

PATTERN_NAMES: Tuple[str, ...] = (
    "solid",
    "striped",
    "plaid",
    "graphic",
    "floral",
    "solid textured knit",
)

STYLE_NAMES: Tuple[str, ...] = tuple(STYLE_PROFILES.keys())

FABRIC_NAMES: Tuple[str, ...] = (
    "cotton",
    "denim",
    "linen",
    "knit",
    "wool",
    "leather",
    "suede",
    "nylon",
    "polyester",
    "fleece",
    "corduroy",
    "canvas",
    "twill",
    "silk",
    "mesh",
    "unknown",
)

SEASON_NAMES: Tuple[str, ...] = ("hot", "all-season", "cool", "cold")


def build_vlm_prompts(hint_category: Optional[str] = None) -> Tuple[str, str]:
    """Build deterministic system and user prompts for Qwen2.5-VL attribute extraction."""
    system_prompt = (
        "You are an expert fashion merchandiser and computer vision clothing annotator. "
        "Analyze the clothing garment shown in the image and respond ONLY with a single valid JSON object "
        "(no markdown fences, no commentary, no extra keys)."
    )

    hint_line = ""
    if hint_category in CATEGORY_NAMES:
        hint_line = (
            f"Note: Garment segmentation cropped this item as likely category '{hint_category}', "
            "but verify visually from the image.\n"
        )

    user_prompt = (
        f"{hint_line}"
        "Extract accurate fashion attributes for the primary garment shown.\n"
        "Allowed values:\n"
        f"- main_category: {list(CATEGORY_NAMES)}\n"
        f"- item_type examples by category: {json.dumps(MAIN_CATEGORIES)}\n"
        "  (prefer an exact item_type from the list above; only use a short 2-3 word label if none fit)\n"
        f"- fit_silhouette by category: {json.dumps(FIT_LABELS_BY_CATEGORY)}\n"
        "  (use 'not applicable' for footwear)\n"
        f"- pattern: {list(PATTERN_NAMES)}\n"
        f"- style (primary aesthetic): {list(STYLE_NAMES)}\n"
        f"- secondary_styles: up to 3 other compatible styles from {list(STYLE_NAMES)} "
        "(e.g. a plain white t-shirt fits casual, minimalist, streetwear, korean)\n"
        f"- fabric: {list(FABRIC_NAMES)}\n"
        "- formality: integer 1 (very casual/sporty) to 5 (formal/tailored)\n"
        f"- season: {list(SEASON_NAMES)}\n"
        "- visual_description: 1 concise sentence describing cut, collar/details, and texture\n"
        "- confidence: object with integer 0-100 confidence estimates for category, item, fit, pattern, style\n\n"
        "Return ONLY valid JSON with keys:\n"
        '{"main_category": "...", "item_type": "...", "fit_silhouette": "...", "pattern": "...", '
        '"style": "...", "secondary_styles": ["..."], "fabric": "...", "formality": 2, '
        '"season": "all-season", "visual_description": "...", '
        '"confidence": {"category": 95, "item": 90, "fit": 80, "pattern": 95, "style": 85}}'
    )
    return system_prompt, user_prompt


def parse_json_response(raw_text: str) -> Dict[str, Any]:
    """Robustly extract a JSON object from a VLM text response."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty VLM response.")

    # Strip optional markdown code fences
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]

    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("VLM response JSON is not an object.")
    return parsed


def _normalize_fit(raw_fit: Any, category: str) -> str:
    allowed = FIT_LABELS_BY_CATEGORY.get(category, [])
    if not allowed:
        return "not applicable"

    text = str(raw_fit or "").strip().lower()
    if text in allowed:
        return text

    # Keyword-based mapping into exact recommender-compatible labels
    keyword_rules = [
        ("oversized", "oversized fit"),
        ("boxy", "relaxed boxy fit"),
        ("baggy", "baggy fit"),
        ("wide", "wide-leg cut"),
        ("taper", "tapered cut"),
        ("straight", "straight-leg cut"),
        ("skinny", "skinny fit"),
        ("tailored", "tailored fit"),
        ("fitted", "fitted fit"),
        ("slim", "slim fit"),
        ("relaxed", "relaxed boxy fit" if category == "top" else "relaxed fit"),
        ("regular", "regular fit"),
    ]
    for kw, mapped in keyword_rules:
        if kw in text and mapped in allowed:
            return mapped

    return "regular fit" if "regular fit" in allowed else allowed[0]


def _normalize_pattern(raw_pattern: Any) -> str:
    text = str(raw_pattern or "solid").strip().lower()
    if text in PATTERN_NAMES:
        return text
    if any(k in text for k in ("knit", "ribbed", "waffle", "cable", "textured")):
        return "solid textured knit"
    if any(k in text for k in ("stripe", "striped", "pinstripe")):
        return "striped"
    if any(k in text for k in ("plaid", "check", "tartan", "gingham", "flannel")):
        return "plaid"
    if any(k in text for k in ("graphic", "print", "logo", "text", "illustration")):
        return "graphic"
    if any(k in text for k in ("floral", "flower", "botanical")):
        return "floral"
    return "solid"


def _normalize_item_type(raw_item: Any, category: str) -> str:
    text = str(raw_item or "").strip().lower()
    if not text:
        return MAIN_CATEGORIES[category][0]
    candidates = MAIN_CATEGORIES.get(category, [])
    if text in candidates:
        return text
    for c in candidates:
        if text == c or c in text:
            return c
    return text[:48]


def _normalize_fabric(raw_fabric: Any) -> str:
    text = str(raw_fabric or "unknown").strip().lower()
    if text in FABRIC_NAMES:
        return text
    for fab in FABRIC_NAMES:
        if fab != "unknown" and fab in text:
            return fab
    return "unknown"


def _normalize_season(raw_season: Any) -> str:
    text = str(raw_season or "all-season").strip().lower()
    if text in SEASON_NAMES:
        return text
    if any(k in text for k in ("summer", "hot", "warm", "tropical")):
        return "hot"
    if any(k in text for k in ("winter", "cold", "heavy")):
        return "cold"
    if any(k in text for k in ("fall", "autumn", "spring", "cool", "mild")):
        return "cool"
    return "all-season"


def _clamp_conf(val: Any, default: float = 80.0) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if 0.0 <= num <= 1.0:
        num *= 100.0
    return round(max(0.0, min(100.0, num)), 1)


def normalize_vlm_attributes(
    raw: Dict[str, Any],
    fallback_category: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate and normalize raw VLM JSON into strict recommender-ready fields."""
    cat = normalize_category(raw.get("main_category"))
    if cat not in CATEGORY_NAMES:
        cat = normalize_category(raw.get("item_type"))
    if cat not in CATEGORY_NAMES:
        cat = fallback_category if fallback_category in CATEGORY_NAMES else "top"

    item_type = _normalize_item_type(raw.get("item_type"), cat)
    fit = _normalize_fit(raw.get("fit_silhouette"), cat)
    pattern = _normalize_pattern(raw.get("pattern"))

    primary_style = normalize_style(raw.get("style"))
    if primary_style not in STYLE_PROFILES:
        primary_style = "casual"

    raw_sec = raw.get("secondary_styles") or []
    if isinstance(raw_sec, str):
        raw_sec = [s.strip() for s in raw_sec.split(",") if s.strip()]
    secondary_styles: List[str] = []
    for st in raw_sec:
        norm_st = normalize_style(st)
        if norm_st in STYLE_PROFILES and norm_st != primary_style and norm_st not in secondary_styles:
            secondary_styles.append(norm_st)
        if len(secondary_styles) >= 3:
            break

    default_formality = STYLE_PROFILES[primary_style]["formality"]
    try:
        formality = int(round(float(raw.get("formality", default_formality))))
        formality = max(1, min(5, formality))
    except (TypeError, ValueError):
        formality = default_formality

    fabric = _normalize_fabric(raw.get("fabric"))
    season = _normalize_season(raw.get("season"))
    desc = str(raw.get("visual_description") or "").strip()[:240]

    raw_conf = raw.get("confidence") if isinstance(raw.get("confidence"), dict) else {}
    confidence = {
        "category": _clamp_conf(raw_conf.get("category"), 90.0),
        "item": _clamp_conf(raw_conf.get("item"), 85.0),
        "fit": None if cat == "footwear" else _clamp_conf(raw_conf.get("fit"), 78.0),
        "pattern": _clamp_conf(raw_conf.get("pattern"), 88.0),
        "style": _clamp_conf(raw_conf.get("style"), 82.0),
    }

    return {
        "main_category": cat,
        "item_type": item_type,
        "fit_silhouette": fit,
        "pattern": pattern,
        "style": primary_style,
        "secondary_styles": secondary_styles,
        "fabric": fabric,
        "formality": formality,
        "season": season,
        "visual_description": desc,
        "confidence": confidence,
    }
