import colorsys
import itertools
import math
from typing import Any, Dict, List, Optional, Tuple

# ------------------------------------------------------------------
# 1. CONFIGURATION: STYLES, BODY SHAPE RULES, AND COLOR PALETTE
# ------------------------------------------------------------------
STYLE_ALIASES = {
    "casual": "casual",
    "streetwear": "streetwear",
    "street": "streetwear",
    "smart casual": "smart casual",
    "semi formal": "smart casual",
    "business casual": "smart casual",
    "old money": "old money",
    "quiet luxury": "old money",
    "classic": "old money",
    "formal": "formal",
    "athleisure": "sporty",
    "retro": "vintage",
    "boho": "bohemian",
    "k fashion": "korean",
    "korean minimalist": "korean",
    "clean look": "minimalist",
    "clean": "minimalist",
    "academia": "dark academia",
}

# Tinggal tambah 1 baris di sini kalau nanti ada style baru.
# Semua fungsi (recommend, rate, style dari lemari, & wardrobe gap) otomatis ikut membacanya.
STYLE_PROFILES: Dict[str, Dict[str, int]] = {
    "streetwear":    {"formality": 1, "relaxed": 5},
    "sporty":        {"formality": 1, "relaxed": 5},
    "gorpcore":      {"formality": 1, "relaxed": 4},
    "grunge":        {"formality": 1, "relaxed": 4},
    "y2k":           {"formality": 1, "relaxed": 4},
    "bohemian":      {"formality": 2, "relaxed": 5},
    "casual":        {"formality": 2, "relaxed": 4},
    "vintage":       {"formality": 2, "relaxed": 3},
    "workwear":      {"formality": 2, "relaxed": 3},
    "korean":        {"formality": 3, "relaxed": 3},
    "minimalist":    {"formality": 3, "relaxed": 3},
    "smart casual":  {"formality": 3, "relaxed": 2},
    "preppy":        {"formality": 3, "relaxed": 2},
    "dark academia": {"formality": 4, "relaxed": 2},
    "old money":     {"formality": 4, "relaxed": 2},
    "formal":        {"formality": 5, "relaxed": 1},
}

# Aligned with the 5 body shapes from Module 2 (MediaPipe)
BODY_SHAPE_RULES = {
    "inverted_triangle": {
        "top_good": ["regular", "slim", "fitted", "tailored"],
        "top_avoid": ["oversized", "compression"],
        "bottom_good": ["wide", "straight", "relaxed", "baggy"],
        "bottom_avoid": ["skinny"],
    },
    "pear": {
        "top_good": ["relaxed", "boxy", "oversized", "structured", "regular"],
        "top_avoid": ["skinny", "tight"],
        "bottom_good": ["straight", "tapered", "regular", "wide"],
        "bottom_avoid": ["skinny"],
    },
    "hourglass": {
        "top_good": ["slim", "fitted", "regular", "tailored"],
        "top_avoid": ["oversized"],
        "bottom_good": ["straight", "tapered", "slim", "wide"],
        "bottom_avoid": [],
    },
    "apple": {
        "top_good": ["regular", "relaxed", "straight", "boxy"],
        "top_avoid": ["skinny", "tight", "slim"],
        "bottom_good": ["straight", "tapered", "regular"],
        "bottom_avoid": ["skinny", "tight"],
    },
    "rectangle": {
        "top_good": ["slim", "regular", "relaxed", "boxy", "oversized"],
        "top_avoid": [],
        "bottom_good": ["straight", "tapered", "wide", "relaxed"],
        "bottom_avoid": [],
    },
}

BODY_SHAPE_STYLE_NOTES: Dict[str, Dict[str, Any]] = {
    "inverted_triangle": {
        "preferred_styles": [
            "streetwear", "korean", "smart casual", "old money",
            "minimalist", "workwear", "gorpcore",
        ],
        "reason": (
            "Clean, regular, or streamlined tops paired with straight, relaxed, or wide-leg "
            "bottoms add lower-body volume to balance broader shoulders."
        ),
    },
    "pear": {
        "preferred_styles": [
            "smart casual", "korean", "minimalist", "old money",
            "preppy", "dark academia", "vintage",
        ],
        "reason": (
            "Structured, boxy, or layered tops draw attention upward and balance "
            "wider hips alongside straight or tapered bottoms."
        ),
    },
    "hourglass": {
        "preferred_styles": [
            "old money", "formal", "smart casual", "minimalist",
            "korean", "preppy", "vintage",
        ],
        "reason": (
            "Fitted, tailored, and regular silhouettes highlight natural waist "
            "proportions without hiding structure."
        ),
    },
    "apple": {
        "preferred_styles": [
            "minimalist", "smart casual", "old money", "korean",
            "casual", "workwear", "bohemian",
        ],
        "reason": (
            "Regular or relaxed drapes paired with clean straight or tapered bottoms "
            "create a sleek, balanced vertical line."
        ),
    },
    "rectangle": {
        "preferred_styles": [
            "streetwear", "korean", "minimalist", "smart casual",
            "old money", "vintage", "gorpcore", "workwear",
        ],
        "reason": (
            "Versatile frame—layering, boxy cuts, and varied top-to-bottom proportions "
            "help build shape and visual depth."
        ),
    },
}

# Rekomendasi contoh item belanja per style (fallback otomatis kalau style baru belum didaftarkan)
STYLE_STARTER_ITEMS: Dict[str, Dict[str, str]] = {
    "streetwear": {
        "top": "heavyweight boxy t-shirt",
        "bottom": "cargo pants or baggy jeans",
        "outerwear": "bomber jacket or oversized hoodie",
        "footwear": "chunky sneakers",
    },
    "sporty": {
        "top": "athletic tee or jersey",
        "bottom": "joggers or track pants",
        "outerwear": "zip-up track jacket",
        "footwear": "running sneakers",
    },
    "gorpcore": {
        "top": "technical tee or utility shirt",
        "bottom": "nylon cargo or parachute pants",
        "outerwear": "windbreaker or shell jacket",
        "footwear": "trail sneakers",
    },
    "grunge": {
        "top": "washed graphic or band tee",
        "bottom": "relaxed distressed jeans",
        "outerwear": "flannel overshirt",
        "footwear": "combat boots or canvas sneakers",
    },
    "y2k": {
        "top": "retro graphic tee",
        "bottom": "baggy washed denim",
        "outerwear": "track jacket or denim jacket",
        "footwear": "retro runner sneakers",
    },
    "bohemian": {
        "top": "relaxed linen shirt",
        "bottom": "loose linen or cotton pants",
        "outerwear": "lightweight open cardigan",
        "footwear": "suede loafers or leather sandals",
    },
    "casual": {
        "top": "plain cotton t-shirt or casual shirt",
        "bottom": "chinos or straight jeans",
        "outerwear": "denim jacket or overshirt",
        "footwear": "minimalist sneakers",
    },
    "vintage": {
        "top": "retro knit polo or striped tee",
        "bottom": "straight-leg trousers or classic denim",
        "outerwear": "harrington or suede jacket",
        "footwear": "retro low-top sneakers or loafers",
    },
    "workwear": {
        "top": "heavyweight tee or chambray shirt",
        "bottom": "carpenter or fatigue pants",
        "outerwear": "chore jacket or canvas overshirt",
        "footwear": "leather boots or rugged sneakers",
    },
    "korean": {
        "top": "relaxed knit sweater or crisp shirt",
        "bottom": "wide pleated trousers",
        "outerwear": "cropped jacket or tailored coat",
        "footwear": "minimalist leather sneakers or loafers",
    },
    "minimalist": {
        "top": "solid heavyweight tee or poplin shirt",
        "bottom": "straight tailored trousers",
        "outerwear": "clean structured overshirt",
        "footwear": "clean leather sneakers",
    },
    "smart casual": {
        "top": "oxford button-down or knit polo",
        "bottom": "chinos or tailored trousers",
        "outerwear": "unstructured blazer or cardigan",
        "footwear": "leather loafers or clean sneakers",
    },
    "preppy": {
        "top": "oxford shirt or striped polo",
        "bottom": "pleated chinos",
        "outerwear": "knit vest or blazer",
        "footwear": "penny loafers",
    },
    "dark academia": {
        "top": "turtleneck or button-down shirt",
        "bottom": "wool pleated trousers",
        "outerwear": "structured blazer or tweed jacket",
        "footwear": "leather derbies or loafers",
    },
    "old money": {
        "top": "linen shirt or fine-knit polo",
        "bottom": "tailored pleated trousers",
        "outerwear": "classic navy blazer or cable-knit sweater",
        "footwear": "suede loafers",
    },
    "formal": {
        "top": "crisp dress shirt",
        "bottom": "tailored suit trousers",
        "outerwear": "matching suit blazer",
        "footwear": "leather oxford or derby shoes",
    },
}

# (RGB tuple, group: "neutral" | "classic" | "accent")
COLOR_MAP = {
    "off white":     ((245, 242, 235), "neutral"),
    "off-white":     ((245, 242, 235), "neutral"),
    "dark grey":     ((70, 72, 76),    "neutral"),
    "dark gray":     ((70, 72, 76),    "neutral"),
    "light grey":    ((195, 198, 202), "neutral"),
    "light gray":    ((195, 198, 202), "neutral"),
    "charcoal":      ((54, 57, 63),    "neutral"),
    "white":         ((250, 250, 250), "neutral"),
    "cream":         ((244, 234, 213), "neutral"),
    "ivory":         ((248, 244, 227), "neutral"),
    "beige":         ((219, 202, 173), "neutral"),
    "stone":         ((198, 190, 176), "neutral"),
    "taupe":         ((145, 132, 120), "neutral"),
    "grey":          ((140, 144, 150), "neutral"),
    "gray":          ((140, 144, 150), "neutral"),
    "silver":        ((192, 194, 198), "neutral"),
    "black":         ((25, 25, 28),    "neutral"),

    "navy blue":     ((28, 43, 74),    "classic"),
    "dark blue":     ((32, 50, 88),    "classic"),
    "light blue":    ((145, 180, 215), "classic"),
    "sky blue":      ((135, 195, 230), "classic"),
    "sage green":    ((138, 154, 132), "classic"),
    "sage":          ((138, 154, 132), "classic"),
    "olive green":   ((85, 98, 62),    "classic"),
    "forest green":  ((40, 80, 56),    "classic"),
    "dark brown":    ((72, 48, 34),    "classic"),
    "light brown":   ((155, 114, 78),  "classic"),
    "navy":          ((28, 43, 74),    "classic"),
    "denim":         ((92, 122, 160),  "classic"),
    "indigo":        ((46, 62, 118),   "classic"),
    "olive":         ((85, 98, 62),    "classic"),
    "khaki":         ((182, 162, 122), "classic"),
    "camel":         ((185, 140, 92),  "classic"),
    "tan":           ((190, 150, 108), "classic"),
    "brown":         ((105, 68, 44),   "classic"),

    "butter yellow": ((243, 225, 148), "accent"),
    "terracotta":    ((196, 102, 74),  "accent"),
    "burgundy":      ((115, 32, 48),   "accent"),
    "maroon":        ((118, 28, 36),   "accent"),
    "emerald":       ((24, 132, 92),   "accent"),
    "lavender":      ((178, 152, 216), "accent"),
    "mustard":       ((208, 166, 48),  "accent"),
    "purple":        ((120, 65, 155),  "accent"),
    "orange":        ((225, 120, 42),  "accent"),
    "yellow":        ((232, 198, 64),  "accent"),
    "green":         ((52, 130, 74),   "accent"),
    "rust":          ((176, 74, 48),   "accent"),
    "mint":          ((142, 212, 184), "accent"),
    "red":           ((190, 42, 48),   "accent"),
    "blue":          ((56, 106, 186),  "accent"),
    "pink":          ((228, 152, 174), "accent"),
    "teal":          ((36, 128, 130),  "accent"),
}

WARM_COLORS = {
    "off white", "off-white", "cream", "ivory", "beige", "stone", "taupe",
    "khaki", "camel", "tan", "brown", "dark brown", "light brown",
    "olive", "olive green", "terracotta", "rust", "mustard", "orange",
    "yellow", "butter yellow",
}

COOL_COLORS = {
    "white", "black", "charcoal", "grey", "gray", "light grey", "light gray",
    "dark grey", "dark gray", "silver", "navy", "navy blue", "dark blue",
    "light blue", "sky blue", "blue", "denim", "indigo", "emerald", "mint",
    "teal", "lavender", "purple", "burgundy", "maroon", "pink",
}

LIGHT_SEPARATORS = {
    "white", "off white", "off-white", "cream", "ivory",
    "beige", "stone", "light grey", "light gray", "grey", "gray", "silver",
}

RECOMMENDED_COLORS_BY_SLOT = {
    "top": ["white", "cream", "black", "navy", "grey"],
    "bottom": ["black", "charcoal", "navy", "olive", "beige"],
    "outerwear": ["black", "navy", "olive", "charcoal", "camel"],
    "footwear": ["white", "black", "grey", "dark brown"],
}

CATEGORY_MAP = {
    "top": {
        "top", "tops", "shirt", "t-shirt", "polo", "sweater",
        "knitwear", "blouse", "flannel",
    },
    "bottom": {
        "bottom", "bottoms", "pants", "pant", "trousers", "trouser",
        "jeans", "jean", "chinos", "chino", "shorts", "skirt",
    },
    "outerwear": {
        "outerwear", "jacket", "coat", "blazer", "cardigan",
        "overshirt", "hoodie", "vest",
    },
    "footwear": {
        "footwear", "shoes", "shoe", "sneakers", "sneaker",
        "boots", "boot", "loafers", "loafer",
    },
}

SEASON_COMPATIBILITY = {
    "hot": {"hot": 1.0, "all-season": 0.9, "cool": 0.45, "cold": 0.1},
    "all-season": {"hot": 0.9, "all-season": 1.0, "cool": 0.9, "cold": 0.7},
    "cool": {"hot": 0.55, "all-season": 0.95, "cool": 1.0, "cold": 0.85},
    "cold": {"hot": 0.15, "all-season": 0.75, "cool": 0.9, "cold": 1.0},
}

HEAVY_FABRICS = {"wool", "fleece", "corduroy", "leather", "suede"}
BREATHABLE_FABRICS = {"linen", "cotton", "mesh", "silk"}


# ------------------------------------------------------------------
# 2. NORMALIZATION & HYBRID SIGNAL HELPERS
# ------------------------------------------------------------------
def normalize_style(raw_style: Any) -> str:
    text = str(raw_style or "casual").strip().lower()
    text = " ".join(text.replace("-", " ").replace("_", " ").split())
    return STYLE_ALIASES.get(text, text)


def style_compatibility(item_style: Any, target_style: Any) -> float:
    s1 = normalize_style(item_style)
    s2 = normalize_style(target_style)
    if s1 == s2:
        return 1.0
    p1 = STYLE_PROFILES.get(s1)
    p2 = STYLE_PROFILES.get(s2)
    if not p1 or not p2:
        return 0.5
    dist = abs(p1["formality"] - p2["formality"]) + abs(p1["relaxed"] - p2["relaxed"])
    return round(max(0.0, 1.0 - dist / 8.0), 2)


def item_style_compatibility(item: Dict[str, Any], target_style: Any) -> float:
    """Evaluate style match using both primary style and hybrid secondary_styles."""
    primary_compat = style_compatibility(item.get("style", "casual"), target_style)
    sec_styles = item.get("secondary_styles") or []
    if not isinstance(sec_styles, list) or not sec_styles:
        return primary_compat

    best_sec = max(style_compatibility(sec, target_style) for sec in sec_styles)
    # Secondary style match counts strongly (0.92x) so versatile basics shine across styles
    return round(max(primary_compat, best_sec * 0.92), 2)


def _item_formality(item: Dict[str, Any]) -> Tuple[int, str]:
    st = normalize_style(item.get("style", "casual"))
    raw_formality = item.get("formality")
    if isinstance(raw_formality, (int, float)) and 1 <= int(round(raw_formality)) <= 5:
        return int(round(raw_formality)), st
    profile = STYLE_PROFILES.get(st)
    return (profile["formality"] if profile else 2), st


def get_formality_gap(items: List[Dict[str, Any]]) -> int:
    levels = [_item_formality(it)[0] for it in items]
    if len(levels) < 2:
        return 0
    return max(levels) - min(levels)


def normalize_body_shape(body_profile: Optional[Dict[str, Any]]) -> str:
    raw = (body_profile or {}).get("body_shape") or "rectangle"
    return "_".join(str(raw).strip().lower().replace("-", " ").split())


def normalize_category(raw_cat: Any) -> str:
    key = str(raw_cat or "").strip().lower()
    for slot, keywords in CATEGORY_MAP.items():
        if key in keywords:
            return slot
    matches = [
        (len(kw), slot)
        for slot, keywords in CATEGORY_MAP.items()
        for kw in keywords
        if kw in key
    ]
    if matches:
        matches.sort(reverse=True)
        return matches[0][1]
    return "other"


def normalize_color(raw_color: Any):
    text = str(raw_color or "grey").strip().lower()
    for key in sorted(COLOR_MAP.keys(), key=len, reverse=True):
        if key in text:
            rgb, group = COLOR_MAP[key]
            return key, rgb, group
    return text, (140, 140, 140), "accent"


def _infer_item_undertone(item: Dict[str, Any]) -> str:
    explicit = str(item.get("undertone") or "").strip().lower()
    if explicit in {"warm", "cool", "neutral"}:
        return explicit
    color_name, _, _ = normalize_color(item.get("primary_color", "grey"))
    if color_name in WARM_COLORS:
        return "warm"
    if color_name in COOL_COLORS:
        return "cool"
    return "neutral"


def is_solid_pattern(raw_pattern: Any) -> bool:
    text = str(raw_pattern or "solid").strip().lower()
    return any(k in text for k in ["solid", "plain", "none", "unpatterned", "polos"])


def fit_matches(fit_text: Any, keywords: List[str]) -> bool:
    text = str(fit_text or "").strip().lower()
    return any(k in text for k in keywords)


def _item_label(item: Dict[str, Any]) -> str:
    return str(item.get("name") or item.get("item_type") or "item")


def _serialize_slot_detail(item: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not item:
        return None
    return {
        "id": item.get("id"),
        "name": _item_label(item),
        "main_category": item.get("main_category"),
        "item_type": item.get("item_type"),
        "primary_color": item.get("primary_color"),
        "primary_hex": item.get("primary_hex"),
        "fit_silhouette": item.get("fit_silhouette"),
        "style": item.get("style"),
        "secondary_styles": item.get("secondary_styles") or [],
        "fabric": item.get("fabric"),
        "season": item.get("season"),
        "image_url": item.get("image_url"),
        "cutout_url": item.get("cutout_url"),
    }


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> Optional[float]:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return None
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 1e-8 or norm_b <= 1e-8:
        return None
    return dot / (norm_a * norm_b)


def _starter_item_name(style: str, slot: str) -> str:
    style_items = STYLE_STARTER_ITEMS.get(style, {})
    if slot in style_items:
        return style_items[slot]
    fallback = {
        "top": f"solid {style} top",
        "bottom": f"versatile {style} trousers/pants",
        "outerwear": f"structured {style} outer layer",
        "footwear": "clean neutral footwear",
    }
    return fallback.get(slot, f"{style} {slot}")


# ------------------------------------------------------------------
# 3. SCORING FUNCTIONS (BASE 100 PTS + HYBRID AI VISUAL & SEASON SIGNALS)
# ------------------------------------------------------------------
def score_style(items: List[Dict[str, Any]], target_style: str):
    """Style match (using primary + secondary styles) & formality cohesion (max 30 points)."""
    if not items:
        return 0.0, [], ["No items provided to score."]

    target = normalize_style(target_style)
    compat_values = []
    formality_entries = []
    for item in items:
        compat_values.append(item_style_compatibility(item, target))
        formality_entries.append(_item_formality(item))

    avg_compat = sum(compat_values) / len(compat_values)
    min_compat = min(compat_values)
    effective_compat = (0.65 * avg_compat) + (0.35 * min_compat)
    base_pts = effective_compat * 24.0

    reasons, tips = [], []
    clash_penalty = 0.0
    if len(formality_entries) >= 2:
        low_entry = min(formality_entries, key=lambda x: x[0])
        high_entry = max(formality_entries, key=lambda x: x[0])
        gap = high_entry[0] - low_entry[0]
    else:
        gap = 0

    if gap <= 1:
        cohesion_pts = 6.0
        reasons.append(f"Cohesive formality for {target} look.")
    elif gap == 2:
        cohesion_pts = 3.0
        tips.append("Slight style formality mix; keep accessories simple.")
    elif gap == 3:
        cohesion_pts = 0.0
        clash_penalty = 6.0
        tips.append(
            f"Formality levels clash significantly ({low_entry[1]} vs {high_entry[1]})."
        )
    else:
        cohesion_pts = 0.0
        clash_penalty = 10.0
        tips.append(
            f"Severe formality clash ({low_entry[1]} vs {high_entry[1]}); swap one piece."
        )

    if avg_compat >= 0.85 and min_compat >= 0.6:
        reasons.append(f"Strong alignment with '{target}' style.")
    elif max(compat_values) < 0.6:
        tips.append(f"Pieces lean far from your '{target}' target style.")
    elif avg_compat < 0.6 or min_compat < 0.4:
        tips.append(f"Some pieces lean away from your '{target}' target style.")

    total = max(0.0, min(30.0, round(base_pts + cohesion_pts - clash_penalty, 1)))
    return total, reasons, tips


def score_body_fit(top: Dict[str, Any], bottom: Dict[str, Any], body_profile: Optional[Dict[str, Any]]):
    """Body shape & silhouette balance (max 30 points)."""
    shape = normalize_body_shape(body_profile)
    rules = BODY_SHAPE_RULES.get(shape, BODY_SHAPE_RULES["rectangle"])

    top_fit = top.get("fit_silhouette") or "regular fit"
    bot_fit = bottom.get("fit_silhouette") or "straight-leg cut"

    reasons, tips = [], []

    # Top silhouette score (max 12)
    if fit_matches(top_fit, rules["top_good"]):
        top_pts = 12.0
    elif fit_matches(top_fit, rules["top_avoid"]):
        top_pts = 4.0
        tips.append(f"'{top_fit}' top is less flattering for {shape} shape.")
    elif fit_matches(top_fit, ["regular"]):
        top_pts = 9.0
    else:
        top_pts = 7.0

    # Bottom silhouette score (max 12)
    if fit_matches(bot_fit, rules["bottom_good"]):
        bot_pts = 12.0
    elif fit_matches(bot_fit, rules["bottom_avoid"]):
        bot_pts = 4.0
        tips.append(f"'{bot_fit}' bottom is less balanced for {shape} shape.")
    elif fit_matches(bot_fit, ["regular", "straight"]):
        bot_pts = 9.0
    else:
        bot_pts = 7.0

    # Proportion balance score between top & bottom (max 6)
    top_loose = fit_matches(top_fit, ["relaxed", "boxy", "oversized", "baggy"])
    top_fitted = fit_matches(top_fit, ["slim", "fitted", "tight", "tailored"])
    bot_wide = fit_matches(bot_fit, ["wide", "baggy", "relaxed"])
    bot_slim = fit_matches(bot_fit, ["slim", "skinny", "tapered"])

    if (top_loose and not bot_wide) or (top_fitted and bot_wide):
        prop_pts = 6.0
        reasons.append(f"Balanced top-to-bottom proportions for {shape}.")
    elif top_loose and bot_wide:
        prop_pts = 4.0
        tips.append("Both top and bottom are loose; consider tucking in or choosing one trimmer piece.")
    elif top_fitted and bot_slim and shape != "hourglass":
        prop_pts = 4.0
        tips.append("All-slim silhouette can look rigid; try adding structure or a slightly wider cut.")
    else:
        prop_pts = 5.0

    if top_pts == 12.0 and bot_pts == 12.0:
        reasons.append(f"Fits match body profile recommendation for '{shape}'.")

    total = max(0.0, min(30.0, round(top_pts + bot_pts + prop_pts, 1)))
    return total, reasons, tips


def score_color_harmony(
    items: List[Dict[str, Any]],
    body_profile: Optional[Dict[str, Any]] = None,
):
    """Color theory harmony using RGB->HSV, fashion groups, and optional skin undertone (max 25 points)."""
    parsed = [normalize_color(it.get("primary_color", "grey")) for it in items]
    seen_names = set()
    unique_colors = []
    for name, rgb, group in parsed:
        if name not in seen_names:
            seen_names.add(name)
            unique_colors.append((name, rgb, group))

    classics = [c for c in unique_colors if c[2] == "classic"]
    accents = [c for c in unique_colors if c[2] == "accent"]
    has_light_separator = any(n in LIGHT_SEPARATORS for n in seen_names)

    reasons, tips = [], []
    score = 22.0

    if len(accents) == 0:
        score = 24.0
        reasons.append("Timeless neutral/classic color palette.")
        has_black = "black" in seen_names
        has_dark_brown = any(n in {"dark brown", "brown"} for n in seen_names)
        has_navy = any(n in {"navy", "navy blue", "dark blue"} for n in seen_names)

        if has_black and has_dark_brown and not has_light_separator:
            score -= 2.0
            tips.append("Black + dark brown can look muted; add cream/white contrast if layering.")
        elif has_black and has_navy and not has_light_separator:
            score -= 1.5
            tips.append("Black + dark navy are close in value; separate them with a white/cream/grey piece.")
    elif len(accents) == 1:
        if classics:
            score = 23.5
            reasons.append(f"'{accents[0][0]}' accent pairs cleanly with classic base tones.")
        else:
            score = 24.5
            reasons.append(f"'{accents[0][0]}' pops cleanly against neutral pieces.")
    elif len(accents) == 2:
        (n1, rgb1, _), (n2, rgb2, _) = accents[0], accents[1]
        h1 = colorsys.rgb_to_hsv(*(v / 255.0 for v in rgb1))[0] * 360
        h2 = colorsys.rgb_to_hsv(*(v / 255.0 for v in rgb2))[0] * 360
        hue_diff = min(abs(h1 - h2), 360 - abs(h1 - h2))

        if hue_diff <= 20:
            score = 22.0
            reasons.append(f"Monochromatic harmony ({n1} & {n2}).")
        elif hue_diff <= 45:
            score = 21.5
            reasons.append(f"Analogous color pairing ({n1} & {n2}).")
        elif 155 <= hue_diff <= 205:
            score = 20.0
            reasons.append(f"Bold complementary contrast ({n1} & {n2}).")
            tips.append("Keep footwear/outerwear neutral to anchor this contrast.")
        else:
            score = 13.0
            tips.append(f"'{n1}' and '{n2}' may compete visually; swap one for a neutral tone.")
    else:
        score = 10.0
        tips.append("Too many accent colors in one outfit (3+); limit to 1 accent + neutrals.")

    # Skin undertone harmony bonus near the face (top / outerwear)
    skin_tone = str((body_profile or {}).get("skin_undertone") or "").strip().lower()
    if skin_tone in {"warm", "cool", "neutral"}:
        face_items = [
            it for it in items
            if normalize_category(it.get("main_category", "")) in {"top", "outerwear"}
        ]
        if face_items:
            face_undertones = {_infer_item_undertone(it) for it in face_items}
            if skin_tone == "neutral" or skin_tone in face_undertones or "neutral" in face_undertones:
                score += 1.0
                if skin_tone in face_undertones:
                    reasons.append(f"Upper-body colors complement your {skin_tone} skin undertone.")
            else:
                score -= 0.5
                tips.append(f"Adding a {skin_tone}-toned or neutral top near your face can flatter your undertone more.")
    else:
        # Preserve legacy 25.0 max when no skin_undertone metadata is provided
        if score >= 24.0:
            score = 25.0

    total = max(0.0, min(25.0, round(score, 1)))
    return total, reasons, tips


def score_pattern(items: List[Dict[str, Any]]):
    """Pattern balance (max 15 points)."""
    patterned = [it for it in items if not is_solid_pattern(it.get("pattern", "solid"))]
    count = len(patterned)

    if count == 0:
        return 15.0, ["Clean all-solid pairing; easy to wear and refine."], []
    elif count == 1:
        item_type = patterned[0].get("item_type", "item")
        return 14.0, [f"Single focal pattern ({item_type}) balanced by solid pieces."], []
    elif count == 2:
        return 7.0, [], ["Two patterned items may clash; swap one for a solid piece."]
    else:
        return 3.0, [], ["Too many patterns at once; stick to max 1 patterned piece."]


def score_visual_compatibility(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    AI visual compatibility score using saved 512-dim FashionCLIP embeddings.
    Returns an adjustment in [-4.0, +5.0] plus a normalized 0..10 visual coherence score.
    """
    embedded = [
        it["embedding"]
        for it in items
        if isinstance(it.get("embedding"), list) and len(it["embedding"]) >= 64
    ]
    if len(embedded) < 2:
        return {
            "available": False,
            "mean_cosine": None,
            "visual_score_10": None,
            "adjustment": 0.0,
            "reasons": [],
            "tips": [],
        }

    sims: List[float] = []
    for i in range(len(embedded)):
        for j in range(i + 1, len(embedded)):
            sim = _cosine_similarity(embedded[i], embedded[j])
            if sim is not None:
                sims.append(sim)

    if not sims:
        return {
            "available": False,
            "mean_cosine": None,
            "visual_score_10": None,
            "adjustment": 0.0,
            "reasons": [],
            "tips": [],
        }

    mean_cos = sum(sims) / len(sims)
    # Cross-category FashionCLIP cosine typically lies around 0.15 (clash) .. 0.45+ (very cohesive)
    visual_score_10 = round(max(0.0, min(10.0, ((mean_cos - 0.12) / 0.34) * 10.0)), 1)

    reasons, tips = [], []
    if mean_cos >= 0.36:
        adjustment = 4.0
        reasons.append(f"Strong FashionCLIP visual aesthetic coherence ({mean_cos:.2f}).")
    elif mean_cos >= 0.27:
        adjustment = 2.0
        reasons.append(f"Good visual coherence across garment textures and vibe ({mean_cos:.2f}).")
    elif mean_cos >= 0.20:
        adjustment = 0.0
    else:
        adjustment = -3.0
        tips.append("FashionCLIP visual vibe feels mismatched across pieces; consider a closer pairing.")

    return {
        "available": True,
        "mean_cosine": round(mean_cos, 3),
        "visual_score_10": visual_score_10,
        "adjustment": adjustment,
        "reasons": reasons,
        "tips": tips,
    }


def score_season_and_fabric(
    items: List[Dict[str, Any]],
    target_season: Optional[str] = None,
) -> Dict[str, Any]:
    """Optional weather/season & fabric comfort adjustment when target_season is specified."""
    if not target_season:
        return {"applied": False, "adjustment": 0.0, "reasons": [], "tips": []}

    season = str(target_season).strip().lower()
    compat_map = SEASON_COMPATIBILITY.get(season)
    if not compat_map:
        return {"applied": False, "adjustment": 0.0, "reasons": [], "tips": []}

    scores = []
    heavy_in_hot = []
    for it in items:
        it_season = str(it.get("season") or "all-season").strip().lower()
        scores.append(compat_map.get(it_season, 0.85))
        fabric = str(it.get("fabric") or "unknown").strip().lower()
        if season == "hot" and fabric in HEAVY_FABRICS:
            heavy_in_hot.append(_item_label(it))

    avg_s = sum(scores) / len(scores)
    reasons, tips = [], []
    adjustment = 0.0

    if avg_s >= 0.88 and not heavy_in_hot:
        adjustment = 2.0
        reasons.append(f"Fabrics and layering suit '{season}' weather well.")
    elif avg_s < 0.60 or heavy_in_hot:
        adjustment = -5.0 if heavy_in_hot else -3.5
        if heavy_in_hot:
            tips.append(f"Heavy fabric ({', '.join(heavy_in_hot)}) may feel too warm for '{season}' weather.")
        else:
            tips.append(f"Some pieces are better suited for a different season than '{season}'.")

    return {
        "applied": True,
        "target_season": season,
        "adjustment": adjustment,
        "reasons": reasons,
        "tips": tips,
    }


def confidence_label(score: float, style_gap: int = 0, style_pts: float = 30.0) -> str:
    if score >= 85 and style_gap <= 1 and style_pts >= 22.0:
        return "very_high"
    if score >= 72 and style_gap <= 2 and style_pts >= 15.0:
        return "high"
    if score >= 58 and style_gap <= 3 and style_pts >= 6.0:
        return "moderate"
    return "low"


# ------------------------------------------------------------------
# 4. CORE ENGINE: EVALUATE, RECOMMEND, AND RATE CUSTOM OUTFIT
# ------------------------------------------------------------------
def evaluate_outfit(
    top: Dict[str, Any],
    bottom: Dict[str, Any],
    outerwear: Optional[Dict[str, Any]],
    footwear: Optional[Dict[str, Any]],
    body_profile: Optional[Dict[str, Any]],
    target_style: str,
    season: Optional[str] = None,
) -> Dict[str, Any]:
    items = [top, bottom]
    if outerwear:
        items.append(outerwear)
    if footwear:
        items.append(footwear)

    st_pts, st_r, st_t = score_style(items, target_style)
    bf_pts, bf_r, bf_t = score_body_fit(top, bottom, body_profile)
    cl_pts, cl_r, cl_t = score_color_harmony(items, body_profile=body_profile)
    pt_pts, pt_r, pt_t = score_pattern(items)
    vis_info = score_visual_compatibility(items)
    season_info = score_season_and_fabric(items, target_season=season)

    raw_total = st_pts + bf_pts + cl_pts + pt_pts + vis_info["adjustment"] + season_info["adjustment"]
    total = round(max(0.0, min(100.0, raw_total)), 1)
    gap = get_formality_gap(items)

    return {
        "total_score": total,
        "confidence": confidence_label(total, style_gap=gap, style_pts=st_pts),
        "target_style": normalize_style(target_style),
        "body_shape": normalize_body_shape(body_profile),
        "outfit_items": {
            "top": f"{_item_label(top)} ({top.get('primary_color', '')}, {top.get('fit_silhouette', '')})",
            "bottom": f"{_item_label(bottom)} ({bottom.get('primary_color', '')}, {bottom.get('fit_silhouette', '')})",
            "outerwear": f"{_item_label(outerwear)} ({outerwear.get('primary_color', '')})" if outerwear else None,
            "footwear": f"{_item_label(footwear)} ({footwear.get('primary_color', '')})" if footwear else None,
        },
        "outfit_item_details": {
            "top": _serialize_slot_detail(top),
            "bottom": _serialize_slot_detail(bottom),
            "outerwear": _serialize_slot_detail(outerwear),
            "footwear": _serialize_slot_detail(footwear),
        },
        "score_breakdown": {
            "style_match_30": st_pts,
            "body_fit_30": bf_pts,
            "color_harmony_25": cl_pts,
            "pattern_balance_15": pt_pts,
            "visual_coherence_adj": vis_info["adjustment"],
            "season_weather_adj": season_info["adjustment"],
        },
        "ai_signals": {
            "fashionclip_visual_used": vis_info["available"],
            "fashionclip_mean_cosine": vis_info["mean_cosine"],
            "visual_coherence_10": vis_info["visual_score_10"],
            "season_filter": season_info.get("target_season"),
        },
        "reasons": st_r + bf_r + cl_r + pt_r + vis_info["reasons"] + season_info["reasons"],
        "improvement_tips": st_t + bf_t + cl_t + pt_t + vis_info["tips"] + season_info["tips"],
    }


def _prune_slot_candidates(
    items: List[Dict[str, Any]],
    target_style: str,
    max_items: int,
) -> List[Dict[str, Any]]:
    if len(items) <= max_items:
        return items
    ranked = sorted(
        items,
        key=lambda it: (
            item_style_compatibility(it, target_style),
            1 if is_solid_pattern(it.get("pattern", "solid")) else 0,
        ),
        reverse=True,
    )
    return ranked[:max_items]


def recommend_outfits(
    wardrobe: List[Dict[str, Any]],
    body_profile: Optional[Dict[str, Any]],
    style: str = "casual",
    top_k: int = 5,
    season: Optional[str] = None,
) -> Dict[str, Any]:
    wardrobe = wardrobe or []
    ready_items = [it for it in wardrobe if it.get("is_ready", True)]
    skipped_count = len(wardrobe) - len(ready_items)

    tops = [it for it in ready_items if normalize_category(it.get("main_category", "")) == "top"]
    bottoms = [it for it in ready_items if normalize_category(it.get("main_category", "")) == "bottom"]
    outerwear_items = [it for it in ready_items if normalize_category(it.get("main_category", "")) == "outerwear"]
    footwear_items = [it for it in ready_items if normalize_category(it.get("main_category", "")) == "footwear"]

    if not tops or not bottoms:
        return {
            "error": "Need at least 1 ready top and 1 ready bottom to generate recommendations.",
            "skipped_unready_items": skipped_count,
            "top_recommendations": [],
        }

    # Prevent combinatorial explosion on large wardrobes (> 1,500 combinations)
    total_raw = len(tops) * len(bottoms) * (len(outerwear_items) + 1) * max(1, len(footwear_items))
    if total_raw > 1500:
        tops = _prune_slot_candidates(tops, style, 10)
        bottoms = _prune_slot_candidates(bottoms, style, 10)
        outerwear_items = _prune_slot_candidates(outerwear_items, style, 4)
        footwear_items = _prune_slot_candidates(footwear_items, style, 4)

    outerwears: List[Optional[Dict[str, Any]]] = [None] + outerwear_items
    footwears: List[Optional[Dict[str, Any]]] = footwear_items if footwear_items else [None]

    candidates = []
    for top, bottom, outer, shoe in itertools.product(tops, bottoms, outerwears, footwears):
        result = evaluate_outfit(top, bottom, outer, shoe, body_profile, style, season=season)
        candidates.append(result)

    candidates.sort(key=lambda x: x["total_score"], reverse=True)

    return {
        "target_style": normalize_style(style),
        "body_shape": normalize_body_shape(body_profile),
        "season": season,
        "ready_items_used": len(ready_items),
        "skipped_unready_items": skipped_count,
        "total_combinations_evaluated": len(candidates),
        "top_recommendations": candidates[:max(1, top_k)],
    }


def rate_custom_outfit(
    selected_items: List[Dict[str, Any]],
    body_profile: Optional[Dict[str, Any]],
    style: str = "casual",
    season: Optional[str] = None,
) -> Dict[str, Any]:
    selected_items = selected_items or []
    top = next((it for it in selected_items if normalize_category(it.get("main_category", "")) == "top"), None)
    bottom = next((it for it in selected_items if normalize_category(it.get("main_category", "")) == "bottom"), None)
    outer = next((it for it in selected_items if normalize_category(it.get("main_category", "")) == "outerwear"), None)
    shoe = next((it for it in selected_items if normalize_category(it.get("main_category", "")) == "footwear"), None)

    if not top or not bottom:
        return {"error": "Custom outfit must include at least 1 top and 1 bottom."}

    return evaluate_outfit(top, bottom, outer, shoe, body_profile, style, season=season)


# ------------------------------------------------------------------
# 5. EXTENDED RECOMMENDATIONS: BODY STYLE, WARDROBE STYLE & GAPS
# ------------------------------------------------------------------
def recommend_styles_for_body(
    body_profile: Optional[Dict[str, Any]],
    top_k: int = 5,
) -> Dict[str, Any]:
    """Recommend best styles & silhouettes based on body_shape (Module 2)."""
    shape = normalize_body_shape(body_profile)
    rules = BODY_SHAPE_RULES.get(shape, BODY_SHAPE_RULES["rectangle"])
    notes = BODY_SHAPE_STYLE_NOTES.get(shape, BODY_SHAPE_STYLE_NOTES["rectangle"])

    top_fit_hint = ", ".join(rules["top_good"][:3]) if rules["top_good"] else "regular fit"
    bot_fit_hint = ", ".join(rules["bottom_good"][:3]) if rules["bottom_good"] else "straight fit"

    scored_styles = []
    for style_name, profile in STYLE_PROFILES.items():
        if style_name in notes["preferred_styles"]:
            rank_idx = notes["preferred_styles"].index(style_name)
            match_score = round(max(82.0, 96.0 - rank_idx * 2.0), 1)
            match_level = "best_match"
        else:
            match_score = 76.0
            match_level = "good_with_right_fit"

        scored_styles.append({
            "style": style_name,
            "compatibility_score": match_score,
            "match_level": match_level,
            "formality_level": profile["formality"],
            "relaxed_level": profile["relaxed"],
            "recommended_fits": {
                "top": top_fit_hint,
                "bottom": bot_fit_hint,
                "avoid_top": rules["top_avoid"],
                "avoid_bottom": rules["bottom_avoid"],
            },
            "reason": notes["reason"],
        })

    scored_styles.sort(key=lambda x: (-x["compatibility_score"], x["style"]))

    return {
        "body_shape": shape,
        "styling_principle": notes["reason"],
        "recommended_fits": {
            "top_good": rules["top_good"],
            "top_avoid": rules["top_avoid"],
            "bottom_good": rules["bottom_good"],
            "bottom_avoid": rules["bottom_avoid"],
        },
        "top_styles": scored_styles[:max(1, top_k)],
    }


def recommend_styles_from_wardrobe(
    wardrobe: List[Dict[str, Any]],
    body_profile: Optional[Dict[str, Any]],
    top_k: int = 5,
    only_achievable: bool = False,
    season: Optional[str] = None,
) -> Dict[str, Any]:
    """Detect which styles the user can already pull off using ready items."""
    wardrobe = wardrobe or []
    ready_items = [it for it in wardrobe if it.get("is_ready", True)]
    skipped_count = len(wardrobe) - len(ready_items)

    tops = [it for it in ready_items if normalize_category(it.get("main_category", "")) == "top"]
    bottoms = [it for it in ready_items if normalize_category(it.get("main_category", "")) == "bottom"]
    if not tops or not bottoms:
        return {
            "error": "Need at least 1 ready top and 1 ready bottom to detect available styles.",
            "ready_items_used": len(ready_items),
            "skipped_unready_items": skipped_count,
            "ready_styles_summary": [],
            "styles": [],
        }

    ranked = []
    for style_name in STYLE_PROFILES.keys():
        res = recommend_outfits(
            wardrobe=ready_items,
            body_profile=body_profile,
            style=style_name,
            top_k=1,
            season=season,
        )
        best = res["top_recommendations"][0]
        style_pts = best["score_breakdown"]["style_match_30"]
        total_score = best["total_score"]
        conf = best["confidence"]

        if style_pts >= 22.0 and total_score >= 78.0 and conf in {"very_high", "high"}:
            status = "ready_to_wear"
        elif style_pts >= 15.0 and total_score >= 65.0:
            status = "playable_with_tweaks"
        else:
            status = "needs_more_items"

        ranked.append({
            "style": style_name,
            "readiness_status": status,
            "best_score": total_score,
            "style_match_30": style_pts,
            "confidence": conf,
            "best_outfit": best["outfit_items"],
            "best_outfit_details": best["outfit_item_details"],
            "score_breakdown": best["score_breakdown"],
            "improvement_tips": best["improvement_tips"],
        })

    ranked.sort(key=lambda x: (x["best_score"], x["style_match_30"]), reverse=True)
    ready_styles = [s["style"] for s in ranked if s["readiness_status"] == "ready_to_wear"]

    if only_achievable:
        filtered = [
            s for s in ranked
            if s["readiness_status"] in {"ready_to_wear", "playable_with_tweaks"}
        ]
    else:
        filtered = ranked

    return {
        "body_shape": normalize_body_shape(body_profile),
        "ready_items_used": len(ready_items),
        "skipped_unready_items": skipped_count,
        "styles_evaluated": len(ranked),
        "ready_styles_summary": ready_styles,
        "styles": filtered[:max(1, top_k)],
    }


def suggest_wardrobe_gaps(
    wardrobe: List[Dict[str, Any]],
    body_profile: Optional[Dict[str, Any]],
    style: str = "casual",
) -> Dict[str, Any]:
    """Suggest missing pieces to buy for a target style & body shape, without re-suggesting unready items."""
    wardrobe = wardrobe or []
    target = normalize_style(style)
    shape = normalize_body_shape(body_profile)
    rules = BODY_SHAPE_RULES.get(shape, BODY_SHAPE_RULES["rectangle"])

    ready_items = [it for it in wardrobe if it.get("is_ready", True)]
    unready_items = [it for it in wardrobe if not it.get("is_ready", True)]

    suggestions: List[Dict[str, Any]] = []
    wash_or_ready_reminders: List[Dict[str, Any]] = []
    covered_slots: List[str] = []

    top_fit_rec = ", ".join(rules["top_good"][:3]) if rules["top_good"] else "regular fit"
    bot_fit_rec = ", ".join(rules["bottom_good"][:3]) if rules["bottom_good"] else "straight fit"

    def _fit_hint_for_slot(slot: str) -> Optional[str]:
        if slot == "top":
            return top_fit_rec
        if slot == "bottom":
            return bot_fit_rec
        if slot == "outerwear":
            return "regular or structured fit"
        return None

    for slot in ("top", "bottom", "outerwear", "footwear"):
        ready_matching = [
            it for it in ready_items
            if normalize_category(it.get("main_category", "")) == slot
            and item_style_compatibility(it, target) >= 0.75
        ]
        unready_matching = [
            it for it in unready_items
            if normalize_category(it.get("main_category", "")) == slot
            and item_style_compatibility(it, target) >= 0.75
        ]

        if not ready_matching:
            if unready_matching:
                owned_ids = [it.get("id") for it in unready_matching if it.get("id") is not None]
                wash_or_ready_reminders.append({
                    "category": slot,
                    "owned_item_ids": owned_ids,
                    "message": (
                        f"You already own a matching {slot} for '{target}' "
                        f"(marked is_ready=false). Wash/mark it ready before buying a new one."
                    ),
                })
                continue

            priority = "low" if slot == "outerwear" else "high"
            suggestions.append({
                "priority": priority,
                "category": slot,
                "suggestion": _starter_item_name(target, slot),
                "recommended_fit": _fit_hint_for_slot(slot),
                "recommended_colors": RECOMMENDED_COLORS_BY_SLOT[slot][:3],
                "reason": (
                    f"No ready {slot} matches '{target}' style yet"
                    + (" (optional layering piece)." if slot == "outerwear" else ".")
                ),
            })
            continue

        covered_slots.append(slot)

        if slot in ("top", "bottom"):
            avoid_kw = rules["top_avoid"] if slot == "top" else rules["bottom_avoid"]
            if avoid_kw and all(fit_matches(it.get("fit_silhouette", ""), avoid_kw) for it in ready_matching):
                suggestions.append({
                    "priority": "medium",
                    "category": slot,
                    "suggestion": _starter_item_name(target, slot),
                    "recommended_fit": _fit_hint_for_slot(slot),
                    "recommended_colors": RECOMMENDED_COLORS_BY_SLOT[slot][:3],
                    "reason": (
                        f"Your '{target}' {slot}(s) use cuts less balanced for '{shape}'; "
                        f"adding a {_fit_hint_for_slot(slot)} option will improve fit scores."
                    ),
                })

            has_solid_neutral = any(
                is_solid_pattern(it.get("pattern", "solid"))
                and normalize_color(it.get("primary_color", "grey"))[2] in {"neutral", "classic"}
                for it in ready_matching
            )
            if not has_solid_neutral:
                suggestions.append({
                    "priority": "medium",
                    "category": slot,
                    "suggestion": f"solid neutral {_starter_item_name(target, slot)}",
                    "recommended_fit": _fit_hint_for_slot(slot),
                    "recommended_colors": RECOMMENDED_COLORS_BY_SLOT[slot][:3],
                    "reason": (
                        f"Your matching '{target}' {slot}(s) are patterned or accent-colored; "
                        "adding one solid neutral staple unlocks more high-scoring outfits."
                    ),
                })

    priority_rank = {"high": 0, "medium": 1, "low": 2}
    suggestions.sort(key=lambda x: priority_rank.get(x["priority"], 9))

    current_best_score = None
    best_res = recommend_outfits(ready_items, body_profile, style=target, top_k=1)
    if best_res.get("top_recommendations"):
        current_best_score = best_res["top_recommendations"][0]["total_score"]

    if not suggestions and not wash_or_ready_reminders:
        summary = f"Your ready wardrobe already covers all core slots and neutral basics for '{target}'."
    elif not suggestions and wash_or_ready_reminders:
        summary = f"No new purchase needed for '{target}'—just mark your existing unready item(s) as ready."
    else:
        high_count = sum(1 for s in suggestions if s["priority"] == "high")
        summary = f"Found {len(suggestions)} suggestion(s) ({high_count} high priority) to strengthen your '{target}' wardrobe."

    return {
        "target_style": target,
        "body_shape": shape,
        "ready_items_used": len(ready_items),
        "skipped_unready_items": len(unready_items),
        "covered_slots": covered_slots,
        "current_best_score": current_best_score,
        "summary": summary,
        "wash_or_ready_reminders": wash_or_ready_reminders,
        "shopping_suggestions": suggestions,
    }


# ------------------------------------------------------------------
# 6. AI CO-STYLIST: COMPLETE PARTIAL LOOK & OPTIMIZE / CUSTOMIZE LOOK
# ------------------------------------------------------------------
def build_styling_notes(
    top: Dict[str, Any],
    bottom: Dict[str, Any],
    outerwear: Optional[Dict[str, Any]],
    footwear: Optional[Dict[str, Any]],
    body_profile: Optional[Dict[str, Any]],
    target_style: str,
) -> List[str]:
    """Generate concrete how-to-wear customization advice (tucking, layering, proportions)."""
    shape = normalize_body_shape(body_profile)
    top_fit = str(top.get("fit_silhouette") or "regular fit").lower()
    bot_fit = str(bottom.get("fit_silhouette") or "straight-leg cut").lower()
    style = normalize_style(target_style)
    notes: List[str] = []

    if shape == "inverted_triangle":
        notes.append("Keep the upper silhouette clean and let the wider lower cut anchor your shoulders.")
    elif shape == "pear":
        notes.append("Draw visual weight upward with structured shoulders or an open layer on top.")
    elif shape == "hourglass":
        notes.append("Tuck or half-tuck your top to keep your natural waistline defined.")
    elif shape == "apple":
        notes.append("Wear tops untucked with a clean drape or an open vertical outer layer to lengthen your torso.")
    else:
        notes.append("Play with tucking or outer layering to add natural waist definition and depth.")

    if fit_matches(top_fit, ["oversized", "boxy", "relaxed"]) and fit_matches(bot_fit, ["wide", "baggy", "relaxed"]):
        notes.append("Try a clean French tuck (front half-tuck) so the relaxed top and wide bottom stay proportioned.")
    elif style in {"old money", "formal", "smart casual", "dark academia", "preppy"}:
        notes.append("Tuck the top cleanly with a matching leather belt to sharpen the silhouette.")

    if outerwear:
        outer_label = _item_label(outerwear)
        notes.append(f"Wear the {outer_label} unbuttoned/open to frame the inner layer and create a vertical line.")

    if footwear:
        shoe_color = str(footwear.get("primary_color") or "").strip().lower()
        if shoe_color:
            notes.append(f"Anchor the palette with your {shoe_color} {_item_label(footwear)} and minimal accessories.")

    return notes[:4]


def _extract_slot_ids(eval_result: Dict[str, Any]) -> List[int]:
    details = eval_result.get("outfit_item_details") or {}
    ids: List[int] = []
    for slot in ("top", "bottom", "outerwear", "footwear"):
        d = details.get(slot)
        if d and d.get("id") is not None:
            ids.append(int(d["id"]))
    return ids


def complete_outfit(
    wardrobe: List[Dict[str, Any]],
    body_profile: Optional[Dict[str, Any]],
    locked_item_ids: Optional[List[int]] = None,
    style: str = "casual",
    season: Optional[str] = None,
    top_k: int = 3,
    exclude_outerwear: bool = False,
    prefer_outerwear: bool = False,
    avoid_colors: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Keep any user-locked items fixed and let AI pick the best remaining slots for target style."""
    wardrobe = wardrobe or []
    locked_ids = [int(i) for i in (locked_item_ids or [])]
    id_map = {it.get("id"): it for it in wardrobe if it.get("id") is not None}

    locked_by_slot: Dict[str, Dict[str, Any]] = {}
    missing_ids: List[int] = []
    for item_id in locked_ids:
        item = id_map.get(item_id)
        if item is None:
            missing_ids.append(item_id)
            continue
        slot = normalize_category(item.get("main_category", ""))
        if slot in ("top", "bottom", "outerwear", "footwear"):
            locked_by_slot[slot] = item

    if missing_ids:
        return {"error": f"Locked item ID(s) not found: {missing_ids}", "completed_outfits": []}

    avoid_set = {c.strip().lower() for c in (avoid_colors or []) if c and c.strip()}

    def _allowed_pool(slot: str) -> List[Dict[str, Any]]:
        if slot in locked_by_slot:
            return [locked_by_slot[slot]]
        pool = [
            it for it in wardrobe
            if it.get("is_ready", True)
            and normalize_category(it.get("main_category", "")) == slot
            and (not avoid_set or str(it.get("primary_color", "")).strip().lower() not in avoid_set)
        ]
        # Fallback if color filter removed everything in that slot
        if not pool and avoid_set:
            pool = [
                it for it in wardrobe
                if it.get("is_ready", True)
                and normalize_category(it.get("main_category", "")) == slot
            ]
        return pool

    tops = _allowed_pool("top")
    bottoms = _allowed_pool("bottom")
    if not tops or not bottoms:
        return {
            "error": "Need at least 1 ready top and 1 ready bottom in your closet to auto-complete an outfit.",
            "completed_outfits": [],
        }

    if "outerwear" in locked_by_slot:
        outerwears: List[Optional[Dict[str, Any]]] = [locked_by_slot["outerwear"]]
    elif exclude_outerwear:
        outerwears = [None]
    else:
        outer_pool = _allowed_pool("outerwear")
        if prefer_outerwear and outer_pool:
            outerwears = list(outer_pool)
        else:
            outerwears = [None] + outer_pool

    footwear_pool = _allowed_pool("footwear")
    footwears: List[Optional[Dict[str, Any]]] = footwear_pool if footwear_pool else [None]

    # Prune large wardrobes while never pruning locked slots
    total_raw = len(tops) * len(bottoms) * len(outerwears) * len(footwears)
    if total_raw > 1500:
        if "top" not in locked_by_slot:
            tops = _prune_slot_candidates(tops, style, 10)
        if "bottom" not in locked_by_slot:
            bottoms = _prune_slot_candidates(bottoms, style, 10)
        if "outerwear" not in locked_by_slot and len(outerwears) > 5:
            non_none = [o for o in outerwears if o is not None]
            outerwears = ([None] if None in outerwears else []) + _prune_slot_candidates(non_none, style, 4)
        if "footwear" not in locked_by_slot and len(footwears) > 5:
            non_none = [f for f in footwears if f is not None]
            footwears = _prune_slot_candidates(non_none, style, 4)

    candidates = []
    for top, bottom, outer, shoe in itertools.product(tops, bottoms, outerwears, footwears):
        ev = evaluate_outfit(top, bottom, outer, shoe, body_profile, style, season=season)
        ev["item_ids"] = _extract_slot_ids(ev)
        ev["locked_slots"] = sorted(locked_by_slot.keys())
        ev["ai_added_slots"] = [
            s for s in ("top", "bottom", "outerwear", "footwear")
            if s not in locked_by_slot and ev["outfit_item_details"].get(s) is not None
        ]
        ev["styling_notes"] = build_styling_notes(top, bottom, outer, shoe, body_profile, style)
        candidates.append(ev)

    candidates.sort(key=lambda x: x["total_score"], reverse=True)
    best_list = candidates[: max(1, top_k)]

    return {
        "target_style": normalize_style(style),
        "season": season,
        "body_shape": normalize_body_shape(body_profile),
        "locked_item_ids": locked_ids,
        "locked_slots": sorted(locked_by_slot.keys()),
        "total_combinations_evaluated": len(candidates),
        "best_look": best_list[0] if best_list else None,
        "completed_outfits": best_list,
    }


def optimize_outfit(
    wardrobe: List[Dict[str, Any]],
    body_profile: Optional[Dict[str, Any]],
    current_item_ids: List[int],
    style: str = "casual",
    season: Optional[str] = None,
    locked_item_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Evaluate a user's current outfit and let AI customize/upgrade unlocked slots
    to maximize score for the target style, returning a Before -> After diff.
    """
    wardrobe = wardrobe or []
    id_map = {it.get("id"): it for it in wardrobe if it.get("id") is not None}

    current_slots: Dict[str, Optional[Dict[str, Any]]] = {
        "top": None,
        "bottom": None,
        "outerwear": None,
        "footwear": None,
    }
    missing_ids: List[int] = []
    for item_id in current_item_ids:
        item = id_map.get(item_id)
        if item is None:
            missing_ids.append(item_id)
            continue
        slot = normalize_category(item.get("main_category", ""))
        if slot in current_slots:
            current_slots[slot] = item

    if missing_ids:
        return {"error": f"Wardrobe item ID(s) not found: {missing_ids}"}

    # If user only picked a partial look (missing top or bottom), auto-complete directly
    if not current_slots["top"] or not current_slots["bottom"]:
        comp = complete_outfit(
            wardrobe=wardrobe,
            body_profile=body_profile,
            locked_item_ids=current_item_ids,
            style=style,
            season=season,
            top_k=1,
        )
        if comp.get("error") or not comp.get("best_look"):
            return {"error": comp.get("error") or "Could not complete outfit."}
        after = comp["best_look"]
        changes = []
        for slot in ("top", "bottom", "outerwear", "footwear"):
            after_d = after["outfit_item_details"].get(slot)
            if current_slots[slot] is None and after_d is not None:
                changes.append({
                    "action": "add",
                    "slot": slot,
                    "from_item": None,
                    "to_item": after_d,
                    "why": f"Added {after_d['name']} to complete your '{normalize_style(style)}' look.",
                })
        return {
            "mode": "completed_partial",
            "target_style": normalize_style(style),
            "season": season,
            "already_optimal": False,
            "before": None,
            "after": after,
            "score_delta": None,
            "changes": changes,
            "styling_notes": after.get("styling_notes", []),
            "summary": f"Completed your look for '{normalize_style(style)}' ({after['total_score']}/100).",
        }

    before = evaluate_outfit(
        current_slots["top"],
        current_slots["bottom"],
        current_slots["outerwear"],
        current_slots["footwear"],
        body_profile,
        style,
        season=season,
    )
    before["item_ids"] = _extract_slot_ids(before)

    # Search best outfit respecting locked_item_ids
    comp = complete_outfit(
        wardrobe=wardrobe,
        body_profile=body_profile,
        locked_item_ids=locked_item_ids or [],
        style=style,
        season=season,
        top_k=5,
    )
    if comp.get("error") or not comp.get("best_look"):
        return {"error": comp.get("error") or "Could not optimize outfit."}

    after = comp["best_look"]
    delta = round(after["total_score"] - before["total_score"], 1)

    changes: List[Dict[str, Any]] = []
    for slot in ("top", "bottom", "outerwear", "footwear"):
        b_item = current_slots[slot]
        a_detail = after["outfit_item_details"].get(slot)
        b_id = b_item.get("id") if b_item else None
        a_id = a_detail.get("id") if a_detail else None
        if b_id == a_id:
            continue
        if b_item is None and a_detail is not None:
            changes.append({
                "action": "add",
                "slot": slot,
                "from_item": None,
                "to_item": a_detail,
                "why": f"Adding {a_detail['name']} elevates '{normalize_style(style)}' alignment and layering.",
            })
        elif b_item is not None and a_detail is None:
            changes.append({
                "action": "remove",
                "slot": slot,
                "from_item": _serialize_slot_detail(b_item),
                "to_item": None,
                "why": f"Removing {_item_label(b_item)} reduces clash and improves weather/silhouette balance.",
            })
        elif b_item is not None and a_detail is not None:
            changes.append({
                "action": "swap",
                "slot": slot,
                "from_item": _serialize_slot_detail(b_item),
                "to_item": a_detail,
                "why": (
                    f"Swapping {_item_label(b_item)} -> {a_detail['name']} "
                    f"better matches '{normalize_style(style)}' and your '{normalize_body_shape(body_profile).replace('_', ' ')}' proportions."
                ),
            })

    already_optimal = (delta <= 0.0) or (len(changes) == 0)
    if already_optimal:
        after = before
        after["styling_notes"] = build_styling_notes(
            current_slots["top"],
            current_slots["bottom"],
            current_slots["outerwear"],
            current_slots["footwear"],
            body_profile,
            style,
        )
        changes = []
        delta = 0.0
        summary = f"Your outfit is already the highest-scoring '{normalize_style(style)}' look in your closet ({before['total_score']}/100)!"
    else:
        summary = (
            f"AI upgraded your '{normalize_style(style)}' look from "
            f"{before['total_score']} -> {after['total_score']} (+{delta} pts) with {len(changes)} customization(s)."
        )

    return {
        "mode": "optimized_full",
        "target_style": normalize_style(style),
        "season": season,
        "already_optimal": already_optimal,
        "locked_item_ids": [int(i) for i in (locked_item_ids or [])],
        "before": before,
        "after": after,
        "score_delta": delta,
        "changes": changes,
        "styling_notes": after.get("styling_notes", []),
        "summary": summary,
    }


# ------------------------------------------------------------------
# 7. ZERO-INPUT AI AUTO MIX & MATCH + SINGLE-USE WEEKLY PLANNER
# ------------------------------------------------------------------
def _auto_candidate_styles(
    wardrobe: List[Dict[str, Any]],
    body_profile: Optional[Dict[str, Any]],
    explicit_style: Optional[str] = None,
) -> List[str]:
    """Choose best styles automatically from the user's body shape + closet styles."""
    if explicit_style:
        return [normalize_style(explicit_style)]

    shape = normalize_body_shape(body_profile)
    preferred = list(BODY_SHAPE_STYLE_NOTES.get(shape, BODY_SHAPE_STYLE_NOTES["rectangle"])["preferred_styles"])

    # Boost styles actually present in the user's ready closet
    closet_counts: Dict[str, int] = {}
    for it in wardrobe:
        if not it.get("is_ready", True):
            continue
        st = normalize_style(it.get("style", "casual"))
        closet_counts[st] = closet_counts.get(st, 0) + 2
        for sec in (it.get("secondary_styles") or []):
            sec_n = normalize_style(sec)
            closet_counts[sec_n] = closet_counts.get(sec_n, 0) + 1

    all_styles = list(STYLE_PROFILES.keys())
    all_styles.sort(
        key=lambda s: (
            closet_counts.get(s, 0),
            (len(preferred) - preferred.index(s)) if s in preferred else 0,
        ),
        reverse=True,
    )
    return all_styles[:5]


def _pick_single_use_outfits(
    wardrobe: List[Dict[str, Any]],
    body_profile: Optional[Dict[str, Any]],
    num_outfits: int = 3,
    season: Optional[str] = None,
    style: Optional[str] = None,
    allow_footwear_reuse: bool = True,
) -> Dict[str, Any]:
    """
    Generate up to `num_outfits` high-scoring looks where every clothing item
    (top, bottom, outerwear) can ONLY be used ONCE across all generated outfits.
    Footwear prefers unique pairs first, and optionally allows reuse if fewer pairs exist.
    """
    wardrobe = wardrobe or []
    ready_items = [it for it in wardrobe if it.get("is_ready", True)]
    skipped_unready = len(wardrobe) - len(ready_items)

    ready_tops = [it for it in ready_items if normalize_category(it.get("main_category", "")) == "top"]
    ready_bottoms = [it for it in ready_items if normalize_category(it.get("main_category", "")) == "bottom"]
    ready_outers = [it for it in ready_items if normalize_category(it.get("main_category", "")) == "outerwear"]
    ready_shoes = [it for it in ready_items if normalize_category(it.get("main_category", "")) == "footwear"]

    max_possible = min(len(ready_tops), len(ready_bottoms))
    if not allow_footwear_reuse and ready_shoes:
        max_possible = min(max_possible, len(ready_shoes))

    if max_possible == 0:
        return {
            "error": "Add at least 1 ready top and 1 ready bottom (not in laundry) so AI can mix & match.",
            "requested_count": num_outfits,
            "generated_count": 0,
            "max_unique_outfits": 0,
            "single_use_enforced": True,
            "ready_counts": {
                "top": len(ready_tops),
                "bottom": len(ready_bottoms),
                "outerwear": len(ready_outers),
                "footwear": len(ready_shoes),
            },
            "skipped_unready_items": skipped_unready,
            "outfits": [],
        }

    candidate_styles = _auto_candidate_styles(ready_items, body_profile, explicit_style=style)
    used_clothing_ids = set()
    used_footwear_ids = set()
    selected: List[Dict[str, Any]] = []

    target_count = min(max(1, num_outfits), max_possible)

    for step in range(target_count):
        avail_tops = [it for it in ready_tops if it.get("id") not in used_clothing_ids]
        avail_bottoms = [it for it in ready_bottoms if it.get("id") not in used_clothing_ids]
        avail_outers = [it for it in ready_outers if it.get("id") not in used_clothing_ids]
        if not avail_tops or not avail_bottoms:
            break

        # Prefer unused footwear first; only reuse if allowed and no unused shoes remain
        unused_shoes = [it for it in ready_shoes if it.get("id") not in used_footwear_ids]
        footwear_reused = False
        if unused_shoes:
            avail_shoes: List[Optional[Dict[str, Any]]] = unused_shoes
        elif allow_footwear_reuse and ready_shoes:
            avail_shoes = ready_shoes
            footwear_reused = True
        else:
            avail_shoes = [None]

        # Rotate across top candidate styles when auto-selecting for variety
        styles_to_try = [candidate_styles[0]] if style else [
            candidate_styles[step % len(candidate_styles)],
            candidate_styles[0],
        ]
        # Deduplicate while preserving order
        styles_to_try = list(dict.fromkeys(styles_to_try))

        best_eval = None
        best_tuple = None
        for st in styles_to_try:
            pool_tops = _prune_slot_candidates(avail_tops, st, 8)
            pool_bottoms = _prune_slot_candidates(avail_bottoms, st, 8)
            pool_outers: List[Optional[Dict[str, Any]]] = [None] + _prune_slot_candidates(avail_outers, st, 4)
            pool_shoes = avail_shoes[:5] if avail_shoes != [None] else [None]

            for top, bottom, outer, shoe in itertools.product(pool_tops, pool_bottoms, pool_outers, pool_shoes):
                ev = evaluate_outfit(top, bottom, outer, shoe, body_profile, st, season=season)
                if best_eval is None or ev["total_score"] > best_eval["total_score"]:
                    best_eval = ev
                    best_tuple = (top, bottom, outer, shoe, st)

        if best_eval is None or best_tuple is None:
            break

        top, bottom, outer, shoe, chosen_style = best_tuple
        if top.get("id") is not None:
            used_clothing_ids.add(top["id"])
        if bottom.get("id") is not None:
            used_clothing_ids.add(bottom["id"])
        if outer and outer.get("id") is not None:
            used_clothing_ids.add(outer["id"])
        if shoe and shoe.get("id") is not None:
            used_footwear_ids.add(shoe["id"])

        best_eval["item_ids"] = _extract_slot_ids(best_eval)
        best_eval["wear_laundry_ids"] = [
            it["id"] for it in (top, bottom, outer) if it and it.get("id") is not None
        ]
        best_eval["auto_selected_style"] = chosen_style
        best_eval["footwear_reused"] = footwear_reused
        best_eval["styling_notes"] = build_styling_notes(top, bottom, outer, shoe, body_profile, chosen_style)
        selected.append(best_eval)

    shortfall_note = None
    if len(selected) < num_outfits:
        limiting = "tops" if len(ready_tops) <= len(ready_bottoms) else "bottoms"
        shortfall_note = (
            f"Generated {len(selected)} of {num_outfits} unique looks—each clothing piece can only be worn once "
            f"before laundry ({len(ready_tops)} ready tops, {len(ready_bottoms)} ready bottoms; add more {limiting} or wash laundry items for more looks)."
        )

    return {
        "requested_count": num_outfits,
        "generated_count": len(selected),
        "max_unique_outfits": max_possible,
        "single_use_enforced": True,
        "allow_footwear_reuse": allow_footwear_reuse,
        "body_shape": normalize_body_shape(body_profile),
        "season": season,
        "auto_styles_considered": candidate_styles,
        "ready_counts": {
            "top": len(ready_tops),
            "bottom": len(ready_bottoms),
            "outerwear": len(ready_outers),
            "footwear": len(ready_shoes),
        },
        "skipped_unready_items": skipped_unready,
        "shortfall_note": shortfall_note,
        "outfits": selected,
    }


def auto_mix_outfits(
    wardrobe: List[Dict[str, Any]],
    body_profile: Optional[Dict[str, Any]],
    count: int = 3,
    season: Optional[str] = None,
    style: Optional[str] = None,
    allow_footwear_reuse: bool = True,
) -> Dict[str, Any]:
    """1-click zero-input AI Mix & Match: auto-picks style + unique single-use looks."""
    return _pick_single_use_outfits(
        wardrobe=wardrobe,
        body_profile=body_profile,
        num_outfits=max(1, min(7, count)),
        season=season,
        style=style,
        allow_footwear_reuse=allow_footwear_reuse,
    )


def plan_weekly_outfits(
    wardrobe: List[Dict[str, Any]],
    body_profile: Optional[Dict[str, Any]],
    days: int = 5,
    season: Optional[str] = None,
    style: Optional[str] = None,
    allow_footwear_reuse: bool = True,
) -> Dict[str, Any]:
    """Multi-day capsule planner enforcing strict 1-time use per top, bottom, and outerwear."""
    day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    clamped_days = max(1, min(7, days))
    res = _pick_single_use_outfits(
        wardrobe=wardrobe,
        body_profile=body_profile,
        num_outfits=clamped_days,
        season=season,
        style=style,
        allow_footwear_reuse=allow_footwear_reuse,
    )
    if res.get("error"):
        return {
            **res,
            "requested_days": clamped_days,
            "planned_days": 0,
            "schedule": [],
        }

    schedule = []
    for idx, outfit in enumerate(res["outfits"]):
        schedule.append({
            "day_index": idx + 1,
            "day_label": day_names[idx] if idx < len(day_names) else f"Day {idx + 1}",
            "style": outfit["target_style"],
            "outfit": outfit,
        })

    return {
        "requested_days": clamped_days,
        "planned_days": len(schedule),
        "max_unique_days": res["max_unique_outfits"],
        "single_use_enforced": True,
        "allow_footwear_reuse": allow_footwear_reuse,
        "body_shape": res["body_shape"],
        "season": season,
        "ready_counts": res["ready_counts"],
        "skipped_unready_items": res["skipped_unready_items"],
        "shortfall_note": res["shortfall_note"],
        "schedule": schedule,
    }
