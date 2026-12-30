"""
Natural-language AI Stylist customizer for PROJECT_AI_WARDROBE.

Supports English & Indonesian styling prompts (e.g.
"Coffee date, old money vibe, hot weather, keep my henley" or
"buat ngopi santai gaya korean cuaca panas pake celana olive"),
grounding every recommendation strictly in real items from the user's wardrobe.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from modules.recommender import (
    COLOR_MAP,
    STYLE_ALIASES,
    STYLE_PROFILES,
    complete_outfit,
    normalize_body_shape,
    normalize_category,
    normalize_style,
    optimize_outfit,
)

# Occasion keywords (EN + ID) -> (occasion_label, suggested_style, formality_hint)
OCCASION_RULES: List[Tuple[Tuple[str, ...], str, str]] = [
    (("wedding", "kondangan", "gala", "black tie", "suit", "prom", "wisuda", "graduation"), "formal event", "formal"),
    (("interview", "wawancara", "office", "kantor", "kerja", "work", "meeting", "presentasi", "presentation"), "office / meeting", "smart casual"),
    (("fine dining", "rooftop", "dinner", "makan malam", "date night", "anniversary", "luxury", "mewah"), "evening dinner", "old money"),
    (("coffee", "ngopi", "cafe", "kafe", "brunch", "date", "nge-date", "nonton", "mall", "hangout", "nongkrong"), "coffee / hangout", "smart casual"),
    (("campus", "kuliah", "kampus", "class", "kelas", "uni", "college"), "campus / daily", "korean"),
    (("gym", "workout", "olahraga", "lari", "running", "jogging", "sport"), "athletic / gym", "sporty"),
    (("hike", "hiking", "outdoor", "camping", "trek", "trail", "gunung"), "outdoor / trail", "gorpcore"),
    (("concert", "konser", "skate", "festival", "club", "party", "malam minggu"), "street / night out", "streetwear"),
    (("beach", "pantai", "vacation", "liburan", "resort", "holiday"), "vacation / resort", "bohemian"),
]

SEASON_KEYWORDS: List[Tuple[Tuple[str, ...], str]] = [
    (("hot", "panas", "gerah", "terik", "summer", "tropical", "tropis", "siang", "humid", "lembab"), "hot"),
    (("cold", "winter", "salju", "freezing", "beku", "dingin banget"), "cold"),
    (("cool", "rain", "rainy", "hujan", "breezy", "angin", "malam", "ac", "dingin", "autumn", "spring", "sejuk"), "cool"),
]

EXCLUDE_OUTER_KWS = (
    "no jacket", "no outerwear", "without jacket", "without outerwear",
    "tanpa jaket", "gak usah jaket", "ga usah jaket", "jangan pake jaket", "no layer",
)

PREFER_OUTER_KWS = (
    "with jacket", "with outerwear", "layered", "layering", "layer",
    "pake jaket", "pakai jaket", "tambah jaket", "outer", "blazer", "overshirt", "coat",
)

UPGRADE_INTENT_KWS = (
    "upgrade", "fix", "improve", "perbaiki", "bagusin", "benerin", "customize this",
    "ubah", "ganti", "swap", "better", "lebih bagus", "paling bagus",
)

AVOID_PREFIXES = ("no ", "avoid ", "without ", "don't use ", "dont use ", "jangan ", "tanpa ", "gak mau ", "ga mau ")


def _detect_style(text_lower: str) -> Tuple[Optional[str], Optional[str]]:
    """Return (explicit_or_occasion_style, occasion_label)."""
    # 1. Explicit style name or alias (longest match first)
    all_style_keys = sorted(
        set(list(STYLE_PROFILES.keys()) + list(STYLE_ALIASES.keys())),
        key=len,
        reverse=True,
    )
    for key in all_style_keys:
        if re.search(rf"\b{re.escape(key)}\b", text_lower):
            return normalize_style(key), None

    # 2. Occasion inference
    for kws, occ_label, mapped_style in OCCASION_RULES:
        for kw in kws:
            if re.search(rf"\b{re.escape(kw)}\b", text_lower):
                return mapped_style, occ_label

    return None, None


def _detect_season(text_lower: str) -> Optional[str]:
    for kws, season in SEASON_KEYWORDS:
        for kw in kws:
            if re.search(rf"\b{re.escape(kw)}\b", text_lower):
                return season
    return None


def _detect_avoid_colors(text_lower: str) -> List[str]:
    avoided: List[str] = []
    color_keys = sorted(COLOR_MAP.keys(), key=len, reverse=True)
    for prefix in AVOID_PREFIXES:
        idx = 0
        while True:
            pos = text_lower.find(prefix, idx)
            if pos == -1:
                break
            window = text_lower[pos + len(prefix) : pos + len(prefix) + 28]
            for ck in color_keys:
                if ck in window and ck not in avoided:
                    avoided.append(ck)
            idx = pos + len(prefix)
    return avoided


def _match_mentioned_items(text_lower: str, wardrobe: List[Dict[str, Any]]) -> List[int]:
    """Match closet items explicitly referenced in the user's prompt (e.g., 'keep my henley', 'pake celana olive')."""
    matched_ids: List[int] = []
    # Check if the user mentions keeping/wearing a specific item
    for item in wardrobe:
        item_id = item.get("id")
        if item_id is None:
            continue
        name = str(item.get("name") or "").strip().lower()
        item_type = str(item.get("item_type") or "").strip().lower()
        color = str(item.get("primary_color") or "").strip().lower()
        slot = normalize_category(item.get("main_category", ""))

        # Skip if color is explicitly avoided
        if any(f"{pref}{color}" in text_lower for pref in AVOID_PREFIXES):
            continue

        # Direct name or item_type mention
        matched = False
        if name and len(name) >= 4 and name in text_lower:
            matched = True
        elif item_type and len(item_type) >= 4 and re.search(rf"\b{re.escape(item_type)}\b", text_lower):
            matched = True
        else:
            # Distinctive token match (e.g., "henley", "loafers", "chinos", "overshirt", "blazer")
            tokens = [
                t for t in re.split(r"[\s\-_/]+", f"{name} {item_type}")
                if len(t) >= 5 and t not in {"shirt", "pants", "shoes", "plain", "regular", "solid", "natural"}
            ]
            if any(re.search(rf"\b{re.escape(tok)}\b", text_lower) for tok in tokens):
                matched = True
            elif color and len(color) >= 4 and color in text_lower:
                # Color + slot hint (e.g., "olive chinos", "celana olive", "sepatu brown")
                slot_hints = {
                    "top": ("top", "shirt", "tee", "baju", "atasan", "kaos", "kemeja"),
                    "bottom": ("bottom", "pants", "trouser", "jeans", "chino", "celana", "bawahan"),
                    "outerwear": ("jacket", "coat", "blazer", "outer", "jaket", "luaran"),
                    "footwear": ("shoe", "sneaker", "loafer", "boot", "sepatu"),
                }
                if any(h in text_lower for h in slot_hints.get(slot, ())):
                    matched = True

        if matched and int(item_id) not in matched_ids:
            matched_ids.append(int(item_id))

    return matched_ids


def parse_stylist_prompt(
    prompt: str,
    wardrobe: List[Dict[str, Any]],
    fallback_style: str = "casual",
    fallback_season: Optional[str] = None,
) -> Dict[str, Any]:
    """Parse an English/Indonesian stylist prompt into structured customization constraints."""
    clean = (prompt or "").strip()
    lower = clean.lower()

    detected_style, occasion = _detect_style(lower)
    # Also check occasion label separately even when explicit style was given
    if occasion is None:
        for kws, occ_label, _ in OCCASION_RULES:
            if any(re.search(rf"\b{re.escape(kw)}\b", lower) for kw in kws):
                occasion = occ_label
                break

    target_style = detected_style or normalize_style(fallback_style)
    season = _detect_season(lower) or fallback_season
    exclude_outerwear = any(kw in lower for kw in EXCLUDE_OUTER_KWS)
    prefer_outerwear = (not exclude_outerwear) and any(kw in lower for kw in PREFER_OUTER_KWS)
    wants_upgrade = any(kw in lower for kw in UPGRADE_INTENT_KWS)
    avoid_colors = _detect_avoid_colors(lower)
    mentioned_ids = _match_mentioned_items(lower, wardrobe)

    return {
        "raw_prompt": clean,
        "target_style": target_style,
        "occasion": occasion,
        "season": season,
        "exclude_outerwear": exclude_outerwear,
        "prefer_outerwear": prefer_outerwear,
        "wants_upgrade": wants_upgrade,
        "avoid_colors": avoid_colors,
        "mentioned_item_ids": mentioned_ids,
    }


def _compose_stylist_message(
    intent: Dict[str, Any],
    look: Dict[str, Any],
    body_profile: Optional[Dict[str, Any]],
    upgrade_diff: Optional[Dict[str, Any]] = None,
) -> str:
    shape_label = normalize_body_shape(body_profile).replace("_", " ")
    style = intent["target_style"]
    occ_part = f" for {intent['occasion']}" if intent.get("occasion") else ""
    weather_part = f" in {intent['season']} weather" if intent.get("season") else ""

    details = look.get("outfit_item_details") or {}
    piece_names = [
        details[s]["name"]
        for s in ("top", "bottom", "outerwear", "footwear")
        if details.get(s) and details[s].get("name")
    ]
    pieces_str = " + ".join(piece_names) if piece_names else "your selected pieces"

    if upgrade_diff and not upgrade_diff.get("already_optimal") and upgrade_diff.get("score_delta", 0) > 0:
        return (
            f"I customized your look{occ_part} to match a '{style}' aesthetic{weather_part}, "
            f"lifting the score by +{upgrade_diff['score_delta']} pts to {look['total_score']}/100: "
            f"{pieces_str} — balanced specifically for your {shape_label} frame."
        )

    return (
        f"Here is your customized '{style}' look{occ_part}{weather_part} ({look['total_score']}/100): "
        f"{pieces_str}. Every piece was chosen from your ready closet to flatter your {shape_label} proportions."
    )


def run_stylist_prompt(
    prompt: str,
    wardrobe: List[Dict[str, Any]],
    body_profile: Optional[Dict[str, Any]],
    current_item_ids: Optional[List[int]] = None,
    locked_item_ids: Optional[List[int]] = None,
    fallback_style: str = "casual",
    fallback_season: Optional[str] = None,
    top_k: int = 3,
) -> Dict[str, Any]:
    """
    End-to-end natural-language AI outfit customizer.
    Parses the user's request, respects locked & mentioned closet items, and
    returns the best customized outfit (plus Before->After diff if upgrading a current look).
    """
    wardrobe = wardrobe or []
    intent = parse_stylist_prompt(
        prompt=prompt,
        wardrobe=wardrobe,
        fallback_style=fallback_style,
        fallback_season=fallback_season,
    )

    # Combine explicit UI locks with pieces mentioned in the prompt
    combined_locked: List[int] = []
    for item_id in list(locked_item_ids or []) + list(intent["mentioned_item_ids"]):
        if int(item_id) not in combined_locked:
            combined_locked.append(int(item_id))

    upgrade_diff: Optional[Dict[str, Any]] = None
    if current_item_ids and intent["wants_upgrade"]:
        opt = optimize_outfit(
            wardrobe=wardrobe,
            body_profile=body_profile,
            current_item_ids=current_item_ids,
            style=intent["target_style"],
            season=intent["season"],
            locked_item_ids=combined_locked,
        )
        if not opt.get("error") and opt.get("after"):
            upgrade_diff = opt

    comp = complete_outfit(
        wardrobe=wardrobe,
        body_profile=body_profile,
        locked_item_ids=combined_locked,
        style=intent["target_style"],
        season=intent["season"],
        top_k=max(1, top_k),
        exclude_outerwear=intent["exclude_outerwear"],
        prefer_outerwear=intent["prefer_outerwear"],
        avoid_colors=intent["avoid_colors"],
    )

    if comp.get("error") or not comp.get("best_look"):
        return {
            "error": comp.get("error") or "Add at least 1 ready top and 1 ready bottom to use the AI Stylist.",
            "parsed_intent": intent,
            "customized_look": None,
            "alternatives": [],
        }

    primary_look = upgrade_diff["after"] if upgrade_diff else comp["best_look"]
    alternatives = [
        alt for alt in comp.get("completed_outfits", [])
        if alt.get("item_ids") != primary_look.get("item_ids")
    ][:2]

    stylist_message = _compose_stylist_message(intent, primary_look, body_profile, upgrade_diff)

    return {
        "parsed_intent": {
            **intent,
            "effective_locked_ids": combined_locked,
        },
        "stylist_message": stylist_message,
        "styling_notes": primary_look.get("styling_notes", []),
        "customized_look": primary_look,
        "alternatives": alternatives,
        "upgrade_diff": upgrade_diff,
    }
