import math
from types import SimpleNamespace

import numpy as np
import pytest

from modules.body_analyzer import (
    _classify_body_shape,
    _evaluate_pose_quality,
    _measure_band,
    ramanujan_ellipse_perimeter,
)
from modules.clothing_schema import normalize_vlm_attributes, parse_json_response
from modules.recommender import (
    evaluate_outfit,
    item_style_compatibility,
    rate_custom_outfit,
    recommend_outfits,
    recommend_styles_for_body,
    recommend_styles_from_wardrobe,
    score_season_and_fabric,
    score_visual_compatibility,
    suggest_wardrobe_gaps,
)


def _unit_vec(seed: int, dim: int = 512) -> list:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float64)
    v /= np.linalg.norm(v)
    return [round(float(x), 6) for x in v]


def _similar_vec(base: list, noise: float = 0.08, seed: int = 99) -> list:
    rng = np.random.default_rng(seed)
    v = np.array(base, dtype=np.float64) + rng.normal(scale=noise, size=len(base))
    v /= np.linalg.norm(v)
    return [round(float(x), 6) for x in v]


def test_clothing_schema_normalizer():
    raw = parse_json_response(
        """```json
        {
          "main_category": "shirt",
          "item_type": "Heavy Henley Shirt",
          "fit_silhouette": "boxy",
          "pattern": "ribbed waffle knit",
          "style": "quiet luxury",
          "secondary_styles": ["casual", "clean look", "old money", "korean"],
          "fabric": "100% organic cotton",
          "formality": 3,
          "season": "summer",
          "visual_description": "Off-white waffle knit henley.",
          "confidence": {"category": 0.96, "item": 91, "fit": 82, "pattern": 90, "style": 84}
        }
        ```"""
    )
    norm = normalize_vlm_attributes(raw)
    assert norm["main_category"] == "top"
    assert norm["item_type"] == "henley shirt"
    assert norm["fit_silhouette"] == "relaxed boxy fit"
    assert norm["pattern"] == "solid textured knit"
    assert norm["style"] == "old money"
    assert norm["secondary_styles"] == ["casual", "minimalist", "korean"]
    assert norm["fabric"] == "cotton"
    assert norm["season"] == "hot"
    assert norm["confidence"]["category"] == 96.0


def test_recommender_multistyle_and_embeddings_and_season():
    base_emb = _unit_vec(1)
    cohesive_emb = _similar_vec(base_emb, noise=0.05, seed=2)
    clashing_emb = [-x for x in base_emb]

    white_tee = {
        "id": 1,
        "name": "Off-White Cotton Henley",
        "main_category": "top",
        "item_type": "henley shirt",
        "fit_silhouette": "regular fit",
        "pattern": "solid",
        "style": "casual",
        "secondary_styles": ["minimalist", "smart casual", "korean"],
        "primary_color": "off white",
        "primary_hex": "#e6e2da",
        "undertone": "warm",
        "fabric": "cotton",
        "formality": 2,
        "season": "all-season",
        "is_ready": True,
        "image_url": "/uploads/clothing/1.jpg",
        "cutout_url": "/uploads/clothing/cutout_1.png",
        "embedding": base_emb,
    }
    good_pants = {
        "id": 2,
        "name": "Olive Wide Chinos",
        "main_category": "bottom",
        "item_type": "chino pants",
        "fit_silhouette": "wide-leg cut",
        "pattern": "solid",
        "style": "minimalist",
        "secondary_styles": ["casual", "korean"],
        "primary_color": "olive green",
        "primary_hex": "#55623e",
        "undertone": "warm",
        "fabric": "cotton",
        "formality": 3,
        "season": "all-season",
        "is_ready": True,
        "embedding": cohesive_emb,
    }
    heavy_wool_pants = {
        "id": 3,
        "name": "Heavy Wool Suit Pants",
        "main_category": "bottom",
        "item_type": "tailored suit pants",
        "fit_silhouette": "skinny fit",
        "pattern": "plaid",
        "style": "formal",
        "primary_color": "purple",
        "fabric": "wool",
        "formality": 5,
        "season": "cold",
        "is_ready": True,
        "embedding": clashing_emb,
    }
    loafers = {
        "id": 4,
        "name": "Brown Loafers",
        "main_category": "footwear",
        "item_type": "loafers",
        "fit_silhouette": "not applicable",
        "pattern": "solid",
        "style": "smart casual",
        "secondary_styles": ["minimalist", "old money"],
        "primary_color": "dark brown",
        "fabric": "leather",
        "formality": 3,
        "season": "all-season",
        "is_ready": True,
        "embedding": cohesive_emb,
    }

    # Multi-style check: casual tee should score strongly on minimalist via secondary_styles
    assert item_style_compatibility(white_tee, "minimalist") >= 0.90

    # Visual compatibility check
    good_vis = score_visual_compatibility([white_tee, good_pants, loafers])
    bad_vis = score_visual_compatibility([white_tee, heavy_wool_pants])
    assert good_vis["available"] is True
    assert good_vis["adjustment"] > 0
    assert bad_vis["adjustment"] < 0

    # Season check: heavy wool penalized in hot weather
    hot_bad = score_season_and_fabric([white_tee, heavy_wool_pants], target_season="hot")
    hot_good = score_season_and_fabric([white_tee, good_pants], target_season="hot")
    assert hot_good["adjustment"] > 0
    assert hot_bad["adjustment"] < 0

    body_profile = {
        "body_shape": "inverted_triangle",
        "skin_undertone": "warm",
    }
    recs = recommend_outfits(
        wardrobe=[white_tee, good_pants, heavy_wool_pants, loafers],
        body_profile=body_profile,
        style="minimalist",
        top_k=3,
        season="hot",
    )
    top_rec = recs["top_recommendations"][0]
    assert top_rec["outfit_item_details"]["top"]["id"] == 1
    assert top_rec["outfit_item_details"]["bottom"]["id"] == 2
    assert top_rec["outfit_item_details"]["top"]["cutout_url"] == "/uploads/clothing/cutout_1.png"
    assert top_rec["ai_signals"]["fashionclip_visual_used"] is True
    assert top_rec["total_score"] >= 85.0

    # Custom rating, style discovery, and wardrobe gaps
    rated = rate_custom_outfit([white_tee, good_pants, loafers], body_profile, style="minimalist", season="hot")
    assert rated["total_score"] == top_rec["total_score"]

    styles_by_body = recommend_styles_for_body(body_profile, top_k=5)
    assert styles_by_body["body_shape"] == "inverted_triangle"
    assert len(styles_by_body["top_styles"]) == 5

    from_wardrobe = recommend_styles_from_wardrobe([white_tee, good_pants, loafers], body_profile, top_k=5)
    assert "minimalist" in from_wardrobe["ready_styles_summary"]

    gaps = suggest_wardrobe_gaps([white_tee, good_pants, loafers], body_profile, style="minimalist")
    assert "top" in gaps["covered_slots"]
    assert "bottom" in gaps["covered_slots"]
    assert "footwear" in gaps["covered_slots"]


def test_recommender_large_wardrobe_pruning():
    wardrobe = []
    idx = 1
    for cat, fit in [("top", "regular fit"), ("bottom", "straight-leg cut"), ("outerwear", "regular fit"), ("footwear", "not applicable")]:
        count = 15 if cat in ("top", "bottom") else 6
        for _ in range(count):
            wardrobe.append({
                "id": idx,
                "main_category": cat,
                "item_type": cat,
                "fit_silhouette": fit,
                "pattern": "solid",
                "style": "casual",
                "primary_color": "black",
                "is_ready": True,
            })
            idx += 1

    res = recommend_outfits(wardrobe, {"body_shape": "rectangle"}, style="casual", top_k=5)
    assert res["total_combinations_evaluated"] <= 2000
    assert len(res["top_recommendations"]) == 5


def test_body_analyzer_gender_calibration_and_ellipse():
    # s_to_h = 1.20 is normal/rectangle for male, inverted_triangle for female
    assert _classify_body_shape(1.20, 0.85, 0.71, gender="male") == "rectangle"
    assert _classify_body_shape(1.20, 0.85, 0.71, gender="female") == "inverted_triangle"
    assert _classify_body_shape(1.32, 0.84, 0.64, gender="male") == "inverted_triangle"
    assert _classify_body_shape(0.98, 0.72, 0.74, gender="female") == "hourglass"
    assert _classify_body_shape(0.84, 0.80, 0.95, gender="female") == "pear"
    assert _classify_body_shape(1.00, 0.96, 0.96, gender="unisex") == "apple"

    # Ramanujan perimeter of a circle with diameter 2.0 == 2 * pi
    assert math.isclose(ramanujan_ellipse_perimeter(2.0, 2.0), 2.0 * math.pi, rel_tol=1e-4)


def _fake_landmarks(overrides=None):
    lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=0.95) for _ in range(33)]
    # Realistic front-facing A-pose (shoulder_w = 144px, torso_h = 240px -> ratio 0.60)
    lms[11] = SimpleNamespace(x=0.68, y=0.25, z=0.0, visibility=0.98)  # L shoulder
    lms[12] = SimpleNamespace(x=0.32, y=0.25, z=0.0, visibility=0.98)  # R shoulder
    lms[15] = SimpleNamespace(x=0.82, y=0.55, z=0.0, visibility=0.95)  # L wrist (A-pose)
    lms[16] = SimpleNamespace(x=0.18, y=0.55, z=0.0, visibility=0.95)  # R wrist (A-pose)
    lms[23] = SimpleNamespace(x=0.60, y=0.55, z=0.0, visibility=0.98)  # L hip
    lms[24] = SimpleNamespace(x=0.40, y=0.55, z=0.0, visibility=0.98)  # R hip
    if overrides:
        for k, v in overrides.items():
            lms[k] = v
    return lms


def test_body_analyzer_pose_quality_gate_and_band_measure():
    good = _evaluate_pose_quality(_fake_landmarks(), w=400, h=800, torso_h=240.0, strict=True)
    assert good["is_a_pose"] is True
    assert good["score"] == 100.0

    # Side-facing pose must fail strict gate
    side_lms = _fake_landmarks({
        11: SimpleNamespace(x=0.52, y=0.25, z=0.0, visibility=0.98),
        12: SimpleNamespace(x=0.48, y=0.25, z=0.0, visibility=0.98),
    })
    with pytest.raises(ValueError, match="side-facing"):
        _evaluate_pose_quality(side_lms, w=400, h=800, torso_h=240.0, strict=True)

    # Heavily tilted pose must fail strict gate
    tilted_lms = _fake_landmarks({
        11: SimpleNamespace(x=0.68, y=0.40, z=0.0, visibility=0.98),
        12: SimpleNamespace(x=0.32, y=0.18, z=0.0, visibility=0.98),
    })
    with pytest.raises(ValueError, match="tilted"):
        _evaluate_pose_quality(tilted_lms, w=400, h=800, torso_h=240.0, strict=True)

    # Synthetic mask band measurement
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[40:60, 50:151] = 1  # width 100 px
    span = _measure_band(mask, 40, 59, lambda y: 100.0, percentile=85)
    assert span is not None
    assert span[2] == 100.0


def test_fastapi_endpoints_with_isolated_store(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import main as app_main

    monkeypatch.setattr(app_main, "STORE_FILE", tmp_path / "store.json")
    monkeypatch.setattr(app_main, "WARDROBE_STORE", [])
    monkeypatch.setattr(app_main, "BODY_PROFILE_STORE", {"body_shape": "rectangle"})

    client = TestClient(app_main.app)

    # 1. Set body profile with skin undertone
    r = client.post(
        "/mock/body-profile",
        json={"body_shape": "inverted_triangle", "skin_undertone": "warm"},
    )
    assert r.status_code == 200
    assert r.json()["body_profile"]["skin_undertone"] == "warm"

    # 2. Add hybrid wardrobe items (with secondary_styles + embeddings)
    emb_a = _unit_vec(10)
    emb_b = _similar_vec(emb_a, noise=0.06, seed=11)

    for payload in [
        {
            "name": "Natural Henley",
            "main_category": "top",
            "item_type": "henley shirt",
            "fit_silhouette": "regular fit",
            "pattern": "solid",
            "style": "casual",
            "secondary_styles": ["minimalist", "smart casual"],
            "primary_color": "off white",
            "primary_hex": "#e4dfd5",
            "fabric": "cotton",
            "season": "all-season",
            "embedding": emb_a,
        },
        {
            "name": "Olive Wide Pants",
            "main_category": "bottom",
            "item_type": "chino pants",
            "fit_silhouette": "wide-leg cut",
            "pattern": "solid",
            "style": "minimalist",
            "secondary_styles": ["casual"],
            "primary_color": "olive green",
            "primary_hex": "#55623e",
            "fabric": "cotton",
            "season": "all-season",
            "embedding": emb_b,
        },
    ]:
        res = client.post("/mock/wardrobe", json=payload)
        assert res.status_code == 200

    # 3. Verify GET /mock/wardrobe hides raw embeddings but flags has_embedding=True
    w_res = client.get("/mock/wardrobe")
    assert w_res.status_code == 200
    assert w_res.json()["total_items"] == 2
    assert all("embedding" not in it and it["has_embedding"] is True for it in w_res.json()["items"])

    # 4. Recommend outfits with season filter
    rec_res = client.get("/outfit/recommend?style=minimalist&season=hot&top_k=3")
    assert rec_res.status_code == 200
    top_rec = rec_res.json()["recommendations"]["top_recommendations"][0]
    assert top_rec["ai_signals"]["fashionclip_visual_used"] is True
    assert top_rec["outfit_item_details"]["top"]["primary_hex"] == "#e4dfd5"

    # 5. Rate, body styles, achievable styles, and gaps
    assert client.post("/outfit/rate", json={"item_ids": [1, 2], "style": "minimalist", "season": "hot"}).status_code == 200
    assert client.get("/style/recommend-by-body").status_code == 200
    assert client.get("/style/from-wardrobe?season=hot").status_code == 200
    assert client.get("/wardrobe/gaps?style=minimalist").status_code == 200

    # 6. Add a clashing formal heavy wool bottom to test AI Complete, Optimize, & Stylist Prompt
    clashing_emb = [-x for x in emb_a]
    r_bad = client.post(
        "/mock/wardrobe",
        json={
            "name": "Purple Plaid Wool Pants",
            "main_category": "bottom",
            "item_type": "tailored suit pants",
            "fit_silhouette": "skinny fit",
            "pattern": "plaid",
            "style": "formal",
            "primary_color": "purple",
            "fabric": "wool",
            "season": "cold",
            "embedding": clashing_emb,
        },
    )
    assert r_bad.status_code == 200

    # Option 1A: AI Complete keeping locked top #1
    comp_res = client.post(
        "/outfit/complete",
        json={"locked_item_ids": [1], "style": "minimalist", "season": "hot"},
    )
    assert comp_res.status_code == 200
    comp_data = comp_res.json()
    assert comp_data["best_look"]["outfit_item_details"]["top"]["id"] == 1
    assert comp_data["best_look"]["outfit_item_details"]["bottom"]["id"] == 2
    assert len(comp_data["best_look"]["styling_notes"]) >= 1

    # Option 1B: AI Upgrade from clashing look [1, 3] -> [1, 2] while locking top #1
    opt_res = client.post(
        "/outfit/optimize",
        json={"current_item_ids": [1, 3], "locked_item_ids": [1], "style": "minimalist", "season": "hot"},
    )
    assert opt_res.status_code == 200
    opt_data = opt_res.json()
    assert opt_data["already_optimal"] is False
    assert opt_data["score_delta"] > 10.0
    assert opt_data["after"]["outfit_item_details"]["top"]["id"] == 1
    assert opt_data["after"]["outfit_item_details"]["bottom"]["id"] == 2
    assert any(c["action"] == "swap" and c["slot"] == "bottom" for c in opt_data["changes"])

    # Option 2: Natural-language Ask AI Stylist (Indonesian + English)
    id_prompt_res = client.post(
        "/outfit/stylist-prompt",
        json={"prompt": "buat ngopi santai gaya minimalist cuaca panas, pake henley gua"},
    )
    assert id_prompt_res.status_code == 200
    id_data = id_prompt_res.json()
    assert id_data["parsed_intent"]["target_style"] == "minimalist"
    assert id_data["parsed_intent"]["season"] == "hot"
    assert 1 in id_data["parsed_intent"]["effective_locked_ids"]
    assert id_data["customized_look"]["outfit_item_details"]["top"]["id"] == 1
    assert id_data["customized_look"]["outfit_item_details"]["bottom"]["id"] == 2

    en_upgrade_res = client.post(
        "/outfit/stylist-prompt",
        json={
            "prompt": "upgrade my current look to be more minimalist in hot weather",
            "current_item_ids": [1, 3],
            "locked_item_ids": [1],
        },
    )
    assert en_upgrade_res.status_code == 200
    en_data = en_upgrade_res.json()
    assert en_data["upgrade_diff"] is not None
    assert en_data["upgrade_diff"]["score_delta"] > 10.0

    # 7. Add a second ready top to verify strict 1-use Auto Mix & Weekly Plan + Wear-to-Laundry
    r_top2 = client.post(
        "/mock/wardrobe",
        json={
            "name": "Navy Knit Polo",
            "main_category": "top",
            "item_type": "knit polo shirt",
            "fit_silhouette": "regular fit",
            "pattern": "solid",
            "style": "old money",
            "secondary_styles": ["smart casual", "minimalist"],
            "primary_color": "navy blue",
            "fabric": "knit",
            "season": "all-season",
            "embedding": emb_b,
        },
    )
    assert r_top2.status_code == 200

    # Auto Mix requests 3 looks, but closet only has 2 ready tops -> strictly returns 2 unique looks!
    am_res = client.post("/outfit/auto-mix", json={"count": 3})
    assert am_res.status_code == 200
    am = am_res.json()
    assert am["single_use_enforced"] is True
    assert am["generated_count"] == 2
    assert am["shortfall_note"] is not None
    top_ids = [o["outfit_item_details"]["top"]["id"] for o in am["outfits"]]
    bot_ids = [o["outfit_item_details"]["bottom"]["id"] for o in am["outfits"]]
    assert len(set(top_ids)) == 2  # zero repeated tops
    assert len(set(bot_ids)) == 2  # zero repeated bottoms

    # Weekly Plan for 5 days with 2 tops & 2 bottoms -> strictly plans 2 unique days (Mon, Tue)
    wk_res = client.post("/outfit/weekly-plan", json={"days": 5})
    assert wk_res.status_code == 200
    wk = wk_res.json()
    assert wk["planned_days"] == 2
    assert [d["day_label"] for d in wk["schedule"]] == ["Monday", "Tuesday"]

    # Wear Day 1 outfit -> moves worn top & bottom to laundry (is_ready=False), leaving only 1 unique look left!
    day1_wear_ids = wk["schedule"][0]["outfit"]["wear_laundry_ids"]
    wear_res = client.post("/outfit/wear", json={"item_ids": day1_wear_ids})
    assert wear_res.status_code == 200
    assert len(wear_res.json()["laundry_item_ids"]) == len(day1_wear_ids)

    wk_after = client.post("/outfit/weekly-plan", json={"days": 5}).json()
    assert wk_after["planned_days"] == 1
