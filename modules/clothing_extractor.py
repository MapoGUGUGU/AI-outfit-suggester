import io
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from modules.clothing_schema import FIT_LABELS_BY_CATEGORY, MAIN_CATEGORIES
from modules.recommender import STYLE_PROFILES

MODEL_NAME = "patrickjohncyh/fashion-clip"
MODAL_APP_NAME = os.getenv("MODAL_SCANNER_APP", "ai-wardrobe-hybrid-scanner")
MODAL_CLASS_NAME = "HybridClothingScanner"

# Backend modes:
#   "auto"  -> try deployed Modal L4 Hybrid Scanner first; fallback to local FashionCLIP + CIELAB
#   "modal" -> strictly use deployed Modal L4 Hybrid Scanner
#   "local" -> strictly use local FashionCLIP + CIELAB color engine
SCANNER_BACKEND = os.getenv("CLOTHING_SCANNER_BACKEND", "auto").strip().lower()

_model_lock = threading.Lock()
_inference_lock = threading.Lock()
_model: Optional[Any] = None
_processor: Optional[Any] = None
_device: Optional[str] = None
_text_cache: Dict[Tuple[str, Tuple[str, ...]], Tuple[List[str], Any]] = {}


# ------------------------------------------------------------------
# LABEL & PROMPT DEFINITIONS (aligned with modules/recommender.py)
# ------------------------------------------------------------------
CATEGORY_PROMPTS: Dict[str, str] = {
    "top": "a photo of an upper body top like shirt, t-shirt, polo, sweater, or pullover hoodie",
    "bottom": "a photo of pants, jeans, trousers, chinos, or shorts",
    "outerwear": "a photo of a jacket, blazer, coat, cardigan, overshirt, or zip-up hoodie",
    "footwear": "a photo of shoes, sneakers, loafers, dress shoes, boots, or sandals",
}

PATTERN_PROMPTS: Dict[str, str] = {
    "solid": "solid plain color without pattern",
    "striped": "striped pattern",
    "plaid": "plaid checkered pattern",
    "graphic": "graphic print or logo",
    "floral": "floral pattern",
    "solid textured knit": "solid color textured knit fabric",
}

STYLE_PROMPT_OVERRIDES: Dict[str, str] = {
    "old money": "old money quiet luxury aesthetic outfit",
    "korean": "korean minimalist fashion outfit",
    "minimalist": "clean minimalist outfit",
    "dark academia": "dark academia vintage tailored outfit",
    "smart casual": "smart casual neat outfit",
    "gorpcore": "gorpcore outdoor technical outfit",
    "workwear": "heritage workwear utility outfit",
}


def _build_style_prompts() -> Dict[str, str]:
    return {
        style_name: STYLE_PROMPT_OVERRIDES.get(style_name, f"{style_name} outfit")
        for style_name in STYLE_PROFILES.keys()
    }


def _get_model() -> Tuple[Any, Any, str]:
    global _model, _processor, _device
    if _model is None or _processor is None or _device is None:
        with _model_lock:
            if _model is None or _processor is None or _device is None:
                import torch
                from transformers import CLIPModel, CLIPProcessor

                device = "cuda" if torch.cuda.is_available() else "cpu"
                print(f"Loading FashionCLIP model ({MODEL_NAME}) on {device}...")
                processor = CLIPProcessor.from_pretrained(MODEL_NAME)
                model = CLIPModel.from_pretrained(MODEL_NAME).to(device)
                model.eval()
                _processor = processor
                _model = model
                _device = device
    return _model, _processor, _device


def _extract_embedding(output: Any) -> Any:
    import torch

    if isinstance(output, torch.Tensor):
        return output
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        value = getattr(output, attr, None)
        if isinstance(value, torch.Tensor):
            return value
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unrecognized CLIP embedding output format: {type(output).__name__}")


def _get_image_embedding(model: Any, processor: Any, device: str, image: Image.Image) -> Any:
    import torch.nn.functional as F

    inputs = processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)
    emb = _extract_embedding(model.get_image_features(pixel_values=pixel_values))
    if emb.shape[-1] != model.visual_projection.out_features:
        emb = model.visual_projection(emb)
    return F.normalize(emb.float(), p=2, dim=-1)


def _get_text_embeddings(
    model: Any,
    processor: Any,
    device: str,
    candidates: Dict[str, str],
    prompt_prefix: str,
) -> Tuple[List[str], Any]:
    import torch.nn.functional as F

    keys = list(candidates.keys())
    texts = [f"{prompt_prefix}{candidates[k]}" for k in keys]
    cache_key = (device, tuple(texts))
    cached = _text_cache.get(cache_key)
    if cached is not None:
        return cached

    inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True)
    model_inputs = {k: v.to(device) for k, v in inputs.items()}
    emb = _extract_embedding(model.get_text_features(**model_inputs))
    if emb.shape[-1] != model.text_projection.out_features:
        emb = model.text_projection(emb)
    norm_emb = F.normalize(emb.float(), p=2, dim=-1)

    result = (keys, norm_emb)
    _text_cache[cache_key] = result
    return result


def _score_from_embedding(
    model: Any,
    processor: Any,
    device: str,
    img_emb: Any,
    candidates: Dict[str, str],
    prompt_prefix: str = "a photo of ",
) -> List[Tuple[str, float]]:
    keys, text_emb = _get_text_embeddings(model, processor, device, candidates, prompt_prefix)
    logit_scale = model.logit_scale.exp().float()
    logits = (img_emb @ text_emb.T) * logit_scale
    probs = logits.softmax(dim=1)[0].detach().cpu().tolist()
    return sorted(zip(keys, probs), key=lambda x: x[1], reverse=True)


def _call_modal_hybrid(
    image_bytes: bytes,
    filename: str = "upload.jpg",
    multi_item: bool = False,
    include_cutout: bool = True,
) -> Dict[str, Any]:
    import modal

    scanner_cls = modal.Cls.from_name(MODAL_APP_NAME, MODAL_CLASS_NAME)
    return scanner_cls().analyze_image.remote(
        image_bytes=image_bytes,
        filename=filename,
        multi_item=multi_item,
        include_cutout=include_cutout,
    )


def extract_clothing_from_pil(
    image: Image.Image,
    filename: str = "upload.jpg",
) -> Dict[str, Any]:
    """Local fallback: FashionCLIP + CIELAB K-Means color + saved 512-dim embedding."""
    import torch
    from modules.color_engine import extract_dominant_colors

    image = ImageOps.exif_transpose(image).convert("RGB")
    rgb_np = np.ascontiguousarray(np.array(image, dtype=np.uint8))
    color_info = extract_dominant_colors(rgb_np, binary_mask=None)
    model, processor, device = _get_model()

    with _inference_lock, torch.no_grad():
        img_emb = _get_image_embedding(model, processor, device, image)

        cat_label, cat_score = _score_from_embedding(
            model, processor, device, img_emb, CATEGORY_PROMPTS, prompt_prefix=""
        )[0]

        item_candidates = {name: name for name in MAIN_CATEGORIES[cat_label]}
        item_label, item_score = _score_from_embedding(
            model, processor, device, img_emb, item_candidates, prompt_prefix="a photo of "
        )[0]

        fit_options = FIT_LABELS_BY_CATEGORY.get(cat_label, [])
        if not fit_options:
            fit_label = "not applicable"
            fit_score: Optional[float] = None
        else:
            fit_candidates = {fit: fit for fit in fit_options}
            fit_label, fit_score = _score_from_embedding(
                model,
                processor,
                device,
                img_emb,
                fit_candidates,
                prompt_prefix="a photo of clothing with ",
            )[0]

        pattern_label, pattern_score = _score_from_embedding(
            model,
            processor,
            device,
            img_emb,
            PATTERN_PROMPTS,
            prompt_prefix="a photo of clothing with ",
        )[0]

        style_results = _score_from_embedding(
            model,
            processor,
            device,
            img_emb,
            _build_style_prompts(),
            prompt_prefix="a photo of ",
        )
        style_label, style_score = style_results[0]
        secondary_styles = [lbl for lbl, _ in style_results[1:3]]
        embedding = [round(float(x), 6) for x in img_emb[0].detach().cpu().tolist()]

    return {
        "filename": filename,
        "main_category": cat_label,
        "item_type": item_label,
        "fit_silhouette": fit_label,
        "pattern": pattern_label,
        "style": style_label,
        "secondary_styles": secondary_styles,
        "primary_color": color_info["primary_color"],
        "primary_hex": color_info["primary_hex"],
        "color_group": color_info["color_group"],
        "secondary_color": color_info["secondary_color"],
        "secondary_hex": color_info["secondary_hex"],
        "brightness": color_info["brightness"],
        "undertone": color_info["undertone"],
        "fabric": "unknown",
        "formality": STYLE_PROFILES.get(style_label, {}).get("formality", 2),
        "season": "all-season",
        "visual_description": "",
        "is_ready": True,
        "confidence": {
            "category": round(cat_score * 100, 1),
            "item": round(item_score * 100, 1),
            "fit": round(fit_score * 100, 1) if fit_score is not None else None,
            "pattern": round(pattern_score * 100, 1),
            "style": round(style_score * 100, 1),
            "color": color_info["color_confidence"],
        },
        "top_3_styles": [
            {"style": lbl, "confidence_pct": round(prob * 100, 1)}
            for lbl, prob in style_results[:3]
        ],
        "embedding": embedding,
        "embedding_dim": len(embedding),
        "scanner_version": "local_fashionclip_cielab_v2",
    }


def extract_clothing_attributes(
    image_bytes: bytes,
    filename: str = "upload.jpg",
    backend: Optional[str] = None,
    include_cutout: bool = True,
) -> Dict[str, Any]:
    """Analyze a single clothing image using Modal L4 Hybrid Scanner (or local fallback)."""
    if not image_bytes:
        raise ValueError("Image file is empty.")

    mode = (backend or SCANNER_BACKEND).strip().lower()
    if mode in ("modal", "auto"):
        try:
            response = _call_modal_hybrid(
                image_bytes=image_bytes,
                filename=filename,
                multi_item=False,
                include_cutout=include_cutout,
            )
            return response["primary_item"]
        except Exception as exc:
            if mode == "modal":
                raise RuntimeError(
                    f"Modal Hybrid Clothing Scanner call failed ({MODAL_APP_NAME}): {exc}"
                ) from exc
            print(f"[clothing_extractor] Modal unavailable ({exc}); falling back to local FashionCLIP+CIELAB.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            return extract_clothing_from_pil(img, filename=filename)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid image file or unsupported format.") from exc


def extract_multiple_clothing_items(
    image_bytes: bytes,
    filename: str = "upload.jpg",
    include_cutout: bool = True,
) -> Dict[str, Any]:
    """Analyze a full-outfit photo and extract multiple segmented garments via Modal L4."""
    if not image_bytes:
        raise ValueError("Image file is empty.")
    return _call_modal_hybrid(
        image_bytes=image_bytes,
        filename=filename,
        multi_item=True,
        include_cutout=include_cutout,
    )
