import base64
import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from modules.ai_stylist import run_stylist_prompt
from modules.body_analyzer import (
    analyze_body_shape,
    analyze_body_shape_two_view,
    analyze_body_shape_with_preview,
    render_body_debug_image,
)
from modules.clothing_extractor import (
    extract_clothing_attributes,
    extract_multiple_clothing_items,
)
from modules.recommender import (
    auto_mix_outfits,
    complete_outfit,
    normalize_category,
    optimize_outfit,
    plan_weekly_outfits,
    rate_custom_outfit,
    recommend_outfits,
    recommend_styles_for_body,
    recommend_styles_from_wardrobe,
    suggest_wardrobe_gaps,
)

# ------------------------------------------------------------------
# PATHS & DIRECTORIES (temporary replacement for SQL Server)
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
STORE_FILE = DATA_DIR / "store.json"
UPLOADS_DIR = PROJECT_ROOT / "uploads"
CLOTHING_UPLOADS_DIR = UPLOADS_DIR / "clothing"
BODY_UPLOADS_DIR = UPLOADS_DIR / "body"
STATIC_DIR = PROJECT_ROOT / "static"

for folder in (DATA_DIR, CLOTHING_UPLOADS_DIR, BODY_UPLOADS_DIR, STATIC_DIR):
    folder.mkdir(parents=True, exist_ok=True)

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
CONTENT_TYPE_TO_EXT = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}

app = FastAPI(title="AI Outfit Recommender API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ------------------------------------------------------------------
# LOCAL JSON STORAGE (auto-save to data/store.json)
# ------------------------------------------------------------------
_store_lock = threading.Lock()
WARDROBE_STORE: List[Dict[str, Any]] = []
BODY_PROFILE_STORE: Dict[str, Any] = {"body_shape": "rectangle"}


def _save_store_unlocked() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "wardrobe": WARDROBE_STORE,
        "body_profile": BODY_PROFILE_STORE,
    }
    tmp_file = STORE_FILE.with_suffix(".tmp")
    tmp_file.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(tmp_file, STORE_FILE)


def _load_store() -> None:
    if not STORE_FILE.is_file():
        return
    try:
        raw = json.loads(STORE_FILE.read_text(encoding="utf-8"))
        wardrobe = raw.get("wardrobe", [])
        body_profile = raw.get("body_profile", {"body_shape": "rectangle"})
        if isinstance(wardrobe, list):
            WARDROBE_STORE.clear()
            WARDROBE_STORE.extend(wardrobe)
        if isinstance(body_profile, dict) and body_profile:
            BODY_PROFILE_STORE.clear()
            BODY_PROFILE_STORE.update(body_profile)
    except (OSError, json.JSONDecodeError, ValueError):
        # If store.json is corrupted or empty, start from defaults without crashing
        pass


_load_store()


# ------------------------------------------------------------------
# HELPERS & REQUEST SCHEMAS
# ------------------------------------------------------------------
def _validate_image_upload(file: UploadFile) -> None:
    if file.content_type and not (
        file.content_type.startswith("image/")
        or file.content_type == "application/octet-stream"
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file.content_type}'. Please upload a JPG, PNG, or WEBP image.",
        )


def _safe_image_ext(filename: str, content_type: Optional[str]) -> str:
    ext = Path(filename).suffix.lower()
    if ext in ALLOWED_IMAGE_EXTS:
        return ext
    if content_type and content_type.lower() in CONTENT_TYPE_TO_EXT:
        return CONTENT_TYPE_TO_EXT[content_type.lower()]
    return ".jpg"


def _save_upload_file(folder: Path, data: bytes, filename: str, content_type: Optional[str]) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    ext = _safe_image_ext(filename, content_type)
    stored_name = f"{uuid.uuid4().hex}{ext}"
    (folder / stored_name).write_bytes(data)
    rel_folder = folder.relative_to(UPLOADS_DIR).as_posix()
    return f"/uploads/{rel_folder}/{stored_name}"


def _delete_upload_if_exists(image_url: Optional[str]) -> None:
    if not image_url or not image_url.startswith("/uploads/"):
        return
    rel_path = image_url[len("/uploads/"):]
    target = (UPLOADS_DIR / rel_path).resolve()
    try:
        target.relative_to(UPLOADS_DIR.resolve())
    except ValueError:
        return
    if target.is_file():
        try:
            target.unlink()
        except OSError:
            pass


class WardrobeItemIn(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: Optional[int] = None
    name: Optional[str] = None
    main_category: str
    item_type: str
    fit_silhouette: str = "regular fit"
    pattern: str = "solid"
    style: str = "casual"
    secondary_styles: List[str] = Field(default_factory=list)
    primary_color: str = "grey"
    primary_hex: Optional[str] = None
    secondary_color: Optional[str] = None
    fabric: Optional[str] = None
    formality: Optional[int] = None
    season: Optional[str] = None
    visual_description: Optional[str] = None
    is_ready: bool = True
    image_url: Optional[str] = None
    cutout_url: Optional[str] = None
    embedding: Optional[List[float]] = None


class ReadyStatusIn(BaseModel):
    is_ready: bool


class BodyProfileIn(BaseModel):
    model_config = ConfigDict(extra="allow")
    body_shape: str = "rectangle"


class OutfitRateIn(BaseModel):
    item_ids: List[int] = Field(min_length=1)
    style: str = "casual"
    season: Optional[str] = None


class OutfitCompleteIn(BaseModel):
    locked_item_ids: List[int] = Field(default_factory=list)
    style: str = "casual"
    season: Optional[str] = None
    top_k: int = Field(default=3, ge=1, le=10)
    exclude_outerwear: bool = False
    prefer_outerwear: bool = False


class OutfitOptimizeIn(BaseModel):
    current_item_ids: List[int] = Field(default_factory=list)
    locked_item_ids: List[int] = Field(default_factory=list)
    style: str = "casual"
    season: Optional[str] = None


class StylistPromptIn(BaseModel):
    prompt: str = Field(min_length=2, max_length=400)
    current_item_ids: List[int] = Field(default_factory=list)
    locked_item_ids: List[int] = Field(default_factory=list)
    fallback_style: str = "casual"
    fallback_season: Optional[str] = None
    top_k: int = Field(default=3, ge=1, le=10)


class AutoMixIn(BaseModel):
    count: int = Field(default=3, ge=1, le=7)
    style: Optional[str] = None
    season: Optional[str] = None
    allow_footwear_reuse: bool = True


class WeeklyPlanIn(BaseModel):
    days: int = Field(default=5, ge=1, le=7)
    style: Optional[str] = None
    season: Optional[str] = None
    allow_footwear_reuse: bool = True


class WearOutfitIn(BaseModel):
    item_ids: List[int] = Field(min_length=1)
    include_footwear: bool = False


# ------------------------------------------------------------------
# FRONTEND UI
# ------------------------------------------------------------------
@app.get("/")
def root():
    return FileResponse(STATIC_DIR / "index.html")


# ------------------------------------------------------------------
# MODULE 1: FASHIONCLIP CLOTHING ATTRIBUTE EXTRACTION
# ------------------------------------------------------------------
@app.post("/clothing/analyze")
def analyze_clothing_image(
    file: UploadFile = File(..., description="Photo of a single clothing item (JPG/PNG/WEBP)"),
    auto_save: bool = Query(
        default=False,
        description="true = automatically save result to WARDROBE_STORE with a new ID",
    ),
    name: Optional[str] = Query(
        default=None,
        description="Custom item name (optional, used when auto_save=true)",
    ),
    is_ready: bool = Query(
        default=True,
        description="Item readiness status when auto_save=true",
    ),
):
    _validate_image_upload(file)
    image_bytes = file.file.read()
    filename = file.filename or "upload.jpg"

    try:
        extracted = extract_clothing_attributes(image_bytes=image_bytes, filename=filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    image_url = _save_upload_file(
        CLOTHING_UPLOADS_DIR,
        image_bytes,
        filename,
        file.content_type,
    )
    cutout_url = None
    cutout_b64 = extracted.pop("cutout_png_b64", None)
    if cutout_b64:
        cutout_name = f"cutout_{uuid.uuid4().hex}.png"
        (CLOTHING_UPLOADS_DIR / cutout_name).write_bytes(base64.b64decode(cutout_b64))
        cutout_url = f"/uploads/clothing/{cutout_name}"

    extracted["is_ready"] = is_ready
    extracted["image_url"] = image_url
    if cutout_url:
        extracted["cutout_url"] = cutout_url

    if auto_save:
        with _store_lock:
            next_id = max((it["id"] for it in WARDROBE_STORE), default=0) + 1
            saved_item = {
                **extracted,
                "id": next_id,
                "name": name,
                "is_ready": is_ready,
                "image_url": image_url,
            }
            WARDROBE_STORE.append(saved_item)
            total_items = len(WARDROBE_STORE)
            _save_store_unlocked()
        return {
            "saved_to_wardrobe": True,
            "total_items": total_items,
            "item": {k: v for k, v in saved_item.items() if k != "embedding"},
            "top_3_styles": extracted["top_3_styles"],
        }

    return {
        "saved_to_wardrobe": False,
        "extracted": {k: v for k, v in extracted.items() if k != "embedding"},
    }


@app.post("/clothing/analyze-outfit")
def analyze_multi_item_outfit_image(
    file: UploadFile = File(..., description="Full-outfit photo to segment into multiple garments (Modal L4)"),
    auto_save: bool = Query(default=False, description="true = automatically save all detected garments to wardrobe"),
    is_ready: bool = Query(default=True, description="Readiness status when auto_save=true"),
):
    _validate_image_upload(file)
    image_bytes = file.file.read()
    filename = file.filename or "outfit.jpg"

    try:
        batch = extract_multiple_clothing_items(image_bytes=image_bytes, filename=filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    source_image_url = _save_upload_file(
        CLOTHING_UPLOADS_DIR, image_bytes, filename, file.content_type
    )
    processed_items: List[Dict[str, Any]] = []

    for item in batch.get("items", []):
        cutout_b64 = item.pop("cutout_png_b64", None)
        cutout_url = None
        if cutout_b64:
            cutout_name = f"cutout_{uuid.uuid4().hex}.png"
            (CLOTHING_UPLOADS_DIR / cutout_name).write_bytes(base64.b64decode(cutout_b64))
            cutout_url = f"/uploads/clothing/{cutout_name}"
        item["is_ready"] = is_ready
        item["image_url"] = cutout_url or source_image_url
        if cutout_url:
            item["cutout_url"] = cutout_url
        processed_items.append(item)

    if auto_save and processed_items:
        saved_public = []
        with _store_lock:
            for item in processed_items:
                next_id = max((it["id"] for it in WARDROBE_STORE), default=0) + 1
                saved = {**item, "id": next_id, "name": None}
                WARDROBE_STORE.append(saved)
                saved_public.append({k: v for k, v in saved.items() if k != "embedding"})
            total_items = len(WARDROBE_STORE)
            _save_store_unlocked()
        return {
            "saved_to_wardrobe": True,
            "item_count": len(saved_public),
            "total_items": total_items,
            "segmentation_mode": batch.get("segmentation_mode"),
            "latency_ms": batch.get("latency_ms"),
            "items": saved_public,
        }

    return {
        "saved_to_wardrobe": False,
        "item_count": len(processed_items),
        "segmentation_mode": batch.get("segmentation_mode"),
        "latency_ms": batch.get("latency_ms"),
        "items": [{k: v for k, v in it.items() if k != "embedding"} for it in processed_items],
    }


# ------------------------------------------------------------------
# MODULE 2: MEDIAPIPE BODY SHAPE ANALYSIS
# ------------------------------------------------------------------
@app.post("/body/analyze")
def analyze_body_image(
    file: UploadFile = File(..., description="Front-facing full-body photo (JPG/PNG/WEBP)"),
    auto_save: bool = Query(
        default=False,
        description="true = automatically save result and preview to BODY_PROFILE_STORE",
    ),
    gender: str = Query(
        default="unisex",
        description="Threshold calibration: unisex | male | female",
    ),
):
    _validate_image_upload(file)
    image_bytes = file.file.read()
    filename = file.filename or "upload.jpg"

    try:
        if auto_save:
            result, preview_bytes = analyze_body_shape_with_preview(
                image_bytes=image_bytes, filename=filename, gender=gender
            )
        else:
            result = analyze_body_shape(
                image_bytes=image_bytes, filename=filename, gender=gender
            )
            preview_bytes = None
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if auto_save and preview_bytes is not None:
        with _store_lock:
            _delete_upload_if_exists(BODY_PROFILE_STORE.get("image_url"))
            _delete_upload_if_exists(BODY_PROFILE_STORE.get("preview_image_url"))

            image_url = _save_upload_file(
                BODY_UPLOADS_DIR,
                image_bytes,
                filename,
                file.content_type,
            )
            preview_name = f"preview_{uuid.uuid4().hex}.png"
            (BODY_UPLOADS_DIR / preview_name).write_bytes(preview_bytes)
            preview_url = f"/uploads/body/{preview_name}"

            result["image_url"] = image_url
            result["preview_image_url"] = preview_url

            BODY_PROFILE_STORE.clear()
            BODY_PROFILE_STORE.update(result)
            _save_store_unlocked()

    return {
        "saved_to_profile": auto_save,
        "body_profile": result,
    }


@app.post("/body/analyze-two-view")
def analyze_body_two_view(
    front_file: UploadFile = File(..., description="Front-facing full-body photo"),
    side_file: UploadFile = File(..., description="Side-profile full-body photo"),
    auto_save: bool = Query(default=False),
    gender: str = Query(default="unisex", description="Threshold calibration: unisex | male | female"),
):
    _validate_image_upload(front_file)
    _validate_image_upload(side_file)
    front_bytes = front_file.file.read()
    side_bytes = side_file.file.read()
    front_name = front_file.filename or "front.jpg"

    try:
        result, preview_bytes = analyze_body_shape_two_view(
            front_image_bytes=front_bytes,
            side_image_bytes=side_bytes,
            front_filename=front_name,
            gender=gender,
            build_preview=auto_save,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if auto_save:
        with _store_lock:
            _delete_upload_if_exists(BODY_PROFILE_STORE.get("image_url"))
            _delete_upload_if_exists(BODY_PROFILE_STORE.get("preview_image_url"))
            image_url = _save_upload_file(
                BODY_UPLOADS_DIR, front_bytes, front_name, front_file.content_type
            )
            result["image_url"] = image_url
            if preview_bytes:
                preview_name = f"preview_{uuid.uuid4().hex}.png"
                (BODY_UPLOADS_DIR / preview_name).write_bytes(preview_bytes)
                result["preview_image_url"] = f"/uploads/body/{preview_name}"
            BODY_PROFILE_STORE.clear()
            BODY_PROFILE_STORE.update(result)
            _save_store_unlocked()

    return {
        "saved_to_profile": auto_save,
        "body_profile": result,
    }


@app.post(
    "/body/analyze-preview",
    responses={200: {"content": {"image/png": {}}}},
)
def analyze_body_image_preview(
    file: UploadFile = File(..., description="Front-facing photo for visual debug mask and measurement lines"),
):
    _validate_image_upload(file)
    image_bytes = file.file.read()
    filename = file.filename or "upload.jpg"

    try:
        png_bytes = render_body_debug_image(image_bytes=image_bytes, filename=filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return Response(content=png_bytes, media_type="image/png")


# ------------------------------------------------------------------
# WARDROBE ENDPOINTS (DEDUPLICATED + is_ready CHECKLIST + IMAGE URL)
# ------------------------------------------------------------------
@app.post("/mock/wardrobe")
def add_or_update_wardrobe_item(payload: WardrobeItemIn):
    data = payload.model_dump()

    with _store_lock:
        if data["id"] is None:
            data["id"] = max((it["id"] for it in WARDROBE_STORE), default=0) + 1
            WARDROBE_STORE.append(data)
            _save_store_unlocked()
            return {
                "action": "created",
                "item": data,
                "total_items": len(WARDROBE_STORE),
            }

        for idx, existing in enumerate(WARDROBE_STORE):
            if existing["id"] == data["id"]:
                if data.get("image_url") is None and existing.get("image_url"):
                    data["image_url"] = existing["image_url"]
                for extra_key in ("filename", "confidence", "embedding", "cutout_url", "scanner_version"):
                    if extra_key in existing and not data.get(extra_key):
                        data[extra_key] = existing[extra_key]
                WARDROBE_STORE[idx] = data
                _save_store_unlocked()
                return {
                    "action": "updated",
                    "message": f"Item id={data['id']} already exists; record updated (no duplicate created).",
                    "item": data,
                    "total_items": len(WARDROBE_STORE),
                }

        WARDROBE_STORE.append(data)
        _save_store_unlocked()
        return {
            "action": "created",
            "item": data,
            "total_items": len(WARDROBE_STORE),
        }


@app.get("/mock/wardrobe")
def get_wardrobe(
    only_ready: Optional[bool] = Query(
        default=None,
        description="Leave empty for all items, true = ready to wear, false = not ready.",
    )
):
    if only_ready is None:
        items = list(WARDROBE_STORE)
    else:
        items = [it for it in WARDROBE_STORE if bool(it.get("is_ready", True)) == only_ready]

    public_items = [
        {**{k: v for k, v in it.items() if k != "embedding"}, "has_embedding": bool(it.get("embedding"))}
        for it in items
    ]
    ready_count = sum(1 for it in WARDROBE_STORE if bool(it.get("is_ready", True)))
    return {
        "total_items": len(WARDROBE_STORE),
        "ready_count": ready_count,
        "unready_count": len(WARDROBE_STORE) - ready_count,
        "returned_count": len(public_items),
        "items": public_items,
    }


@app.patch("/mock/wardrobe/{item_id}/ready")
def toggle_item_ready(item_id: int, payload: ReadyStatusIn):
    with _store_lock:
        for item in WARDROBE_STORE:
            if item["id"] == item_id:
                item["is_ready"] = payload.is_ready
                _save_store_unlocked()
                return {
                    "action": "updated",
                    "item": item,
                }
    raise HTTPException(status_code=404, detail=f"Item with id {item_id} not found.")


@app.delete("/mock/wardrobe/{item_id}")
def delete_wardrobe_item(item_id: int):
    with _store_lock:
        for idx, item in enumerate(WARDROBE_STORE):
            if item["id"] == item_id:
                removed = WARDROBE_STORE.pop(idx)
                _save_store_unlocked()
                _delete_upload_if_exists(removed.get("image_url"))
                _delete_upload_if_exists(removed.get("cutout_url"))
                return {
                    "action": "deleted",
                    "item": removed,
                    "total_items": len(WARDROBE_STORE),
                }
    raise HTTPException(status_code=404, detail=f"Item with id {item_id} not found.")


@app.delete("/mock/wardrobe")
def clear_wardrobe():
    with _store_lock:
        old_urls = [it.get("image_url") for it in WARDROBE_STORE]
        WARDROBE_STORE.clear()
        _save_store_unlocked()
    for url in old_urls:
        _delete_upload_if_exists(url)
    return {
        "action": "cleared",
        "total_items": 0,
    }


# ------------------------------------------------------------------
# BODY PROFILE ENDPOINTS
# ------------------------------------------------------------------
@app.post("/mock/body-profile")
def set_body_profile(payload: BodyProfileIn):
    with _store_lock:
        BODY_PROFILE_STORE.clear()
        BODY_PROFILE_STORE.update(payload.model_dump())
        _save_store_unlocked()
    return {
        "action": "updated",
        "body_profile": BODY_PROFILE_STORE,
    }


@app.get("/mock/body-profile")
def get_body_profile():
    return {"body_profile": BODY_PROFILE_STORE}


# ------------------------------------------------------------------
# MODULE 3: RECOMMEND, RATE, STYLE SUGGESTIONS & WARDROBE GAPS
# ------------------------------------------------------------------
@app.get("/outfit/recommend")
def get_outfit_recommendations(
    style: str = Query(default="casual", description="Target outfit style"),
    top_k: int = Query(default=5, ge=1, le=20, description="Max recommendations returned"),
    season: Optional[str] = Query(default=None, description="Optional weather/season filter: hot | all-season | cool | cold"),
):
    result = recommend_outfits(
        wardrobe=WARDROBE_STORE,
        body_profile=BODY_PROFILE_STORE,
        style=style,
        top_k=top_k,
        season=season,
    )
    return {
        "style": style,
        "season": season,
        "recommendations": result,
    }


@app.post("/outfit/rate")
def rate_outfit(payload: OutfitRateIn):
    selected_items = []
    missing_ids = []
    seen_ids = set()

    for item_id in payload.item_ids:
        if item_id in seen_ids:
            continue
        seen_ids.add(item_id)
        found = next((it for it in WARDROBE_STORE if it["id"] == item_id), None)
        if found is None:
            missing_ids.append(item_id)
        else:
            selected_items.append(found)

    if missing_ids:
        raise HTTPException(
            status_code=404,
            detail=f"Wardrobe item ID(s) not found: {missing_ids}",
        )

    result = rate_custom_outfit(
        selected_items=selected_items,
        body_profile=BODY_PROFILE_STORE,
        style=payload.style,
        season=payload.season,
    )
    return {
        "style": payload.style,
        "item_ids": [it["id"] for it in selected_items],
        "rating": result,
    }


@app.post("/outfit/complete")
def ai_complete_outfit(payload: OutfitCompleteIn):
    return complete_outfit(
        wardrobe=WARDROBE_STORE,
        body_profile=BODY_PROFILE_STORE,
        locked_item_ids=payload.locked_item_ids,
        style=payload.style,
        season=payload.season,
        top_k=payload.top_k,
        exclude_outerwear=payload.exclude_outerwear,
        prefer_outerwear=payload.prefer_outerwear,
    )


@app.post("/outfit/optimize")
def ai_optimize_outfit(payload: OutfitOptimizeIn):
    return optimize_outfit(
        wardrobe=WARDROBE_STORE,
        body_profile=BODY_PROFILE_STORE,
        current_item_ids=payload.current_item_ids,
        style=payload.style,
        season=payload.season,
        locked_item_ids=payload.locked_item_ids,
    )


@app.post("/outfit/stylist-prompt")
def ai_stylist_prompt(payload: StylistPromptIn):
    return run_stylist_prompt(
        prompt=payload.prompt,
        wardrobe=WARDROBE_STORE,
        body_profile=BODY_PROFILE_STORE,
        current_item_ids=payload.current_item_ids,
        locked_item_ids=payload.locked_item_ids,
        fallback_style=payload.fallback_style,
        fallback_season=payload.fallback_season,
        top_k=payload.top_k,
    )


@app.post("/outfit/auto-mix")
def ai_auto_mix_outfits(payload: AutoMixIn):
    return auto_mix_outfits(
        wardrobe=WARDROBE_STORE,
        body_profile=BODY_PROFILE_STORE,
        count=payload.count,
        season=payload.season,
        style=payload.style,
        allow_footwear_reuse=payload.allow_footwear_reuse,
    )


@app.post("/outfit/weekly-plan")
def ai_weekly_outfit_plan(payload: WeeklyPlanIn):
    return plan_weekly_outfits(
        wardrobe=WARDROBE_STORE,
        body_profile=BODY_PROFILE_STORE,
        days=payload.days,
        season=payload.season,
        style=payload.style,
        allow_footwear_reuse=payload.allow_footwear_reuse,
    )


@app.post("/outfit/wear")
def mark_outfit_worn(payload: WearOutfitIn):
    """Single-use laundry action: marks worn clothing items as is_ready=False."""
    target_ids = {int(i) for i in payload.item_ids}
    updated_ids: List[int] = []
    skipped_footwear_ids: List[int] = []

    with _store_lock:
        for item in WARDROBE_STORE:
            if item.get("id") not in target_ids:
                continue
            slot = normalize_category(item.get("main_category", ""))
            if slot == "footwear" and not payload.include_footwear:
                skipped_footwear_ids.append(item["id"])
                continue
            item["is_ready"] = False
            updated_ids.append(item["id"])
        if updated_ids:
            _save_store_unlocked()

    if not updated_ids and not skipped_footwear_ids:
        raise HTTPException(status_code=404, detail="No matching wardrobe items found.")

    ready_remaining = sum(1 for it in WARDROBE_STORE if bool(it.get("is_ready", True)))
    return {
        "action": "moved_to_laundry",
        "laundry_item_ids": updated_ids,
        "kept_ready_footwear_ids": skipped_footwear_ids,
        "ready_remaining": ready_remaining,
    }


@app.get("/style/recommend-by-body")
def get_styles_by_body_shape(
    top_k: int = Query(default=5, ge=1, le=20, description="Max styles returned"),
):
    return recommend_styles_for_body(
        body_profile=BODY_PROFILE_STORE,
        top_k=top_k,
    )


@app.get("/style/from-wardrobe")
def get_styles_from_wardrobe(
    top_k: int = Query(default=5, ge=1, le=20, description="Max styles returned"),
    only_achievable: bool = Query(
        default=False,
        description="true = show only styles that are ready_to_wear or playable_with_tweaks",
    ),
    season: Optional[str] = Query(default=None, description="Optional weather/season filter"),
):
    return recommend_styles_from_wardrobe(
        wardrobe=WARDROBE_STORE,
        body_profile=BODY_PROFILE_STORE,
        top_k=top_k,
        only_achievable=only_achievable,
        season=season,
    )


@app.get("/wardrobe/gaps")
def get_wardrobe_gaps(
    style: str = Query(default="casual", description="Target style to check gaps for"),
):
    return suggest_wardrobe_gaps(
        wardrobe=WARDROBE_STORE,
        body_profile=BODY_PROFILE_STORE,
        style=style,
    )