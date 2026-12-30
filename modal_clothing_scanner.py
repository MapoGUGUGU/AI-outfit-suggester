"""
Modal L4 GPU Hybrid Clothing Scanner for PROJECT_AI_WARDROBE.

4-Stage Pipeline:
  1. Garment Segmentation: SegFormer-B2-Clothes + rembg (isnet-general-use)
  2. Color Engine:         CIELAB K-Means on masked garment pixels
  3. Attribute Tagging:    Qwen2.5-VL-7B-Instruct (4-bit NF4 on L4) -> strict JSON
  4. Visual Embedding:     FashionCLIP (512-dim L2-normalized vector + verification)

Usage:
  # Run a one-off test on Modal L4 GPU:
  modal run modal_clothing_scanner.py --image-path path/to/shirt.jpg

  # Deploy as a persistent scale-to-zero Modal service + HTTPS endpoint:
  modal deploy modal_clothing_scanner.py
"""

import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "ai-wardrobe-hybrid-scanner"
VOLUME_NAME = "ai-wardrobe-model-cache"
CACHE_DIR = "/cache"

VLM_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
SEGFORMER_MODEL_ID = "mattmdjaga/segformer_b2_clothes"
FASHIONCLIP_MODEL_ID = "patrickjohncyh/fashion-clip"
REMBG_MODEL_NAME = "isnet-general-use"

app = modal.App(APP_NAME)
model_cache = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

scanner_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "torch>=2.4.0",
        "torchvision>=0.19.0",
        "transformers>=4.49.0",
        "accelerate>=0.34.0",
        "bitsandbytes>=0.45.0",
        "qwen-vl-utils>=0.0.8",
        "safetensors>=0.4.5",
        "sentencepiece>=0.2.0",
        "pillow>=10.4.0",
        "numpy>=1.26.0,<2.3.0",
        "opencv-python-headless>=4.10.0",
        "rembg>=2.0.60",
        "onnxruntime>=1.19.0",
        "fastapi[standard]>=0.115.0",
        "python-multipart>=0.0.9",
        "pydantic>=2.8.0",
    )
    .env(
        {
            "HF_HOME": f"{CACHE_DIR}/huggingface",
            "TORCH_HOME": f"{CACHE_DIR}/torch",
            "U2NET_HOME": f"{CACHE_DIR}/u2net",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_python_source("modules")
)

with scanner_image.imports():
    from fastapi import HTTPException, Request

# SegFormer-B2-Clothes label IDs
# 0:Bg, 1:Hat, 2:Hair, 3:Sunglasses, 4:Upper-clothes, 5:Skirt, 6:Pants, 7:Dress,
# 8:Belt, 9:Left-shoe, 10:Right-shoe, 11:Face, 12:Left-leg, 13:Right-leg,
# 14:Left-arm, 15:Right-arm, 16:Bag, 17:Scarf
PERSON_CLASS_IDS = (2, 11, 12, 13, 14, 15)
SLOT_CLASS_IDS = {
    "top": (4, 7),
    "bottom": (5, 6),
    "footwear": (9, 10),
}


def _crop_with_mask(
    rgb_np: Any,
    mask: Any,
    pad_ratio: float = 0.08,
    max_side: int = 768,
) -> Tuple[Any, Any, Any, Any]:
    """Crop RGB + mask to garment bbox, returning (crop_rgb, crop_mask, rgba_pil, white_bg_pil)."""
    import cv2
    import numpy as np
    from PIL import Image

    h, w = rgb_np.shape[:2]
    ys, xs = np.where(mask > 0)
    if len(xs) < 25 or len(ys) < 25:
        full_mask = np.ones((h, w), dtype=np.uint8)
        pil_rgb = Image.fromarray(rgb_np)
        pil_rgba = pil_rgb.convert("RGBA")
        return rgb_np, full_mask, pil_rgba, pil_rgb

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    pad_x = int((x1 - x0) * pad_ratio)
    pad_y = int((y1 - y0) * pad_ratio)
    x0 = max(0, x0 - pad_x)
    y0 = max(0, y0 - pad_y)
    x1 = min(w, x1 + pad_x)
    y1 = min(h, y1 + pad_y)

    crop_rgb = rgb_np[y0:y1, x0:x1].copy()
    crop_mask = (mask[y0:y1, x0:x1] > 0).astype(np.uint8)

    ch, cw = crop_rgb.shape[:2]
    if max(ch, cw) > max_side:
        scale = max_side / float(max(ch, cw))
        new_w = max(1, int(round(cw * scale)))
        new_h = max(1, int(round(ch * scale)))
        crop_rgb = cv2.resize(crop_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        crop_mask = cv2.resize(crop_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    alpha = (crop_mask * 255).astype(np.uint8)
    rgba_np = np.dstack([crop_rgb, alpha])
    rgba_pil = Image.fromarray(rgba_np, mode="RGBA")

    white_bg = np.full_like(crop_rgb, 255)
    white_bg[crop_mask > 0] = crop_rgb[crop_mask > 0]
    white_bg_pil = Image.fromarray(white_bg, mode="RGB")

    return crop_rgb, crop_mask, rgba_pil, white_bg_pil


def _encode_png_b64(pil_image: Any, max_side: int = 512) -> str:
    img = pil_image.copy()
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.cls(
    gpu="L4",
    image=scanner_image,
    volumes={CACHE_DIR: model_cache},
    scaledown_window=60,
    timeout=600,
)
class HybridClothingScanner:
    @modal.enter()
    def load_models(self) -> None:
        import torch
        from rembg import new_session
        from transformers import (
            AutoModelForSemanticSegmentation,
            AutoProcessor,
            BitsAndBytesConfig,
            CLIPModel,
            CLIPProcessor,
            Qwen2_5_VLForConditionalGeneration,
            SegformerImageProcessor,
        )

        t0 = time.perf_counter()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[HybridScanner] Loading models on {self.device}...")

        # Stage 1a: SegFormer garment parser
        self.seg_processor = SegformerImageProcessor.from_pretrained(SEGFORMER_MODEL_ID)
        self.seg_model = (
            AutoModelForSemanticSegmentation.from_pretrained(SEGFORMER_MODEL_ID)
            .to(self.device)
            .eval()
        )
        if self.device == "cuda":
            self.seg_model = self.seg_model.half()

        # Stage 1b: rembg for clean single-item flat-lay / hanger cutouts
        self.rembg_session = new_session(REMBG_MODEL_NAME)

        # Stage 3: Qwen2.5-VL-7B-Instruct (4-bit NF4 -> ~6.5 GB VRAM on L4)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        self.vlm_processor = AutoProcessor.from_pretrained(
            VLM_MODEL_ID,
            size={"shortest_edge": 256 * 28 * 28, "longest_edge": 512 * 28 * 28},
        )
        self.vlm_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            VLM_MODEL_ID,
            quantization_config=bnb_config,
            device_map="auto",
        ).eval()

        # Stage 4: FashionCLIP for 512-dim visual embeddings + zero-shot cross-check
        self.clip_processor = CLIPProcessor.from_pretrained(FASHIONCLIP_MODEL_ID)
        self.clip_model = CLIPModel.from_pretrained(FASHIONCLIP_MODEL_ID).to(self.device).eval()
        self._clip_text_cache: Dict[Tuple[str, ...], Tuple[List[str], Any]] = {}

        # Persist downloaded weights to the Modal Volume for fast future cold starts
        model_cache.commit()
        elapsed = time.perf_counter() - t0
        print(f"[HybridScanner] All 4 stages loaded in {elapsed:.1f}s.")

    def _segment_garments(
        self,
        pil_rgb: Any,
        rgb_np: Any,
        multi_item: bool,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Stage 1: Auto-route between person multi-garment parsing and single-item rembg."""
        import numpy as np
        import torch
        import torch.nn.functional as F
        from rembg import remove

        h, w = rgb_np.shape[:2]
        total_px = float(h * w)

        # Run SegFormer clothes parser
        seg_inputs = self.seg_processor(images=pil_rgb, return_tensors="pt")
        pixel_values = seg_inputs["pixel_values"].to(self.device)
        if self.device == "cuda":
            pixel_values = pixel_values.half()

        with torch.no_grad():
            logits = self.seg_model(pixel_values=pixel_values).logits
            upsampled = F.interpolate(
                logits.float(),
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
            seg_map = upsampled.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

        person_px = int(np.isin(seg_map, PERSON_CLASS_IDS).sum())
        has_person = (person_px / total_px) >= 0.015

        slot_masks: List[Tuple[str, Any, float]] = []
        for slot_name, class_ids in SLOT_CLASS_IDS.items():
            m = np.isin(seg_map, class_ids).astype(np.uint8)
            coverage = float(m.sum()) / total_px
            if coverage >= 0.025:
                slot_masks.append((slot_name, m, coverage))

        # Case A: Person wearing an outfit -> use SegFormer slots so face/skin/room stay excluded
        if has_person and slot_masks:
            slot_masks.sort(key=lambda x: x[2], reverse=True)
            selected = slot_masks if multi_item else [slot_masks[0]]
            regions = []
            for slot_name, m, cov in selected:
                crop_rgb, crop_mask, rgba_pil, white_bg_pil = _crop_with_mask(rgb_np, m)
                regions.append(
                    {
                        "hint_category": slot_name,
                        "crop_rgb": crop_rgb,
                        "crop_mask": crop_mask,
                        "rgba_pil": rgba_pil,
                        "white_bg_pil": white_bg_pil,
                        "coverage_pct": round(cov * 100.0, 1),
                    }
                )
            return regions, "segformer_person_parse"

        # Case B: Single flat-lay / hanger garment -> use rembg for crisp foreground cutout
        rembg_rgba = remove(pil_rgb, session=self.rembg_session)
        alpha = np.array(rembg_rgba.convert("RGBA"))[:, :, 3]
        fg_mask = (alpha > 128).astype(np.uint8)
        fg_cov = float(fg_mask.sum()) / total_px

        # Fallback to largest SegFormer mask if rembg failed to isolate foreground
        if fg_cov < 0.03 and slot_masks:
            slot_masks.sort(key=lambda x: x[2], reverse=True)
            hint_cat, fg_mask, fg_cov = slot_masks[0]
            mode = "segformer_fallback"
        else:
            hint_cat = slot_masks[0][0] if slot_masks else None
            mode = "rembg_single_item"

        crop_rgb, crop_mask, rgba_pil, white_bg_pil = _crop_with_mask(rgb_np, fg_mask)
        return (
            [
                {
                    "hint_category": hint_cat,
                    "crop_rgb": crop_rgb,
                    "crop_mask": crop_mask,
                    "rgba_pil": rgba_pil,
                    "white_bg_pil": white_bg_pil,
                    "coverage_pct": round(fg_cov * 100.0, 1),
                }
            ],
            mode,
        )

    def _run_vlm(self, garment_pil: Any, hint_category: Optional[str]) -> Tuple[Dict[str, Any], str]:
        """Stage 3: Qwen2.5-VL-7B structured JSON attribute extraction."""
        import torch
        from qwen_vl_utils import process_vision_info
        from modules.clothing_schema import (
            build_vlm_prompts,
            normalize_vlm_attributes,
            parse_json_response,
        )

        system_prompt, user_prompt = build_vlm_prompts(hint_category=hint_category)
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": garment_pil},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]

        text_prompt = self.vlm_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.vlm_processor(
            text=[text_prompt],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.vlm_model.device)

        with torch.no_grad():
            generated_ids = self.vlm_model.generate(
                **inputs,
                max_new_tokens=240,
                do_sample=False,
            )

        trimmed_ids = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        raw_text = self.vlm_processor.batch_decode(
            trimmed_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        parsed = parse_json_response(raw_text)
        normalized = normalize_vlm_attributes(parsed, fallback_category=hint_category)
        return normalized, raw_text

    def _extract_clip_features(self, white_bg_pil: Any) -> Tuple[List[float], List[Dict[str, Any]]]:
        """Stage 4: Extract 512-dim FashionCLIP embedding + style similarity distribution."""
        import torch
        import torch.nn.functional as F
        from modules.recommender import STYLE_PROFILES

        style_overrides = {
            "old money": "old money quiet luxury aesthetic outfit",
            "korean": "korean minimalist fashion outfit",
            "minimalist": "clean minimalist outfit",
            "dark academia": "dark academia vintage tailored outfit",
            "smart casual": "smart casual neat outfit",
            "gorpcore": "gorpcore outdoor technical outfit",
            "workwear": "heritage workwear utility outfit",
        }
        style_keys = list(STYLE_PROFILES.keys())
        style_texts = tuple(
            f"a photo of {style_overrides.get(k, f'{k} outfit')}" for k in style_keys
        )

        with torch.no_grad():
            img_inputs = self.clip_processor(images=white_bg_pil, return_tensors="pt")
            pixel_values = img_inputs["pixel_values"].to(self.device)
            img_out = self.clip_model.get_image_features(pixel_values=pixel_values)
            img_emb = img_out if isinstance(img_out, torch.Tensor) else getattr(img_out, "image_embeds", img_out.pooler_output)
            if img_emb.shape[-1] != self.clip_model.visual_projection.out_features:
                img_emb = self.clip_model.visual_projection(img_emb)
            img_emb = F.normalize(img_emb.float(), p=2, dim=-1)

            cached = self._clip_text_cache.get(style_texts)
            if cached is None:
                txt_inputs = self.clip_processor(
                    text=list(style_texts),
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                )
                txt_inputs = {k: v.to(self.device) for k, v in txt_inputs.items()}
                txt_out = self.clip_model.get_text_features(**txt_inputs)
                txt_emb = txt_out if isinstance(txt_out, torch.Tensor) else getattr(txt_out, "text_embeds", txt_out.pooler_output)
                if txt_emb.shape[-1] != self.clip_model.text_projection.out_features:
                    txt_emb = self.clip_model.text_projection(txt_emb)
                txt_emb = F.normalize(txt_emb.float(), p=2, dim=-1)
                self._clip_text_cache[style_texts] = (style_keys, txt_emb)
            else:
                style_keys, txt_emb = cached

            logit_scale = self.clip_model.logit_scale.exp().float()
            probs = ((img_emb @ txt_emb.T) * logit_scale).softmax(dim=1)[0].cpu().tolist()

        ranked_styles = sorted(zip(style_keys, probs), key=lambda x: x[1], reverse=True)
        clip_top_styles = [
            {"style": lbl, "confidence_pct": round(prob * 100.0, 1)}
            for lbl, prob in ranked_styles[:3]
        ]
        embedding = [round(float(x), 6) for x in img_emb[0].cpu().tolist()]
        return embedding, clip_top_styles

    def _process_region(
        self,
        region: Dict[str, Any],
        filename: str,
        segmentation_mode: str,
        include_cutout: bool,
    ) -> Dict[str, Any]:
        from modules.color_engine import extract_dominant_colors

        # Stage 2: Deterministic CIELAB K-Means on masked garment pixels
        color_info = extract_dominant_colors(region["crop_rgb"], region["crop_mask"])

        # Stage 3: Qwen2.5-VL structured semantic attributes (on clean white-bg garment crop)
        vlm_attrs, _ = self._run_vlm(region["white_bg_pil"], region["hint_category"])

        # Stage 4: FashionCLIP 512-dim visual embedding
        embedding, clip_top_styles = self._extract_clip_features(region["white_bg_pil"])

        # Build unified top_3_styles prioritizing VLM primary + secondary styles
        top_styles: List[Dict[str, Any]] = [
            {"style": vlm_attrs["style"], "confidence_pct": vlm_attrs["confidence"]["style"]}
        ]
        for idx, sec in enumerate(vlm_attrs["secondary_styles"]):
            if len(top_styles) >= 3:
                break
            top_styles.append(
                {
                    "style": sec,
                    "confidence_pct": round(max(40.0, vlm_attrs["confidence"]["style"] - (idx + 1) * 12.0), 1),
                }
            )
        for cs in clip_top_styles:
            if len(top_styles) >= 3:
                break
            if all(existing["style"] != cs["style"] for existing in top_styles):
                top_styles.append(cs)

        confidence = dict(vlm_attrs["confidence"])
        confidence["color"] = color_info["color_confidence"]

        item_payload: Dict[str, Any] = {
            "filename": filename,
            "main_category": vlm_attrs["main_category"],
            "item_type": vlm_attrs["item_type"],
            "fit_silhouette": vlm_attrs["fit_silhouette"],
            "pattern": vlm_attrs["pattern"],
            "style": vlm_attrs["style"],
            "secondary_styles": vlm_attrs["secondary_styles"],
            "primary_color": color_info["primary_color"],
            "primary_hex": color_info["primary_hex"],
            "color_group": color_info["color_group"],
            "secondary_color": color_info["secondary_color"],
            "secondary_hex": color_info["secondary_hex"],
            "brightness": color_info["brightness"],
            "undertone": color_info["undertone"],
            "fabric": vlm_attrs["fabric"],
            "formality": vlm_attrs["formality"],
            "season": vlm_attrs["season"],
            "visual_description": vlm_attrs["visual_description"],
            "is_ready": True,
            "confidence": confidence,
            "top_3_styles": top_styles[:3],
            "clip_top_3_styles": clip_top_styles,
            "embedding": embedding,
            "embedding_dim": len(embedding),
            "segmentation_mode": segmentation_mode,
            "mask_coverage_pct": region["coverage_pct"],
            "scanner_version": "hybrid_v2_modal_l4",
        }

        if include_cutout:
            item_payload["cutout_png_b64"] = _encode_png_b64(region["rgba_pil"], max_side=512)

        return item_payload

    def _analyze_impl(
        self,
        image_bytes: bytes,
        filename: str = "upload.jpg",
        multi_item: bool = False,
        include_cutout: bool = True,
    ) -> Dict[str, Any]:
        """Run full 4-stage hybrid clothing analysis on Modal L4 GPU."""
        import numpy as np
        from PIL import Image, ImageOps, UnidentifiedImageError

        if not image_bytes:
            raise ValueError("Image file is empty.")

        t0 = time.perf_counter()
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                pil_rgb = ImageOps.exif_transpose(img).convert("RGB")
                rgb_np = np.ascontiguousarray(np.array(pil_rgb, dtype=np.uint8))
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("Invalid image file or unsupported format.") from exc

        regions, seg_mode = self._segment_garments(pil_rgb, rgb_np, multi_item=multi_item)
        items = [
            self._process_region(
                region=reg,
                filename=filename,
                segmentation_mode=seg_mode,
                include_cutout=include_cutout,
            )
            for reg in regions
        ]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "primary_item": items[0],
            "items": items,
            "item_count": len(items),
            "segmentation_mode": seg_mode,
            "latency_ms": latency_ms,
        }

    @modal.method()
    def analyze_image(
        self,
        image_bytes: bytes,
        filename: str = "upload.jpg",
        multi_item: bool = False,
        include_cutout: bool = True,
    ) -> Dict[str, Any]:
        return self._analyze_impl(
            image_bytes=image_bytes,
            filename=filename,
            multi_item=multi_item,
            include_cutout=include_cutout,
        )

    @modal.fastapi_endpoint(method="POST")
    async def analyze_http(self, request: "Request") -> Dict[str, Any]:
        """Optional HTTPS endpoint accepting multipart form-data ('file', 'multi_item', 'include_cutout')."""
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Missing multipart 'file' upload.")

        image_bytes = await upload.read()
        filename = getattr(upload, "filename", None) or "upload.jpg"
        multi_item = str(form.get("multi_item", "false")).lower() == "true"
        include_cutout = str(form.get("include_cutout", "false")).lower() == "true"

        try:
            return self._analyze_impl(
                image_bytes=image_bytes,
                filename=filename,
                multi_item=multi_item,
                include_cutout=include_cutout,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))


@app.local_entrypoint()
def main(
    image_path: str,
    multi_item: bool = False,
    save_cutout: str = "",
) -> None:
    """CLI test runner: modal run modal_clothing_scanner.py --image-path shirt.jpg"""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    image_bytes = path.read_bytes()
    scanner = HybridClothingScanner()
    result = scanner.analyze_image.remote(
        image_bytes=image_bytes,
        filename=path.name,
        multi_item=multi_item,
        include_cutout=bool(save_cutout),
    )

    if save_cutout and result["items"]:
        b64_png = result["items"][0].get("cutout_png_b64")
        if b64_png:
            out_path = Path(save_cutout)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(base64.b64decode(b64_png))
            print(f"Saved transparent cutout to {out_path}")

    # Omit huge embedding & base64 arrays from terminal summary
    summary = {
        "segmentation_mode": result["segmentation_mode"],
        "item_count": result["item_count"],
        "latency_ms": result["latency_ms"],
        "items": [
            {
                k: v
                for k, v in item.items()
                if k not in ("embedding", "cutout_png_b64")
            }
            for item in result["items"]
        ],
    }
    print(json.dumps(summary, indent=2))
