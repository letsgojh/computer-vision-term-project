"""Model 1 final verdict in one call: CLIP 3-crop (whole-image generation) + v6 (partial edits at native
resolution). The more severe of the two verdicts wins (DEVELOPMENT_LOG, "최종 구성").

    from src.models.model1_full_image.judge import load_models, judge
    models = load_models()                  # once; the CLIP backbone downloads on first use
    result = judge(models, "photo.jpg")     # path or PIL image, as uploaded (do not resize: v6 needs native noise)
    result["final"]                         # "pass" / "suspicious" / "ai"
"""

import json
from pathlib import Path

from PIL import Image, ImageOps

from src.models.model1_full_image.clip_detector import analyze_clip, load_clip_detector
from src.models.model1_full_image.inference import load_detector
from src.models.model1_full_image.local_detector import scan, thresholds_for, tile_heatmap
from src.models.model1_full_image.thresholds import load_thresholds, verdict

CLIP_HEAD = "outputs/model1/clip_probe_v3data_3crop/clip_head.pt"
V6_CHECKPOINT = "outputs/model1/local_native_v6/checkpoints/best_model.pth"
SEVERITY = {"pass": 0, "suspicious": 1, "ai": 2}


def load_models(clip_head=CLIP_HEAD, v6_checkpoint=V6_CHECKPOINT, device="auto"):
    clip_th = load_thresholds(Path(clip_head).parent / "thresholds.json")
    v6_th = json.loads((Path(v6_checkpoint).resolve().parent.parent / "thresholds.json").read_text(encoding="utf-8"))
    return {"clip": load_clip_detector(clip_head, device), "clip_th": clip_th, "views": int(clip_th.get("views", 1)),
            "v6": load_detector(v6_checkpoint, device), "v6_th": v6_th}


def level_of(score, th):
    return "ai" if score >= th["ai"] else "suspicious" if score >= th["suspicious"] else "pass"


def judge(models, image_or_path):
    """Return the final level, each detector's score/level/thresholds and an explanation image (or None).

    The image is the v6 tile map when partial edits are suspected, else the CLIP Grad-CAM for an "ai" verdict.
    """
    if isinstance(image_or_path, Image.Image):
        image = ImageOps.exif_transpose(image_or_path).convert("RGB")
    else:
        with Image.open(image_or_path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
    clip = analyze_clip(models["clip"], image, with_heatmap=True, views=models["views"])
    clip_level = verdict(clip["fake_probability"], models["clip_th"]["suspicious"], models["clip_th"]["ai"])
    logits, corners, scanned = scan(*models["v6"], image)
    v6_th = thresholds_for(models["v6_th"], scanned.size)
    score = float(logits.max())
    v6_level = level_of(score, v6_th)
    explanation, kind = None, None
    if v6_level != "pass":
        explanation, kind = tile_heatmap(scanned, logits, corners, v6_th["suspicious"], v6_th["ai"]), "edit"
    elif clip_level == "ai":
        explanation, kind = clip["heatmap"], "gradcam"
    return {"final": max(clip_level, v6_level, key=SEVERITY.get),
            # raw maps for UIs that draw their own overlay: v6 tile logits on the scanned photo, CLIP Grad-CAM (0-1)
            "edit_map": {"image": scanned, "logits": logits, "corners": corners},
            "gradcam_map": clip.get("heatmap_values"),
            "clip": {"probability": clip["fake_probability"], "level": clip_level,
                     "suspicious": models["clip_th"]["suspicious"], "ai": models["clip_th"]["ai"]},
            "edit": {"score": score, "level": v6_level, "suspicious": v6_th["suspicious"], "ai": v6_th["ai"],
                     "size": scanned.size, "tiles": len(logits)},
            "explanation": explanation, "explanation_kind": kind}
