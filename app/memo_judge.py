"""Model 2 (memo forgery, by 재환) for the TrueTrade UI: one call per photo.

Same steps as 재환's predict_one.py (feat/JaehwanYoo-model2): Grounding DINO finds the memo, the
EfficientNet-B0 scores the memo crop. Three levels on the logit, set by 재환 for model2_final.pth only:
  suspicious: logit >= -1.935 (probability 0.1262, the checkpoint's best-val-F1 threshold)
  ai:         logit >= 16.58  (1% of val real photos above it, same rule as model 1's AI level)
Logits, not probabilities: the AI threshold is probability 0.99999994, indistinguishable from 1.0.
If no memo is found the whole photo is scored ("fallback"); 재환 says that result is not
reliable, so it is reported but not used in the final verdict.
"""

import torch
from PIL import Image, ImageOps

from src.models.model2_memo.boxes import FULL_BOX, expand_box, to_pixels
from src.models.model2_memo.dataset import build_transform, crop_region
from src.models.model2_memo.explain import crop_cam, gradcam
from src.models.model2_memo.locate import HFZeroShotDetector, choose_box
from src.models.model2_memo.model import build_model

CHECKPOINT = "outputs/model2/model2_final.pth"
THRESHOLDS = {"suspicious": -1.935, "ai": 16.58}  # logits; recompute if the model is retrained


def load_memo_model(checkpoint=CHECKPOINT, device="auto"):
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg, loc = ck["config"], ck["config"]["locate"]
    model = build_model(cfg["model"], pretrained=False)
    model.load_state_dict(ck["model_state"])
    assert abs(float(ck["threshold"]) - 0.1262) < 1e-3, "THRESHOLDS were set for model2_final.pth"
    return {"model": model.to(dev).eval(), "device": dev, "config": cfg,
            "detector": HFZeroShotDetector(loc["model_id"], loc["queries"], loc["box_threshold"], loc["text_threshold"]),
            "transform": build_transform(cfg, train=False)}


def judge_memo(m, image_or_path):
    """{logit, probability, suspicious, ai, level: pass|suspicious|ai|unknown, found, box (0-1), crop_px (crop area on the photo), crop, heat (crop-sized 0-1)}"""
    if isinstance(image_or_path, Image.Image):
        image = ImageOps.exif_transpose(image_or_path).convert("RGB")
    else:
        with Image.open(image_or_path) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
    loc = m["config"]["locate"]
    chosen = choose_box(m["detector"].detect(image), loc["min_area_frac"], loc["max_area_frac"])
    box = chosen[0] if chosen else FULL_BOX
    tensor = m["transform"](image, box).unsqueeze(0).to(m["device"])
    with torch.inference_mode():
        logit = float(m["model"](tensor).float()[0])
    cam, probability = gradcam(m["model"], tensor)
    margin = m["config"]["crop"]["margin"]
    crop = crop_region(image, box, margin)
    level = ("unknown" if not chosen else "ai" if logit >= THRESHOLDS["ai"]
             else "suspicious" if logit >= THRESHOLDS["suspicious"] else "pass")
    return {"logit": logit, "probability": probability, **THRESHOLDS, "level": level, "found": bool(chosen),
            "box": tuple(box), "crop_px": to_pixels(expand_box(box, margin), *image.size), "crop": crop,
            "heat": crop_cam(cam, crop.size, m["config"]["model"]["input_size"])}
