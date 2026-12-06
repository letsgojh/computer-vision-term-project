"""Calibrate v6 thresholds per photo size (short side), on the same real val photos as evaluate_native.py.

v6 looks for missing camera noise, which also fades when a real photo is downscaled, so the native
thresholds flag many small real photos. Each val real photo (outputs/model1/native_eval_v6/val_real_scores.csv,
517 photos: COCO, FraudBench real, team val) is downscaled to short side 512 (bicubic, then JPEG
quality 95 like the team's resize test set; photos already smaller are kept), scored with v6 (max tile
logit). ai keeps the 1% false-alarm rule; suspicious uses 15% (not 5%) because small photos lose the edit
traces and missing a fake costs more than asking an honest seller for another photo.
Writes "by_short_side" into the v6 thresholds.json; local_detector.thresholds_for picks the entry.
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src.models.model1_full_image.inference import load_detector
from src.models.model1_full_image.local_detector import scan
from src.models.model1_full_image.thresholds import save_thresholds

# calibration short side -> used for photos with short side below this. A 1024 entry (photos 768-1535)
# was tried: its thresholds were close to native (suspicious 16.7, ai 22.9) and it only lowered recall
# on 768x1024 SDXL fakes, so it was dropped (DEVELOPMENT_LOG, "사진 크기별 v6 임계값").
SIZES = {512: 768}


def downscale(path, short):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
    if min(image.size) > short:
        scale = short / min(image.size)
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.BICUBIC)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=95)
    buffer.seek(0)
    return Image.open(buffer)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="outputs/model1/local_native_v6/checkpoints/best_model.pth")
    parser.add_argument("--val", default="outputs/model1/native_eval_v6/val_real_scores.csv")
    args = parser.parse_args()
    model, checkpoint, device = load_detector(args.checkpoint)
    val = pd.read_csv(args.val, keep_default_na=False)
    th_path = Path(args.checkpoint).resolve().parent.parent / "thresholds.json"
    th = json.loads(th_path.read_text(encoding="utf-8"))
    entries, scores = [], {"native": val["max"].to_numpy()}
    for short, below in SIZES.items():
        logits = np.array([scan(model, checkpoint, device, downscale(p, short))[0].max() for p in val.image_path])
        scores[short] = logits
        entries.append({"max_short_side": below, "calibrated_at": short,
                        "suspicious": float(np.quantile(logits, 0.85)), "ai": float(np.quantile(logits, 0.99)),
                        "rule": f"suspicious = 15% / ai = 1% false-alarm rate on real val photos at {short}"})
        print(short, entries[-1], flush=True)
    th["by_short_side"] = entries  # photos with short side >= the last max_short_side use the native thresholds
    save_thresholds(th_path, th)
    pd.DataFrame({"image_path": val.image_path, "source": val.source, **{f"v6_{k}": v for k, v in scores.items()}}).to_csv(
        th_path.parent / "val_real_by_size.csv", index=False)


if __name__ == "__main__":
    main()
