"""
src/augment.py — Augment labeled ID card images into training crops.

For each labeled image:
  1. Preprocess (deskew, resize, enhance)
  2. Crop each field region
  3. Apply augmentations (rotation, brightness, noise, blur, perspective)
  4. Save crop + label pairs ready for TrOCR training

Run: python -m src.augment
"""

import cv2
import json
import yaml
import numpy as np
import random
from pathlib import Path
from tqdm import tqdm
import albumentations as A

with open("config.yaml") as f:
    CFG = yaml.safe_load(f)

RAW_DIR    = Path(CFG["data"]["raw_dir"])
LABELED_DIR = Path(CFG["data"]["labeled_dir"])
AUG_DIR    = Path(CFG["data"]["augmented_dir"])
AUG_DIR.mkdir(parents=True, exist_ok=True)

REGIONS = CFG["regions"]
IMG_CFG = CFG["image"]

# Augmentation pipeline — realistic degradations a phone camera introduces
AUGMENT = A.Compose([
    A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.7),
    A.GaussNoise(var_limit=(5, 30), p=0.5),
    A.GaussianBlur(blur_limit=(1, 3), p=0.4),
    A.Rotate(limit=3, border_mode=cv2.BORDER_REPLICATE, p=0.6),
    A.Perspective(scale=(0.01, 0.04), p=0.4),
    A.RandomShadow(shadow_roi=(0, 0, 1, 1), num_shadows_lower=1,
                   num_shadows_upper=2, shadow_dimension=4, p=0.3),
    A.ImageCompression(quality_lower=70, quality_upper=95, p=0.4),
])

# How many augmented copies per original crop
AUGMENTS_PER_CROP = 8


def preprocess(img: np.ndarray) -> np.ndarray:
    """Deskew, resize, bilateral denoise, CLAHE contrast."""
    h, w = img.shape[:2]
    min_w = IMG_CFG["min_width"]
    if w < min_w:
        scale = min_w / w
        img = cv2.resize(img, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_CUBIC)

    # Bilateral filter — preserves Khmer stroke edges
    d   = IMG_CFG["bilateral_d"]
    sc  = IMG_CFG["bilateral_sc"]
    ss  = IMG_CFG["bilateral_ss"]
    img = cv2.bilateralFilter(img, d, sc, ss)

    # CLAHE adaptive contrast
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clip = IMG_CFG["clahe_clip"]
    grid = tuple(IMG_CFG["clahe_grid"])
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid)
    l = clahe.apply(l)
    img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    return img


def crop_region(img: np.ndarray, region: list) -> np.ndarray:
    """Crop a field region from the full card image."""
    h, w = img.shape[:2]
    rx, ry, rw, rh = region
    x1 = max(0, int(rx * w))
    y1 = max(0, int(ry * h))
    x2 = min(w, int((rx + rw) * w))
    y2 = min(h, int((ry + rh) * h))
    crop = img[y1:y2, x1:x2]
    # Pad to minimum height so TrOCR encoder doesn't get degenerate inputs
    if crop.shape[0] < 32:
        pad = 32 - crop.shape[0]
        crop = cv2.copyMakeBorder(crop, pad//2, pad - pad//2, 0, 0,
                                  cv2.BORDER_REPLICATE)
    return crop


def augment_and_save(crop: np.ndarray, label: str, out_prefix: str):
    """Save original crop + N augmented versions."""
    results = []

    # Save original (clean)
    orig_path = AUG_DIR / f"{out_prefix}_orig.jpg"
    cv2.imwrite(str(orig_path), crop)
    results.append((str(orig_path), label))

    # Save augmented copies
    for i in range(AUGMENTS_PER_CROP):
        aug_img = AUGMENT(image=crop)["image"]
        aug_path = AUG_DIR / f"{out_prefix}_aug{i}.jpg"
        cv2.imwrite(str(aug_path), aug_img)
        results.append((str(aug_path), label))

    return results


def build_dataset():
    """Process all labeled images → crops → augmented crops → manifest."""
    label_files = sorted(LABELED_DIR.glob("*.json"))
    if not label_files:
        print(f"No label files found in {LABELED_DIR}/")
        print("Run tools/labeler.py first to label your images.")
        return

    print(f"Processing {len(label_files)} labeled images...")
    print(f"Each image → {len(REGIONS)} fields × {AUGMENTS_PER_CROP + 1} copies")

    manifest = []  # list of {image_path, field, label}
    skipped  = 0

    for label_file in tqdm(label_files, desc="Augmenting"):
        with open(label_file, encoding="utf-8") as f:
            labels = json.load(f)

        # Find matching image
        img_path = None
        for ext in [".jpg", ".jpeg", ".png", ".webp"]:
            candidate = RAW_DIR / (label_file.stem + ext)
            if candidate.exists():
                img_path = candidate
                break

        if img_path is None:
            print(f"  ✗ No image for {label_file.name}, skipping")
            skipped += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            skipped += 1
            continue

        img = preprocess(img)

        for field, region in REGIONS.items():
            label_val = labels.get(field, "").strip()
            if not label_val:
                continue  # skip unlabeled fields

            crop = crop_region(img, region)
            prefix = f"{label_file.stem}_{field}"
            pairs = augment_and_save(crop, label_val, prefix)

            for img_path_str, lbl in pairs:
                manifest.append({
                    "image": img_path_str,
                    "field": field,
                    "label": lbl,
                })

    # Save manifest
    manifest_path = AUG_DIR / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n✓ Done!")
    print(f"  Total training samples: {len(manifest)}")
    print(f"  Skipped images:         {skipped}")
    print(f"  Manifest:               {manifest_path}")

    # Print per-field stats
    from collections import Counter
    field_counts = Counter(item["field"] for item in manifest)
    print("\n  Samples per field:")
    for field, count in sorted(field_counts.items()):
        print(f"    {field:<14} {count:>5}")


if __name__ == "__main__":
    build_dataset()
