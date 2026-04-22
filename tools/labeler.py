"""
tools/labeler.py — Interactive labeling tool for Cambodian ID card images.

Usage:
    python tools/labeler.py

Controls:
    Arrow keys / A/D  — previous / next image
    S                 — save current labels
    Q                 — quit
    TAB               — cycle through fields
    Enter             — confirm field value

Outputs one JSON file per image into data/labeled/
"""

import cv2
import json
import os
import sys
import yaml
from pathlib import Path

# Load config
with open("config.yaml") as f:
    CFG = yaml.safe_load(f)

RAW_DIR     = Path(CFG["data"]["raw_dir"])
LABELED_DIR = Path(CFG["data"]["labeled_dir"])
LABELED_DIR.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "nid", "name_kh", "name_en", "dob", "gender", "height",
    "pob", "addr", "issue_date", "exp_date", "mark",
    "mrz1", "mrz2", "mrz3"
]

FIELD_TYPES = {
    "pob": "list",   # stored as comma-separated, split on load
    "addr": "list",
}

COLORS = {
    "nid":        (255, 100,  50),
    "name_kh":    ( 50, 200, 255),
    "name_en":    ( 50, 255, 150),
    "dob":        (255, 200,  50),
    "gender":     (200,  50, 255),
    "height":     (100, 255,  50),
    "pob":        ( 50, 100, 255),
    "addr":       (255,  50, 150),
    "issue_date": (200, 200,  50),
    "exp_date":   ( 50, 200, 200),
    "mark":       (180, 180, 180),
    "mrz1":       (255, 255, 100),
    "mrz2":       (255, 255, 130),
    "mrz3":       (255, 255, 160),
}


def load_label(image_path: Path) -> dict:
    label_path = LABELED_DIR / (image_path.stem + ".json")
    if label_path.exists():
        with open(label_path) as f:
            return json.load(f)
    return {field: "" for field in FIELDS}


def save_label(image_path: Path, labels: dict):
    label_path = LABELED_DIR / (image_path.stem + ".json")
    with open(label_path, "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)
    print(f"  ✓ Saved → {label_path.name}")


def draw_overlay(img, labels, regions, active_field=None):
    """Draw colored region boxes and field values on the card."""
    h, w = img.shape[:2]
    overlay = img.copy()

    for field, (rx, ry, rw, rh) in regions.items():
        x1 = int(rx * w)
        y1 = int(ry * h)
        x2 = int((rx + rw) * w)
        y2 = int((ry + rh) * h)
        color = COLORS.get(field, (200, 200, 200))

        alpha = 0.35 if field == active_field else 0.15
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

        # Field name label
        label_text = f"{field}: {labels.get(field, '')[:30]}"
        cv2.putText(overlay, label_text, (x1 + 4, y1 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    result = cv2.addWeighted(overlay, alpha if active_field else 0.2, img, 1 - (alpha if active_field else 0.2), 0)

    # Draw active field box prominently
    if active_field and active_field in regions:
        rx, ry, rw, rh = regions[active_field]
        x1, y1 = int(rx * w), int(ry * h)
        x2, y2 = int((rx + rw) * w), int((ry + rh) * h)
        color = COLORS.get(active_field, (255, 255, 255))
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)

    return result


def input_field_value(field: str, current: str) -> str:
    """Terminal input for a field value (supports Khmer via terminal)."""
    field_type = FIELD_TYPES.get(field, "str")
    hint = " (comma-separated list)" if field_type == "list" else ""
    print(f"\n  Field: {field}{hint}")
    print(f"  Current: '{current}'")
    print(f"  New value (Enter to keep, Space+Enter to clear): ", end="", flush=True)
    val = input().strip()
    if val == "":
        return current
    if val == " ":
        return ""
    return val


def run_labeler():
    images = sorted(RAW_DIR.glob("*.jpg")) + sorted(RAW_DIR.glob("*.png")) + sorted(RAW_DIR.glob("*.webp"))
    if not images:
        print(f"No images found in {RAW_DIR}/")
        print("Put your ID card photos there (JPG/PNG/WEBP) and run again.")
        return

    regions = CFG["regions"]
    idx = 0

    print("=" * 60)
    print("  Cambodian ID Card Labeling Tool")
    print("=" * 60)
    print(f"  {len(images)} images found in {RAW_DIR}/")
    print(f"  Labels saved to {LABELED_DIR}/")
    print()
    print("  Commands:")
    print("    N / D  → next image")
    print("    P / A  → previous image")
    print("    L      → label all fields for this image")
    print("    F      → label a single field")
    print("    S      → save")
    print("    Q      → quit")
    print("=" * 60)

    while True:
        img_path = images[idx]
        labels = load_label(img_path)
        labeled = sum(1 for v in labels.values() if v)

        print(f"\n[{idx+1}/{len(images)}] {img_path.name}  ({labeled}/{len(FIELDS)} fields labeled)")

        # Load and show image
        img = cv2.imread(str(img_path))
        if img is None:
            print("  ✗ Could not read image, skipping")
            idx = (idx + 1) % len(images)
            continue

        # Resize for display
        dh, dw = img.shape[:2]
        max_display = 800
        if dw > max_display:
            scale = max_display / dw
            img_display = cv2.resize(img, (max_display, int(dh * scale)))
        else:
            img_display = img.copy()
            scale = 1.0

        overlay = draw_overlay(img_display, labels, regions)
        cv2.imshow("ID Card Labeler", overlay)

        print("\n  Command (N/P/L/F/S/Q): ", end="", flush=True)
        cmd = input().strip().upper()

        if cmd in ("Q", "QUIT"):
            save_label(img_path, labels)
            print("Saved and quit.")
            break

        elif cmd in ("N", "D", ""):
            save_label(img_path, labels)
            idx = (idx + 1) % len(images)

        elif cmd in ("P", "A"):
            save_label(img_path, labels)
            idx = (idx - 1) % len(images)

        elif cmd == "S":
            save_label(img_path, labels)

        elif cmd == "L":
            print("\n  Labeling all fields. Press Enter to skip a field.\n")
            for field in FIELDS:
                current = labels.get(field, "")
                labels[field] = input_field_value(field, current)
            save_label(img_path, labels)

        elif cmd == "F":
            print(f"\n  Available fields: {', '.join(FIELDS)}")
            print("  Field name: ", end="", flush=True)
            field = input().strip()
            if field in FIELDS:
                labels[field] = input_field_value(field, labels.get(field, ""))
                save_label(img_path, labels)
            else:
                print(f"  Unknown field '{field}'")

        else:
            print("  Unknown command.")

        cv2.destroyAllWindows()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_labeler()
