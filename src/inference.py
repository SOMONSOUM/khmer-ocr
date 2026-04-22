"""
src/inference.py — Run the trained model on a new ID card image.

Usage (CLI):
    python -m src.inference path/to/id_card.jpg

Usage (Python):
    from src.inference import IDCardOCR
    ocr = IDCardOCR()
    result = ocr.predict("card.jpg")
    print(result)
"""

import cv2
import json
import re
import yaml
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from typing import Optional
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from .mrz import parse_mrz
from .utils import khmer_to_arabic, normalize_date

with open("config.yaml") as f:
    CFG = yaml.safe_load(f)

MODEL_DIR  = Path(CFG["models"]["output_dir"])
REGIONS    = CFG["regions"]
INF_CFG    = CFG["inference"]
IMG_CFG    = CFG["image"]


class IDCardOCR:
    """
    Full inference pipeline:
      preprocess → region crop → TrOCR decode → normalize → MRZ validate → score
    """

    def __init__(self, model_dir: Optional[str] = None):
        mdir = model_dir or str(MODEL_DIR)
        print(f"Loading model from {mdir}...")

        self.processor = TrOCRProcessor.from_pretrained(mdir)
        self.model     = VisionEncoderDecoderModel.from_pretrained(mdir)
        self.model.eval()
        self.device = torch.device("cpu")
        self.model.to(self.device)

        print("Model loaded. Ready for inference.")

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        min_w = IMG_CFG["min_width"]
        if w < min_w:
            scale = min_w / w
            img = cv2.resize(img, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_CUBIC)

        img = cv2.bilateralFilter(img,
                                  IMG_CFG["bilateral_d"],
                                  IMG_CFG["bilateral_sc"],
                                  IMG_CFG["bilateral_ss"])

        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=IMG_CFG["clahe_clip"],
            tileGridSize=tuple(IMG_CFG["clahe_grid"]),
        )
        l = clahe.apply(l)
        img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

        # Unsharp mask for text crispness
        blur = cv2.GaussianBlur(img, (0, 0), 3)
        img  = cv2.addWeighted(img, 1.5, blur, -0.5, 0)
        return img

    def _crop(self, img: np.ndarray, region: list) -> Image.Image:
        h, w = img.shape[:2]
        rx, ry, rw, rh = region
        x1 = max(0, int(rx * w))
        y1 = max(0, int(ry * h))
        x2 = min(w, int((rx + rw) * w))
        y2 = min(h, int((ry + rh) * h))
        crop = img[y1:y2, x1:x2]
        if crop.shape[0] < 32:
            pad = 32 - crop.shape[0]
            crop = cv2.copyMakeBorder(crop, pad//2, pad - pad//2, 0, 0,
                                      cv2.BORDER_REPLICATE)
        return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

    def _decode(self, pil_image: Image.Image) -> tuple[str, float]:
        """Run TrOCR on a single crop. Returns (text, confidence)."""
        pixel_values = self.processor(
            images=pil_image, return_tensors="pt"
        ).pixel_values.to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                pixel_values,
                num_beams=INF_CFG["num_beams"],
                max_new_tokens=INF_CFG["max_new_tokens"],
                output_scores=True,
                return_dict_in_generate=True,
            )

        text = self.processor.batch_decode(
            outputs.sequences, skip_special_tokens=True
        )[0].strip()

        # Approximate confidence from sequence scores
        if outputs.scores:
            scores = torch.stack(outputs.scores, dim=1)
            probs  = torch.softmax(scores, dim=-1)
            # Mean max-prob across generated tokens
            conf = probs.max(dim=-1).values.mean().item()
        else:
            conf = 1.0

        return text, conf

    def predict(self, image_input) -> dict:
        """
        Main entry point.
        image_input: file path (str/Path) OR bytes OR numpy array
        Returns structured dict with all ID fields + confidence metadata.
        """
        # Load image
        if isinstance(image_input, (str, Path)):
            img = cv2.imread(str(image_input))
        elif isinstance(image_input, bytes):
            nparr = np.frombuffer(image_input, np.uint8)
            img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        elif isinstance(image_input, np.ndarray):
            img = image_input
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")

        if img is None:
            raise ValueError("Could not decode image")

        # 1. Preprocess
        img = self._preprocess(img)

        # 2. Crop + decode each field region
        raw_fields  = {}
        field_confs = {}

        for field, region in REGIONS.items():
            crop = self._crop(img, region)
            text, conf = self._decode(crop)
            raw_fields[field]  = text
            field_confs[field] = conf

        # 3. Normalize
        data = self._normalize(raw_fields)

        # 4. MRZ cross-validation
        mrz = parse_mrz(
            data.get("mrz1", ""),
            data.get("mrz2", ""),
            data.get("mrz3", ""),
        )

        # 5. Score + validate
        errors, warnings = [], []
        score = 100

        if data.get("nid") and mrz.get("nid"):
            if data["nid"] != mrz["nid"]:
                errors.append(f"NID mismatch — visual:{data['nid']} MRZ:{mrz['nid']}")
                data["nid"] = mrz["nid"]
                score -= 15

        if data.get("dob") and mrz.get("dob"):
            if data["dob"] != mrz["dob"]:
                warnings.append(f"DOB mismatch — using MRZ value: {mrz['dob']}")
                data["dob"] = mrz["dob"]
                score -= 10

        if data.get("gender") and mrz.get("gender"):
            if data["gender"] != mrz["gender"]:
                warnings.append("Gender mismatch — using MRZ value")
                data["gender"] = mrz["gender"]
                score -= 5

        # Penalize low-confidence fields
        low_conf_fields = [
            f for f, c in field_confs.items()
            if c < INF_CFG["confidence_threshold"]
        ]
        if low_conf_fields:
            warnings.append(f"Low confidence on: {', '.join(low_conf_fields)}")
            score -= len(low_conf_fields) * 3

        # Check required fields
        for field in ["nid", "name_kh", "name_en", "dob"]:
            if not data.get(field):
                warnings.append(f"Could not read field: {field}")
                score -= 8

        return {
            **data,
            "confidence":    max(0, score),
            "needs_review":  score < 80 or len(errors) > 0,
            "field_confs":   {k: round(v, 3) for k, v in field_confs.items()},
            "errors":        errors,
            "warnings":      warnings,
        }

    def _normalize(self, raw: dict) -> dict:
        d = dict(raw)

        # NID: digits only
        if d.get("nid"):
            d["nid"] = re.sub(r"[^\d]", "", khmer_to_arabic(d["nid"]))

        # Height: digits only, strip units
        if d.get("height"):
            d["height"] = re.sub(r"[^\d]", "",
                                  khmer_to_arabic(d["height"]))

        # Dates
        for f in ["dob", "issue_date", "exp_date"]:
            if d.get(f):
                d[f] = normalize_date(d[f])

        # Location fields → list
        for f in ["pob", "addr"]:
            if isinstance(d.get(f), str) and d[f]:
                parts = re.split(r"[,،]|\s{2,}", d[f].strip())
                d[f] = [p.strip() for p in parts if p.strip()]

        # MRZ: uppercase, no spaces
        for f in ["mrz1", "mrz2", "mrz3"]:
            if d.get(f):
                d[f] = d[f].replace(" ", "").upper()

        return d


# ── CLI entry point ───────────────────────────────────────────
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m src.inference path/to/id_card.jpg")
        sys.exit(1)

    ocr    = IDCardOCR()
    result = ocr.predict(sys.argv[1])

    print("\n" + "=" * 60)
    print("EXTRACTION RESULT")
    print("=" * 60)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("=" * 60)
    print(f"Confidence: {result['confidence']}%")
    print(f"Needs review: {result['needs_review']}")
