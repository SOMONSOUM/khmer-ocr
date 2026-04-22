"""
src/evaluate.py — Measure accuracy on the test split after training.

Usage:
    python -m src.evaluate

Outputs:
    - Per-field Character Error Rate (CER)
    - Overall accuracy (exact match %)
    - Confusion examples for worst-performing fields
"""

import json
import yaml
import torch
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from collections import defaultdict

from .dataset import IDCardDataset, collate_fn

with open("config.yaml") as f:
    CFG = yaml.safe_load(f)

MANIFEST   = Path(CFG["data"]["augmented_dir"]) / "manifest.json"
MODEL_DIR  = Path(CFG["models"]["output_dir"])
INF_CFG    = CFG["inference"]


def cer(pred: str, gt: str) -> float:
    if not gt:
        return 0.0
    try:
        import editdistance
        return editdistance.eval(pred, gt) / max(len(gt), 1)
    except ImportError:
        # Fallback without editdistance package
        return 0.0 if pred == gt else 1.0


def run_evaluation():
    print(f"Loading model from {MODEL_DIR}...")
    processor = TrOCRProcessor.from_pretrained(str(MODEL_DIR))
    model     = VisionEncoderDecoderModel.from_pretrained(str(MODEL_DIR))
    model.eval()
    device = torch.device("cpu")
    model.to(device)

    test_ds = IDCardDataset(
        str(MANIFEST), processor,
        max_target_length=CFG["training"]["max_target_length"],
        split="test",
    )
    print(f"Test samples: {len(test_ds)}")

    loader = DataLoader(
        test_ds, batch_size=4, shuffle=False,
        collate_fn=collate_fn, num_workers=1,
    )

    field_cer     = defaultdict(list)
    field_exact   = defaultdict(list)
    worst_examples = defaultdict(list)

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            pixel_values = batch["pixel_values"].to(device)
            generated = model.generate(
                pixel_values,
                num_beams=INF_CFG["num_beams"],
                max_new_tokens=INF_CFG["max_new_tokens"],
            )
            preds  = processor.batch_decode(generated, skip_special_tokens=True)
            gts    = batch["label_text"]
            fields = batch["field"]

            for pred, gt, field in zip(preds, gts, fields):
                pred = pred.strip()
                gt   = gt.strip()
                c    = cer(pred, gt)
                exact = (pred == gt)

                field_cer[field].append(c)
                field_exact[field].append(exact)

                if c > 0.2 and len(worst_examples[field]) < 3:
                    worst_examples[field].append({
                        "pred": pred, "gt": gt, "cer": round(c, 3)
                    })

    # Print report
    print("\n" + "=" * 60)
    print("EVALUATION REPORT")
    print("=" * 60)
    print(f"{'Field':<16} {'CER':>8} {'Exact%':>8} {'Samples':>8}")
    print("-" * 60)

    overall_cer   = []
    overall_exact = []

    for field in sorted(field_cer.keys()):
        cers   = field_cer[field]
        exacts = field_exact[field]
        avg_cer   = sum(cers) / len(cers)
        avg_exact = sum(exacts) / len(exacts) * 100
        overall_cer.extend(cers)
        overall_exact.extend(exacts)
        flag = " ← needs improvement" if avg_cer > 0.15 else ""
        print(f"  {field:<14} {avg_cer:>8.4f} {avg_exact:>7.1f}% {len(cers):>7}{flag}")

    print("-" * 60)
    total_cer   = sum(overall_cer)   / len(overall_cer)
    total_exact = sum(overall_exact) / len(overall_exact) * 100
    print(f"  {'OVERALL':<14} {total_cer:>8.4f} {total_exact:>7.1f}%")
    print("=" * 60)

    if worst_examples:
        print("\nWorst prediction examples:")
        for field, examples in worst_examples.items():
            if examples:
                print(f"\n  {field}:")
                for ex in examples:
                    print(f"    GT:   {ex['gt']}")
                    print(f"    Pred: {ex['pred']}  (CER={ex['cer']})")

    # Save report to JSON
    report = {
        "overall_cer":   round(total_cer, 4),
        "overall_exact": round(total_exact, 2),
        "per_field": {
            field: {
                "cer":   round(sum(cers)/len(cers), 4),
                "exact": round(sum(field_exact[field])/len(field_exact[field])*100, 2),
                "n":     len(cers),
            }
            for field, cers in field_cer.items()
        },
        "worst_examples": worst_examples,
    }
    report_path = MODEL_DIR / "eval_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nReport saved → {report_path}")


if __name__ == "__main__":
    run_evaluation()
