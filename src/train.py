"""
src/train.py — Fine-tune TrOCR on Cambodian ID card crops (CPU-compatible).

Usage:
    python -m src.train

What this does:
    1. Downloads microsoft/trocr-base-printed (~400 MB, one time)
    2. Loads your augmented crops from data/augmented/manifest.json
    3. Fine-tunes the model for N epochs on CPU
    4. Saves best checkpoint to models/khmer-id-ocr/

Training time estimate (CPU, 200 source images → ~18,000 crops):
    ~4-8 hours for 30 epochs (run overnight)
    Use --epochs 5 for a quick smoke test (~1 hour)

Tips:
    - Run with --smoke to train on 100 samples only (5 min test)
    - Training can be interrupted and resumed via --resume
"""

import argparse
import json
import os
import time
import yaml
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    get_linear_schedule_with_warmup,
)

from .dataset import IDCardDataset, collate_fn

# ── Load config ───────────────────────────────────────────────
with open("config.yaml") as f:
    CFG = yaml.safe_load(f)

MANIFEST     = Path(CFG["data"]["augmented_dir"]) / "manifest.json"
OUTPUT_DIR   = Path(CFG["models"]["output_dir"])
CKPT_DIR     = Path(CFG["models"]["checkpoint_dir"])
BASE_MODEL   = CFG["models"]["base_model"]
TRAIN_CFG    = CFG["training"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def cer(pred: str, gt: str) -> float:
    """Character Error Rate — lower is better. 0.0 = perfect."""
    if not gt:
        return 0.0
    import editdistance
    return editdistance.eval(pred, gt) / max(len(gt), 1)


def evaluate(model, processor, loader, device, max_batches=50):
    """Run validation and return avg CER."""
    model.eval()
    total_cer = 0.0
    count = 0

    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            pixel_values = batch["pixel_values"].to(device)
            generated = model.generate(
                pixel_values,
                num_beams=2,         # fast eval
                max_new_tokens=CFG["inference"]["max_new_tokens"],
            )
            preds = processor.batch_decode(generated, skip_special_tokens=True)
            gts   = batch["label_text"]
            for p, g in zip(preds, gts):
                total_cer += cer(p.strip(), g.strip())
                count += 1

    model.train()
    return total_cer / max(count, 1)


def train(args):
    device = torch.device("cpu")
    print(f"Device: CPU  (AMD GPU not used — ROCm not available on most systems)")
    print(f"Base model: {BASE_MODEL}")

    # ── Load processor + model ────────────────────────────────
    print("\nLoading model (downloads ~400 MB on first run)...")
    processor = TrOCRProcessor.from_pretrained(BASE_MODEL)
    model     = VisionEncoderDecoderModel.from_pretrained(BASE_MODEL)

    # Configure decoder tokens
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id           = processor.tokenizer.pad_token_id
    model.config.vocab_size             = model.config.decoder.vocab_size
    model.to(device)

    # ── Datasets ──────────────────────────────────────────────
    manifest = str(MANIFEST)
    tr_cfg   = TRAIN_CFG

    if args.smoke:
        print("SMOKE TEST — using 100 samples only")

    train_ds = IDCardDataset(manifest, processor,
                             max_target_length=tr_cfg["max_target_length"],
                             split="train")
    val_ds   = IDCardDataset(manifest, processor,
                             max_target_length=tr_cfg["max_target_length"],
                             split="val")

    if args.smoke:
        from torch.utils.data import Subset
        train_ds = Subset(train_ds, range(min(100, len(train_ds))))
        val_ds   = Subset(val_ds,   range(min(20,  len(val_ds))))

    print(f"Train: {len(train_ds)} samples  |  Val: {len(val_ds)} samples")

    train_loader = DataLoader(
        train_ds,
        batch_size=tr_cfg["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=tr_cfg["dataloader_workers"],
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=tr_cfg["batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=1,
    )

    # ── Optimizer + scheduler ─────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tr_cfg["learning_rate"],
        weight_decay=tr_cfg["weight_decay"],
    )
    epochs      = 3 if args.smoke else tr_cfg["epochs"]
    total_steps = len(train_loader) * epochs
    scheduler   = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=tr_cfg["warmup_steps"],
        num_training_steps=total_steps,
    )

    # ── Resume from checkpoint ────────────────────────────────
    start_epoch = 0
    best_cer    = float("inf")
    history     = {"train_loss": [], "val_cer": []}

    if args.resume:
        ckpts = sorted(CKPT_DIR.glob("epoch_*.pt"))
        if ckpts:
            ckpt = torch.load(ckpts[-1], map_location="cpu")
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            start_epoch = ckpt["epoch"] + 1
            best_cer    = ckpt.get("best_cer", best_cer)
            history     = ckpt.get("history", history)
            print(f"Resumed from epoch {start_epoch}")

    # ── Training loop ─────────────────────────────────────────
    print(f"\nStarting training: {epochs} epochs, batch_size={tr_cfg['batch_size']}")
    print("(Training on CPU — expect 4–8 hours for full run. Ctrl+C saves safely.)\n")

    model.train()
    try:
        for epoch in range(start_epoch, epochs):
            epoch_loss = 0.0
            n_batches  = 0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=True)

            for batch in pbar:
                pixel_values = batch["pixel_values"].to(device)
                labels       = batch["labels"].to(device)

                outputs = model(pixel_values=pixel_values, labels=labels)
                loss    = outputs.loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                epoch_loss += loss.item()
                n_batches  += 1
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            avg_loss = epoch_loss / max(n_batches, 1)
            val_cer  = evaluate(model, processor, val_loader, device)

            history["train_loss"].append(avg_loss)
            history["val_cer"].append(val_cer)

            print(f"  Epoch {epoch+1}: loss={avg_loss:.4f}  val_CER={val_cer:.4f}")

            # Save checkpoint every epoch
            ckpt_path = CKPT_DIR / f"epoch_{epoch+1:03d}.pt"
            torch.save({
                "epoch":     epoch,
                "model":     model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_cer":  best_cer,
                "history":   history,
            }, ckpt_path)

            # Save best model
            if val_cer < best_cer:
                best_cer = val_cer
                model.save_pretrained(str(OUTPUT_DIR))
                processor.save_pretrained(str(OUTPUT_DIR))
                print(f"  ★ New best CER={best_cer:.4f} — saved to {OUTPUT_DIR}")

    except KeyboardInterrupt:
        print("\nInterrupted — saving current state...")
        model.save_pretrained(str(OUTPUT_DIR / "interrupted"))
        processor.save_pretrained(str(OUTPUT_DIR / "interrupted"))

    # ── Plot training curves ───────────────────────────────────
    if len(history["train_loss"]) > 1:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(history["train_loss"], label="Train loss")
        ax1.set_title("Training loss")
        ax1.set_xlabel("Epoch")
        ax1.legend()

        ax2.plot(history["val_cer"], label="Val CER", color="orange")
        ax2.set_title("Validation CER (lower = better)")
        ax2.set_xlabel("Epoch")
        ax2.legend()

        plt.tight_layout()
        plot_path = OUTPUT_DIR / "training_curves.png"
        plt.savefig(str(plot_path))
        print(f"\nTraining curves saved → {plot_path}")

    print(f"\n✓ Training complete! Best val CER: {best_cer:.4f}")
    print(f"  Model saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",  action="store_true", help="Quick test with 100 samples")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    args = parser.parse_args()
    train(args)
