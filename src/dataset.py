"""
src/dataset.py — PyTorch Dataset for TrOCR fine-tuning on ID card crops.
"""

import json
import random
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset
from PIL import Image
from transformers import TrOCRProcessor


class IDCardDataset(Dataset):
    """
    Loads (image_crop, text_label) pairs from the augmented manifest.
    Optionally filtered to a specific field or split (train/val/test).
    """

    def __init__(
        self,
        manifest_path: str,
        processor: TrOCRProcessor,
        max_target_length: int = 128,
        split: Optional[str] = None,          # "train" | "val" | "test"
        train_ratio: float = 0.80,
        val_ratio:   float = 0.10,
        field_filter: Optional[str] = None,   # restrict to one field
        seed: int = 42,
    ):
        with open(manifest_path, encoding="utf-8") as f:
            all_items = json.load(f)

        # Optional field filter
        if field_filter:
            all_items = [x for x in all_items if x["field"] == field_filter]

        # Deterministic shuffle then split
        random.seed(seed)
        random.shuffle(all_items)

        n = len(all_items)
        n_train = int(n * train_ratio)
        n_val   = int(n * val_ratio)

        if split == "train":
            self.items = all_items[:n_train]
        elif split == "val":
            self.items = all_items[n_train : n_train + n_val]
        elif split == "test":
            self.items = all_items[n_train + n_val :]
        else:
            self.items = all_items

        self.processor         = processor
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        item = self.items[idx]

        # Load image
        img_path = item["image"]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            # Return a blank image if the file is corrupted
            image = Image.new("RGB", (384, 64), color=(255, 255, 255))

        label = item["label"]

        # TrOCR processor: image → pixel_values, text → input_ids
        pixel_values = self.processor(
            images=image, return_tensors="pt"
        ).pixel_values.squeeze(0)

        # Tokenize label
        with self.processor.as_target_processor():
            encoding = self.processor(
                text=label,
                max_length=self.max_target_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

        labels = encoding.input_ids.squeeze(0)

        # Replace padding token id with -100 so loss ignores it
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        return {
            "pixel_values": pixel_values,
            "labels":       labels,
            "field":        item["field"],
            "label_text":   label,
        }


def collate_fn(batch):
    """Custom collate — stacks tensors, keeps field/label_text as lists."""
    return {
        "pixel_values": torch.stack([x["pixel_values"] for x in batch]),
        "labels":       torch.stack([x["labels"]       for x in batch]),
        "field":        [x["field"]      for x in batch],
        "label_text":   [x["label_text"] for x in batch],
    }
