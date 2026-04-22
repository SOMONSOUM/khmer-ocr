# Khmer ID OCR — Local Fine-tuned Model

100% free, 100% local. No API keys, no internet required after setup.
Fine-tunes Microsoft TrOCR on your own labeled ID card images.

**Hardware:** Works on CPU (AMD Radeon HD 7000 series or any CPU).
**Accuracy target:** 90–95% after training on 200+ images.

---

## How it works

```
Your 200+ photos  →  Label with tool  →  Augment to ~18,000 crops
     ↓
Fine-tune TrOCR (runs on CPU overnight)
     ↓
Trained local model  →  FastAPI server  →  JSON output
```

The model learns to read each field region separately. Every field (NID, name, DOB...)
gets its own crop, which the model reads independently. MRZ lines are cross-validated
using check digit math (no model needed for that part).

---

## Project structure

```
khmer-ocr/
├── config.yaml              ← All settings: paths, regions, hyperparameters
├── requirements.txt
├── data/
│   ├── raw/                 ← Put your 200+ ID card photos here
│   ├── labeled/             ← JSON label files (one per image, auto-generated)
│   └── augmented/           ← Auto-generated crops + manifest.json
├── models/
│   ├── khmer-id-ocr/        ← Trained model saved here
│   └── checkpoints/         ← Per-epoch checkpoints for resume
├── src/
│   ├── augment.py           ← Step 2: crop + augment labeled images
│   ├── train.py             ← Step 3: fine-tune TrOCR
│   ├── evaluate.py          ← Step 4: measure accuracy
│   ├── inference.py         ← Run the model on new cards
│   ├── server.py            ← FastAPI HTTP server
│   ├── mrz.py               ← MRZ parser + check digit math
│   └── utils.py             ← Khmer digits, date normalization
├── tools/
│   └── labeler.py           ← Step 1: label your images
└── tests/
    └── test_core.py         ← pytest unit tests
```

---

## Step-by-step setup

### 1. Install dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

pip install -r requirements.txt

# Install Tesseract (for MRZ fallback)
# Windows: download from https://github.com/UB-Mannheim/tesseract/wiki
# Then add to PATH
```

### 2. Put your photos in data/raw/

```
data/raw/
  card_001.jpg
  card_002.jpg
  ...
  card_250.jpg
```

Name them anything — JPG, PNG, or WEBP all work.

### 3. Label your images

```bash
python tools/labeler.py
```

This opens each image, shows colored region overlays, and lets you type the
correct text for each field. Press `L` to label all fields, `S` to save, `N`
for next image.

**Tips for good labels:**
- Copy Khmer text exactly as it appears on the card
- For `pob` and `addr`: enter as comma-separated list, e.g.:
  `ភូមិ២, សង្កាត់ផ្សារថ្មី, ខណ្ឌដូនពេញ, រាជធានីភ្នំពេញ`
- MRZ lines: type exactly what you see, uppercase

You don't need to label every image completely — partially labeled images
still contribute. Aim to have every field labeled in at least 50 images.

### 4. Build the training dataset

```bash
python -m src.augment
```

Takes ~10 minutes. Crops each field region from every labeled image and
generates 8 augmented versions per crop (rotation, brightness, blur, noise).

200 images × 14 fields × 9 copies = **~25,000 training samples**

### 5. Train the model

```bash
# Quick smoke test first (~5 minutes, checks everything works)
python -m src.train --smoke

# Full training (run overnight — 6-10 hours on CPU)
python -m src.train
```

Training can be interrupted with Ctrl+C and resumed:
```bash
python -m src.train --resume
```

Best model checkpoint is automatically saved to `models/khmer-id-ocr/` whenever
validation CER improves.

### 6. Evaluate accuracy

```bash
python -m src.evaluate
```

Example output:
```
Field            CER     Exact%  Samples
──────────────────────────────────────────
  nid          0.0021    98.2%      162
  name_kh      0.0180    91.4%      162
  name_en      0.0042    97.1%      162
  dob          0.0011    99.3%      162
  mrz1         0.0005    99.8%      162
  ...
  OVERALL      0.0082    95.3%
```

### 7. Run a prediction

```bash
# Command line
python -m src.inference data/raw/card_001.jpg

# Start the API server
python -m src.server
# → http://localhost:8000
# → http://localhost:8000/docs  (interactive API docs)
```

### 8. Test via API

```bash
curl -X POST http://localhost:8000/api/ocr \
  -F "file=@data/raw/card_001.jpg" | python -m json.tool
```

---

## Improving accuracy

| Problem | Fix |
|---|---|
| Low accuracy on a specific field | Add more labeled examples of that field |
| Khmer text garbled | The base model (trocr-base-printed) was trained on printed text. This is expected to improve with your fine-tuning data. |
| Date fields wrong | Check your label format: must be DD.MM.YYYY |
| Training too slow | Lower `batch_size` to 2 in config.yaml, or reduce `epochs` |
| Out of memory | Set `dataloader_workers: 0` in config.yaml |
| Card corners not detected | Adjust `regions` in config.yaml to match your card layout |

## Adjusting field regions

If your card's field positions don't match the defaults, edit `config.yaml`:

```yaml
regions:
  nid: [0.55, 0.00, 0.45, 0.12]
  #     ^^^   ^^^   ^^^   ^^^
  #      x     y    w     h    (all as fraction of card size, 0.0–1.0)
```

Use `tools/labeler.py` to see the overlay and adjust until the colored boxes
exactly cover each field.

## Run tests

```bash
pip install pytest editdistance
pytest tests/ -v
```

---

## Model details

- **Base model:** `microsoft/trocr-base-printed` (~400 MB, downloads once)
- **Architecture:** Vision Transformer encoder + GPT-2 decoder
- **Training:** Full fine-tuning on CPU with AdamW + linear warmup
- **No GPU required:** AMD Radeon HD 7000 series is not supported by PyTorch —
  CPU training is the correct approach for this hardware
