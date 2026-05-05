# Leukemia Cell Detection and Classification

A two-stage deep learning pipeline for white blood cell (WBC) analysis in peripheral blood smear images.

| Stage | Task | Directory |
|-------|------|-----------|
| 1 — Detect | Locate WBCs in full slide images (binary: `white_cell` / `other`) | `stage1_detect/` |
| 2 — Classify | Classify the 8 WBC subtypes from cropped cell images | `stage2_classify/` |

**Classification classes (Stage 2):**
lymphocyte · neutrophil · basophil · eosinophil · lymphoblast · monocyte · myeloblast\_AML · myeloblast\_APL

---

## Installation

```bash
pip install -r requirements.txt
```

For Stage 1 detection, install the model backend you intend to use:

```bash
# YOLO11m
pip install ultralytics

# DEIM
git clone https://github.com/ShihuaHuang95/DEIM && pip install -e DEIM
```

---

## Stage 1 — Detection

### Data format

Prepare a CSV with one row per bounding box in the **full, uncropped** slide image:

```
image_path, x1, y1, x2, y2, class_name
/data/slide_001.jpg, 120, 340, 280, 490, lymphocyte
/data/slide_001.jpg, 500, 60,  650, 210, other
```

`class_name` accepts any of the 8 WBC subtype names (automatically mapped to `white_cell`) or `other`.

### Train

```bash
cd stage1_detect
python train.py                   # uses config.yaml
python train.py --config my.yaml
```

Edit `config.yaml` to switch models:

```yaml
model:
  name: yolo11m   # or 'deim'
```

Prepared datasets are written to `data.work_dir` (`./detector_data` by default) in YOLO format for YOLO11m or COCO JSON for DEIM. Checkpoints are saved under `saved/<experiment_name>/`.

---

## Stage 2 — Classification

### Data format

A CSV with one row per cropped cell image (100 px padding around the cell):

```
crop_filename, class_id, class_name, original_image
/data/crops/cell_001.png, 0, lymphocyte, /data/slide_001.jpg
```

### Train

```bash
cd stage2_classify
python train.py     # uses config.yaml
```

### Evaluate

Set `evaluation.weights` in `stage2_classify/config.yaml` to the checkpoint path, then:

```bash
cd stage2_classify
python test.py
```

Outputs a classification report to stdout and a confusion matrix PNG to `results/`.

---

## Configuration

| File | Controls |
|------|----------|
| `stage1_detect/config.yaml` | Stage 1 model (`yolo11m` / `deim`), training hyperparameters, data paths |
| `stage2_classify/config.yaml` | Stage 2 model, training hyperparameters, augmentation, evaluation |

### Stage 2 model options

```yaml
model:
  name: dinobloom   # 'dinobloom' (default) or 'resnet50'
  variant: b        # DinoBloom only — 's' | 'b' | 'l' | 'g'
  freeze_backbone: false   # true = linear probe
```

**DinoBloom** uses a DINOv2 backbone pretrained on histopathology images ([MarrLab/DinoBloom](https://huggingface.co/MarrLab/DinoBloom)) with a linear classification head. Weights are downloaded automatically from HuggingFace on first run.

**ResNet50** uses ImageNet-pretrained weights with a replaced FC head.

### Augmentation

All augmentation is disabled by default. Enable per-flag in `stage2_classify/config.yaml`:

```yaml
augmentation:
  horizontal_flip: true
  vertical_flip: true
  rotation: true
  rotation_degrees: 180
  color_jitter: true
  blur: true
  zoom_out: true
  grayscale: true
```

---

## Project structure

```
stage1_detect/
├── train.py          # Detection training (YOLO11m or DEIM)
└── config.yaml       # Stage 1 config

stage2_classify/
├── train.py          # Classification training
├── test.py           # Evaluation — classification report + confusion matrix
├── model.py          # DinobloomLeukemia, ResNet50Leukemia
├── dataset.py        # LeukemiaDataset (PyTorch Dataset)
├── config.py         # YAML → SimpleNamespace loader
├── logger.py         # TensorBoard writer + checkpoint saver
├── config.yaml       # Stage 2 config
└── classes.txt       # Class label names (one per line, matches class_id)

requirements.txt
```
