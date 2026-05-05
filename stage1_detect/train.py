"""
Step 1 — Binary cell detector training.

Trains a detector to locate white blood cells in full slide images.
    Class 0: white_cell  (all 8 WBC subtypes collapse here)
    Class 1: other

Supported models (set model.name in config.yaml):
    yolo11m — Ultralytics YOLO 11m  (pip install ultralytics)
    deim    — DEIM / RT-DETR         (git clone https://github.com/ShihuaHuang95/DEIM
                                      && pip install -e DEIM)

Required input CSV columns:
    image_path, x1, y1, x2, y2, class_name
    - image_path : full (uncropped) slide image
    - x1,y1,x2,y2: absolute pixel bounding box
    - class_name : any WBC type name or 'other'

Usage:
    python train.py                      # uses config.yaml
    python train.py --config my.yaml
"""

import argparse
import json
import shutil
import yaml as pyyaml
import pandas as pd
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split
from types import SimpleNamespace
import torch


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CLASSES = ["white_cell", "other"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

# All WBC subtype names that map to class 0
WBC_NAMES = {
    "white_cell", "lymphocyte", "neutrophil", "basophil", "eosinophil",
    "lymphoblast", "monocyte", "myeloblast_aml", "myeloblast_apl",
}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def _to_ns(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in obj.items()})
    return obj


def load_config(path="config.yaml"):
    with open(path) as f:
        raw = pyyaml.safe_load(f)
    cfg = _to_ns(raw)
    cfg.device = "0" if torch.cuda.is_available() else "cpu"
    return cfg


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _binary_class(name: str) -> str:
    return "white_cell" if name.lower() in WBC_NAMES else "other"


def _load_df(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["class_name"] = df["class_name"].apply(_binary_class)
    return df


def _split_by_image(cfg):
    """Split rows by unique image paths to prevent bbox-level data leakage."""
    det = cfg.data
    train_df = _load_df(det.train_csv)
    if det.test_csv:
        return train_df, _load_df(det.test_csv)
    imgs = train_df["image_path"].unique()
    tr_imgs, va_imgs = train_test_split(
        imgs, test_size=det.test_size, random_state=det.seed
    )
    return (
        train_df[train_df["image_path"].isin(tr_imgs)].reset_index(drop=True),
        train_df[train_df["image_path"].isin(va_imgs)].reset_index(drop=True),
    )


# ---------------------------------------------------------------------------
# YOLO format  (used by YOLO11m)
# ---------------------------------------------------------------------------

def _write_yolo_split(df: pd.DataFrame, out_dir: Path, split: str):
    img_dir = out_dir / "images" / split
    lbl_dir = out_dir / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    for img_path, group in df.groupby("image_path"):
        W, H = Image.open(img_path).size

        dst = img_dir / Path(img_path).name
        if not dst.exists():
            shutil.copy2(img_path, dst)

        lbl_file = lbl_dir / (Path(img_path).stem + ".txt")
        with open(lbl_file, "w") as f:
            for _, row in group.iterrows():
                cid = CLASS_TO_ID[row["class_name"]]
                cx = ((row["x1"] + row["x2"]) / 2) / W
                cy = ((row["y1"] + row["y2"]) / 2) / H
                bw = (row["x2"] - row["x1"]) / W
                bh = (row["y2"] - row["y1"]) / H
                f.write(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")


def prepare_yolo_data(cfg) -> str:
    """Convert detection CSV to YOLO format and return path to data.yaml."""
    out = Path(cfg.data.work_dir)
    train_df, val_df = _split_by_image(cfg)
    _write_yolo_split(train_df, out, "train")
    _write_yolo_split(val_df, out, "val")

    data_yaml = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 2,
        "names": CLASSES,
    }
    yaml_path = out / "data.yaml"
    with open(yaml_path, "w") as f:
        pyyaml.dump(data_yaml, f, default_flow_style=False)

    print(f"YOLO dataset written → {out}")
    return str(yaml_path)


# ---------------------------------------------------------------------------
# COCO format  (used by DEIM)
# ---------------------------------------------------------------------------

def _df_to_coco(df: pd.DataFrame, img_id_start: int = 0, ann_id_start: int = 0) -> dict:
    cats = [{"id": i, "name": n, "supercategory": "cell"} for i, n in enumerate(CLASSES)]
    images, anns = [], []
    img_id, ann_id = img_id_start, ann_id_start

    for img_path, group in df.groupby("image_path"):
        W, H = Image.open(img_path).size
        images.append({"id": img_id, "file_name": str(img_path), "width": W, "height": H})
        for _, row in group.iterrows():
            x1, y1 = int(row["x1"]), int(row["y1"])
            bw = int(row["x2"]) - x1
            bh = int(row["y2"]) - y1
            anns.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": CLASS_TO_ID[row["class_name"]],
                "bbox": [x1, y1, bw, bh],
                "area": bw * bh,
                "iscrowd": 0,
            })
            ann_id += 1
        img_id += 1

    return {"images": images, "annotations": anns, "categories": cats}


def prepare_coco_data(cfg) -> str:
    """Convert detection CSV to COCO JSON format and return dataset root path."""
    out = Path(cfg.data.work_dir)
    ann_dir = out / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df = _split_by_image(cfg)
    train_coco = _df_to_coco(train_df)
    val_coco = _df_to_coco(val_df, img_id_start=len(train_coco["images"]))

    for fname, coco in [
        ("instances_train.json", train_coco),
        ("instances_val.json", val_coco),
    ]:
        with open(ann_dir / fname, "w") as f:
            json.dump(coco, f)

    print(f"COCO dataset written → {out}")
    return str(out)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_yolo(cfg, data_yaml: str):
    from ultralytics import YOLO

    tr = cfg.training
    weights = "yolo11m.pt" if cfg.model.pretrained else "yolo11m.yaml"
    model = YOLO(weights)
    model.train(
        data=data_yaml,
        epochs=tr.epochs,
        batch=tr.batch_size,
        imgsz=tr.img_size,
        lr0=tr.lr,
        momentum=tr.momentum,
        weight_decay=tr.weight_decay,
        workers=tr.num_workers,
        project="saved",
        name=tr.experiment_name,
        exist_ok=True,
        seed=cfg.data.seed,
        device=cfg.device,
        verbose=True,
    )


def train_deim(cfg, data_dir: str):
    """
    Train DEIM using the official package.

    Install:
        git clone https://github.com/ShihuaHuang95/DEIM
        pip install -e DEIM

    The DEIM training config below follows the RT-DETR / DEIM YAML schema.
    If the DEIM version you installed uses different keys, adjust deim_cfg
    to match the schema in DEIM/configs/.
    """
    try:
        from deim.engine.core import YAMLConfig
        from deim.engine.solver import Solver
    except ImportError as exc:
        raise ImportError(
            "DEIM package not found.\n"
            "Install: git clone https://github.com/ShihuaHuang95/DEIM && pip install -e DEIM\n"
            f"Original error: {exc}"
        ) from exc

    tr = cfg.training
    out_dir = Path("saved") / tr.experiment_name
    out_dir.mkdir(parents=True, exist_ok=True)

    deim_cfg = {
        "task": "detection",
        "num_classes": 2,
        "output_dir": str(out_dir),
        "epoches": tr.epochs,
        "train_dataloader": {
            "type": "DataLoader",
            "dataset": {
                "type": "CocoDetection",
                "img_folder": data_dir,
                "ann_file": str(Path(data_dir) / "annotations/instances_train.json"),
            },
            "batch_size": tr.batch_size,
            "num_workers": tr.num_workers,
            "shuffle": True,
        },
        "val_dataloader": {
            "type": "DataLoader",
            "dataset": {
                "type": "CocoDetection",
                "img_folder": data_dir,
                "ann_file": str(Path(data_dir) / "annotations/instances_val.json"),
            },
            "batch_size": tr.batch_size,
            "num_workers": tr.num_workers,
            "shuffle": False,
        },
        "optimizer": {
            "type": "AdamW",
            "lr": tr.lr,
            "weight_decay": tr.weight_decay,
        },
    }

    cfg_path = Path(data_dir) / "deim_train.yml"
    with open(cfg_path, "w") as f:
        pyyaml.dump(deim_cfg, f, default_flow_style=False)

    yaml_cfg = YAMLConfig(str(cfg_path), resume="", use_amp=True, tuning=None)
    solver = Solver(yaml_cfg)
    solver.fit()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    name = cfg.model.name.lower()

    if name == "yolo11m":
        data_yaml = prepare_yolo_data(cfg)
        train_yolo(cfg, data_yaml)
    elif name == "deim":
        data_dir = prepare_coco_data(cfg)
        train_deim(cfg, data_dir)
    else:
        raise ValueError(f"Unknown model '{name}'. Choose 'yolo11m' or 'deim'.")


if __name__ == "__main__":
    main()
