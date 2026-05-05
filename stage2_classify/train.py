import time
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from torchvision.transforms import v2
from torch.utils.data import DataLoader

from config import load_config
from model import build_model
from dataset import LeukemiaDataset
from logger import Logger


def get_transforms(cfg, split="train"):
    aug = cfg.augmentation
    norm = v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    size = aug.image_size

    if split == "val":
        return v2.Compose([v2.Resize((size, size), antialias=True), norm])

    ops = []

    if aug.zoom_out:
        p = aug.zoom_out_params
        ops.append(v2.RandomZoomOut(side_range=p.side_range, fill=p.fill, p=p.p))

    ops.append(v2.Resize((size, size), antialias=True))

    if aug.horizontal_flip:
        ops.append(v2.RandomHorizontalFlip(p=0.5))
    if aug.vertical_flip:
        ops.append(v2.RandomVerticalFlip(p=0.5))
    if aug.rotation:
        ops.append(v2.RandomRotation(degrees=aug.rotation_degrees))
    if aug.affine:
        p = aug.affine_params
        ops.append(v2.RandomAffine(degrees=0, translate=p.translate, scale=p.scale))
    if aug.blur:
        p = aug.blur_params
        ops.append(v2.GaussianBlur(kernel_size=p.kernel_size, sigma=p.sigma))
    if aug.grayscale:
        ops.append(v2.RandomGrayscale(p=aug.grayscale_prob))
    if aug.color_jitter:
        p = aug.color_jitter_params
        ops.append(v2.ColorJitter(
            brightness=p.brightness, contrast=p.contrast,
            saturation=p.saturation, hue=p.hue,
        ))

    ops.append(norm)
    return v2.Compose(ops)


def load_data(cfg):
    tr = cfg.training
    full_df = pd.read_csv(tr.train_csv)

    train_df, val_df = train_test_split(
        full_df, test_size=tr.test_size, random_state=tr.seed, shuffle=True
    )

    if tr.test_csv:
        val_df = pd.read_csv(tr.test_csv)

    train_ds = LeukemiaDataset(train_df, transform=get_transforms(cfg, "train"))
    val_ds = LeukemiaDataset(val_df, transform=get_transforms(cfg, "val"))

    train_loader = DataLoader(
        train_ds, batch_size=tr.batch_size, shuffle=True,
        num_workers=tr.num_workers, pin_memory=tr.pin_memory,
    )
    val_loader = DataLoader(
        val_ds, batch_size=tr.batch_size, shuffle=False,
        num_workers=tr.num_workers, pin_memory=tr.pin_memory,
    )
    return train_loader, val_loader


def train(cfg):
    model = build_model(cfg).to(cfg.device)
    train_loader, val_loader = load_data(cfg)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg.training.lr,
        momentum=cfg.training.momentum,
        weight_decay=cfg.training.weight_decay,
    )

    logger = Logger(cfg.training.experiment_name, cfg.training.dataset_name)
    best_vloss = float("inf")
    epoch_num = 0

    t0 = time.time()
    try:
        for epoch in range(cfg.training.epochs):
            epoch_num += 1
            print(f"\nEPOCH {epoch_num}:")
            t_ep = time.time()

            # --- Train ---
            model.train()
            run_loss, run_correct, n = 0.0, 0, 0
            for data in tqdm(train_loader, desc="Train"):
                inputs = data["images"].to(cfg.device)
                labels = data["labels"].to(cfg.device)

                optimizer.zero_grad()
                out = model(inputs)
                outputs = out[1] if isinstance(out, tuple) else out
                loss = loss_fn(outputs, labels)
                loss.backward()
                optimizer.step()

                run_loss += loss.item() * inputs.size(0)
                run_correct += (outputs.argmax(1) == labels).sum().item()
                n += labels.size(0)

            train_loss = run_loss / n
            train_acc = run_correct / n
            print(f"Train  loss={train_loss:.4f}  acc={train_acc:.4f}")

            # --- Validate ---
            model.eval()
            vrun_loss, vrun_correct, vn = 0.0, 0, 0
            with torch.no_grad():
                for data in tqdm(val_loader, desc="Val  "):
                    inputs = data["images"].to(cfg.device)
                    labels = data["labels"].to(cfg.device)
                    out = model(inputs)
                    outputs = out[1] if isinstance(out, tuple) else out
                    loss = loss_fn(outputs, labels)
                    vrun_loss += loss.item() * inputs.size(0)
                    vrun_correct += (outputs.argmax(1) == labels).sum().item()
                    vn += labels.size(0)

            val_loss = vrun_loss / vn
            val_acc = vrun_correct / vn
            print(f"Val    loss={val_loss:.4f}  acc={val_acc:.4f}")

            logger.loss_log(train_loss, val_loss, epoch_num)
            logger.acc_log(train_acc, val_acc, epoch_num)

            if val_loss < best_vloss:
                best_vloss = val_loss
                saved = logger.save_checkpoint(model, epoch_num)
                print(f"Checkpoint saved → {saved}")

            ep_sec = time.time() - t_ep
            print(f"Epoch time: {ep_sec // 60:.0f}m {ep_sec % 60:.0f}s")

    except Exception as e:
        print(f"Training stopped: {e}")
        raise
    finally:
        logger.close()

    total_sec = time.time() - t0
    print(f"\nTotal time: {total_sec // 60:.0f}m {total_sec % 60:.0f}s")


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    train(cfg)
