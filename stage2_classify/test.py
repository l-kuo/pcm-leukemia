import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from torchvision.transforms import v2
from torch.utils.data import DataLoader

from config import load_config
from model import build_model
from dataset import LeukemiaDataset


def get_val_transform(cfg):
    size = cfg.augmentation.image_size
    norm = v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return v2.Compose([v2.Resize((size, size), antialias=True), norm])


def load_data(cfg):
    ev = cfg.evaluation
    tr = cfg.training
    test_df = pd.read_csv(ev.test_csv)
    ds = LeukemiaDataset(test_df, transform=get_val_transform(cfg))
    return DataLoader(
        ds, batch_size=tr.batch_size, shuffle=False,
        num_workers=tr.num_workers, pin_memory=tr.pin_memory,
    )


def load_model_for_eval(cfg):
    cfg.model.weights = cfg.evaluation.weights  # use eval checkpoint
    return build_model(cfg).to(cfg.device)


def run_inference(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for data in tqdm(loader, desc="Inference"):
            images = data["images"].to(device)
            labels = data["labels"].to(device)
            out = model(images)
            outputs = out[1] if isinstance(out, tuple) else out
            preds = outputs.argmax(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return np.array(all_labels), np.array(all_preds)


def evaluate(y_true, y_pred, class_names, save_path):
    unique_true = np.unique(y_true)
    unique_all = np.unique(np.concatenate([y_true, y_pred]))
    acc = accuracy_score(y_true, y_pred)

    report_dict = classification_report(
        y_true, y_pred, labels=unique_true, output_dict=True, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=unique_all)
    fp_per_class = cm.sum(axis=0) - np.diag(cm)
    fp_dict = dict(zip(unique_all, fp_per_class))

    df = pd.DataFrame(report_dict).transpose()
    if "accuracy" in df.index:
        df = df.drop("accuracy")

    def get_fp(idx):
        if idx in fp_dict:
            return fp_dict[idx]
        try:
            return fp_dict.get(int(idx), 0)
        except ValueError:
            return 0

    meta_rows = ["macro avg", "weighted avg"]
    df["False Positives"] = df.index.map(lambda x: get_fp(x) if x not in meta_rows else "-")

    for label in unique_all:
        s = str(label)
        if s not in df.index:
            df.loc[s] = {"precision": 0.0, "recall": 0.0, "f1-score": 0.0,
                         "support": 0, "False Positives": fp_dict[label]}

    class_idx = [i for i in df.index if i not in meta_rows]

    def sort_key(x):
        try:
            return (0, int(x))
        except ValueError:
            return (1, str(x))

    class_idx.sort(key=sort_key)

    if class_names:
        name_map = {}
        for idx in class_idx:
            try:
                i = int(idx)
                name_map[idx] = class_names[i] if 0 <= i < len(class_names) else idx
            except ValueError:
                name_map[idx] = idx
        df = df.rename(index=name_map)
        class_idx = [name_map.get(x, x) for x in class_idx]

    df = df.reindex(class_idx + meta_rows).fillna(0)
    df_display = df.copy()

    for col in ["precision", "recall", "f1-score"]:
        df_display[col] = df_display[col].apply(
            lambda x: f"{x:.4f}" if isinstance(x, (int, float)) else x
        )
    for col in ["support", "False Positives"]:
        df_display[col] = df_display[col].apply(
            lambda x: str(int(x)) if isinstance(x, (int, float)) and x != "-" else x
        )

    acc_row = pd.DataFrame({
        "precision": [""], "recall": [""],
        "f1-score": [f"{acc:.4f}"], "support": [str(len(y_true))],
        "False Positives": ["-"],
    }, index=["accuracy"])
    spacer = pd.DataFrame({col: [""] for col in df.columns}, index=[""])

    df_final = pd.concat([df_display.iloc[:-2], spacer, acc_row, df_display.iloc[-2:]])
    print("\n--- Classification Report ---")
    print(df_final.to_string())

    # Confusion matrix plot
    if class_names and all(isinstance(x, (int, np.integer)) for x in unique_all):
        try:
            plot_labels = [class_names[i] for i in unique_all]
        except IndexError:
            plot_labels = [str(x) for x in unique_all]
    else:
        plot_labels = [str(x) for x in unique_all]

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(
        cm.T, annot=True, fmt="d", cmap="Blues",
        xticklabels=plot_labels, yticklabels=plot_labels,
        cbar=True, ax=ax, linewidths=0, annot_kws={"size": 10},
    )
    ax.set_xlabel("True Labels", fontsize=12, labelpad=10)
    ax.set_ylabel("Predicted Labels", fontsize=12, labelpad=10)
    plt.title("Confusion Matrix", fontsize=14, pad=20)
    plt.xticks(rotation=90, fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nConfusion matrix saved → {save_path}")

    return df_final


def main():
    cfg = load_config("config.yaml")
    ev = cfg.evaluation

    if not ev.weights:
        raise ValueError("Set evaluation.weights in config.yaml to the checkpoint path.")

    print(f"Device: {cfg.device}")

    loader = load_data(cfg)
    print(f"Test samples: {len(loader.dataset)}")

    model = load_model_for_eval(cfg)

    y_true, y_pred = run_inference(model, loader, cfg.device)

    with open(ev.classes_file) as f:
        class_names = [line.strip() for line in f]

    save_path = os.path.join(
        ev.output_dir,
        f"{cfg.model.name}_{cfg.training.dataset_name}_confusion_matrix.png",
    )
    evaluate(y_true, y_pred, class_names, save_path)
    print("Done.")


if __name__ == "__main__":
    main()
