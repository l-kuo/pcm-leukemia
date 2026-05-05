import torch
import pandas as pd
from torch.utils.data import Dataset
from torchvision.io import read_image


class LeukemiaDataset(Dataset):
    """
    Loads cropped leukemia cell images from a CSV file.

    Expected CSV columns (by position):
        0 — crop_filename : relative or absolute path to the image
        1 — class_id      : integer class label
    """

    def __init__(self, data, transform=None):
        if isinstance(data, str):
            self.df = pd.read_csv(data)
        elif isinstance(data, pd.DataFrame):
            self.df = data.reset_index(drop=True)
        else:
            raise ValueError(f"data must be a CSV path or DataFrame, got {type(data)}")

        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_path = self.df.iloc[idx, 0]
        label_val = self.df.iloc[idx, 1]

        img = read_image(img_path).float() / 255.0

        if self.transform:
            img = self.transform(img)

        return {"images": img, "labels": torch.tensor(label_val, dtype=torch.long)}
