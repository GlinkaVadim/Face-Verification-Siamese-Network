"""
Dataset and data loading utilities for Face Verification.

Key improvements vs. baseline:
  - Albumentations augmentation pipeline (train / val-test transforms)
  - Handles grayscale images automatically (convert to RGB)
  - Works with the Kaggle face-identification CSV format
"""

import os
import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

import albumentations as A
from albumentations.pytorch import ToTensorV2


# ─────────────────────────────── transforms ───────────────────────────────────

def get_transforms(mode: str = "train", img_size: int = 224) -> A.Compose:
    """
    Train transforms include aggressive augmentation to improve generalisation.
    Val/test transforms are deterministic (resize + normalize only).
    """
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    if mode == "train":
        return A.Compose([
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=0.3, contrast=0.3,
                          saturation=0.2, hue=0.1, p=0.7),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1,
                               rotate_limit=15, border_mode=0, p=0.5),
            A.GaussNoise(p=0.2),
            A.OneOf([
                A.MotionBlur(blur_limit=3, p=1.0),
                A.MedianBlur(blur_limit=3, p=1.0),
                A.GaussianBlur(blur_limit=3, p=1.0),
            ], p=0.2),
            A.RandomBrightnessContrast(p=0.3),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])


# ─────────────────────────────── dataset class ────────────────────────────────

class FaceVerificationDataset(Dataset):
    """
    Loads pairs of face images from a CSV with columns:
        image_1, image_2, target  (target: 1=same person, 0=different)
    """

    def __init__(self, df: pd.DataFrame, data_path: str, transform=None):
        self.df        = df.reset_index(drop=True)
        self.data_path = data_path
        self.transform = transform

    # ── helpers ───────────────────────────────────────────────────────────────

    def _resolve_path(self, rel_path: str) -> str:
        """Strip 'faces/' prefix if present, then join with data_path."""
        if rel_path.startswith("faces/"):
            rel_path = rel_path[len("faces/"):]
        return os.path.join(self.data_path, rel_path)

    def _load_image(self, path: str) -> np.ndarray:
        img = Image.open(path).convert("RGB")
        return np.array(img)

    # ── standard interface ────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]

        img1 = self._load_image(self._resolve_path(row["image_1"]))
        img2 = self._load_image(self._resolve_path(row["image_2"]))
        label = float(row["target"])

        if self.transform:
            img1 = self.transform(image=img1)["image"]
            img2 = self.transform(image=img2)["image"]

        return img1, img2, torch.tensor(label, dtype=torch.float32)


# ─────────────────────────────── data loaders ─────────────────────────────────

def build_dataloaders(
    df: pd.DataFrame,
    data_path: str,
    img_size: int = 224,
    test_size: float = 0.20,
    val_size: float = 0.10,
    batch_size: int = 32,
    num_workers: int = 0,
    random_seed: int = 42,
):
    """
    Splits df into train / val / test and returns three DataLoaders.

    Returns
    -------
    train_loader, val_loader, test_loader, (df_train, df_val, df_test)
    """
    df_train_full, df_test = train_test_split(
        df, test_size=test_size, stratify=df["target"], random_state=random_seed
    )
    df_train, df_val = train_test_split(
        df_train_full,
        test_size=val_size / (1 - test_size),
        stratify=df_train_full["target"],
        random_state=random_seed,
    )

    train_ds = FaceVerificationDataset(df_train, data_path, get_transforms("train", img_size))
    val_ds   = FaceVerificationDataset(df_val,   data_path, get_transforms("val",   img_size))
    test_ds  = FaceVerificationDataset(df_test,  data_path, get_transforms("test",  img_size))

    loader_kwargs = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)

    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kwargs)

    print(f"Train: {len(df_train):>5} pairs | "
          f"Val: {len(df_val):>5} pairs | "
          f"Test: {len(df_test):>5} pairs")

    return train_loader, val_loader, test_loader, (df_train, df_val, df_test)
