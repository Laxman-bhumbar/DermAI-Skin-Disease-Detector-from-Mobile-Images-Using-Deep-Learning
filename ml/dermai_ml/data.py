"""PyTorch dataset over the manifest produced by prepare_dataset.py."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from .preprocessing import PreprocessConfig, load_image_rgb, normalize, pil_basic_prep, resize_square


class ManifestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root: Path, cfg: PreprocessConfig, train: bool, use_cache: bool = True):
        self.df = df.reset_index(drop=True)
        self.root, self.cfg, self.train = Path(root), cfg, train
        self.col = "train_path" if use_cache and "train_path" in self.df.columns else "image_path"
        if train:
            from torchvision import transforms as T
            self.aug = T.Compose([
                T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                T.RandomAffine(degrees=30, translate=(0.08, 0.08), scale=(0.85, 1.15)),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            ])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        rgb = load_image_rgb(self.root / row[self.col])
        rgb = pil_basic_prep(rgb, self.cfg)
        rgb = resize_square(rgb, self.cfg.img_size)  # identical to inference-time resize
        if self.train:
            from PIL import Image
            rgb = np.asarray(self.aug(Image.fromarray(rgb)))
        x = torch.from_numpy(normalize(rgb, self.cfg.mean, self.cfg.std))
        return x, int(row["label_idx"])


def make_weighted_sampler(labels: np.ndarray, n_classes: int) -> WeightedRandomSampler:
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    w = 1.0 / np.maximum(counts, 1.0)
    return WeightedRandomSampler(torch.tensor(w[labels], dtype=torch.double), num_samples=len(labels), replacement=True)
