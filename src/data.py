"""Datasets, transforms and class-imbalance helpers for both image sets."""
import os

import albumentations as A
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

MOLES_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
FACES_CLASSES = ["Surprise", "Fear", "Disgust", "Happiness", "Sadness", "Anger", "Neutral"]
NUM_CLASSES = 7

# Per-channel RGB statistics computed on each training set.
STATS = {
    "moles": ([0.7646, 0.5464, 0.5712], [0.1410, 0.1532, 0.1706]),
    "faces": ([0.5752, 0.4497, 0.4013], [0.2653, 0.2423, 0.2407]),
}
IMAGENET_STATS = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

# Input resolution per model family.
SIZE = {"mlp": 64, "cnn": 96, "resnet18": 224}


def load_split(dataset, split, root="data"):
    """Return a DataFrame with columns [path, label], label an int in 0..6.

    split is "train" or "val".
    """
    if dataset == "moles":
        name = "train" if split == "train" else "test"
        df = pd.read_csv(os.path.join(root, "moles", f"{name}.csv"))
        df["path"] = df["imagine"].map(lambda f: os.path.join(root, "moles", name, f))
        df["label"] = df["diagnostic"].map(MOLES_CLASSES.index)
    else:
        df = pd.read_csv(os.path.join(root, "faces", f"{split}.csv"))
        df["path"] = df["path"].map(lambda p: os.path.join(root, "faces", p))
        df["label"] = df["label"].astype(int) - 1  # CSV labels are 1..7
    return df[["path", "label"]].reset_index(drop=True)


class ImageCSVDataset(Dataset):
    def __init__(self, df, transform):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = np.array(Image.open(row["path"]).convert("RGB"))
        return self.transform(image=img)["image"], int(row["label"])

    def labels(self):
        return self.df["label"].to_numpy()


def _augmentations(model, dataset, size):
    """Training-time augmentations: lesions have no natural orientation, faces do."""
    if model == "mlp":
        return []
    if model == "resnet18":  # milder: the pretrained backbone is already robust
        if dataset == "moles":
            return [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.Rotate(limit=180, p=0.7),
                    A.RandomResizedCrop(size=(size, size), scale=(0.8, 1.0), p=0.5),
                    A.HueSaturationValue(10, 15, 10, p=0.3)]
        return [A.HorizontalFlip(p=0.5), A.Rotate(limit=15, p=0.5),
                A.RandomResizedCrop(size=(size, size), scale=(0.85, 1.0), p=0.4),
                A.RandomBrightnessContrast(0.2, 0.2, p=0.4)]
    # cnn: geometric + colour augmentations
    if dataset == "moles":
        return [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.Rotate(limit=180, p=0.7),
                A.RandomResizedCrop(size=(size, size), scale=(0.8, 1.0), p=0.5),
                A.CLAHE(clip_limit=2.0, tile_grid_size=(4, 4), p=0.4),
                A.HueSaturationValue(10, 15, 10, p=0.4),  # subtle: colour is diagnostic
                A.GaussianBlur(blur_limit=(3, 5), p=0.3),
                A.CoarseDropout(max_holes=4, max_height=12, max_width=12, p=0.3)]
    return [A.HorizontalFlip(p=0.5), A.Rotate(limit=15, p=0.5),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=0, p=0.4),
            A.RandomResizedCrop(size=(size, size), scale=(0.85, 1.0), p=0.4),
            A.RandomBrightnessContrast(0.3, 0.3, p=0.5),
            A.GaussNoise(var_limit=(10, 50), p=0.3),
            A.CoarseDropout(max_holes=3, max_height=20, max_width=20, p=0.3)]


def make_transform(model, dataset, train):
    size = SIZE[model]
    mean, std = IMAGENET_STATS if model == "resnet18" else STATS[dataset]
    aug = _augmentations(model, dataset, size) if train else []
    return A.Compose([A.Resize(size, size), *aug, A.Normalize(mean=mean, std=std), ToTensorV2()])


def make_loaders(model, dataset, root, batch_size, use_sampler, num_workers=2):
    train_ds = ImageCSVDataset(load_split(dataset, "train", root), make_transform(model, dataset, True))
    val_ds = ImageCSVDataset(load_split(dataset, "val", root), make_transform(model, dataset, False))
    sampler = make_weighted_sampler(train_ds.labels()) if use_sampler else None
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, shuffle=sampler is None,
                              num_workers=num_workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_ds, train_loader, val_loader


def make_weighted_sampler(labels):
    """Oversample rare classes: each sample weighted by 1 / its class frequency."""
    weights = (1.0 / np.bincount(labels, minlength=NUM_CLASSES))[labels]
    return WeightedRandomSampler(torch.from_numpy(weights).double(), len(weights), replacement=True)


def make_weighted_criterion(labels, device):
    """Cross-entropy with class weights N / (K * count_k)."""
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    weights = torch.tensor(counts.sum() / (NUM_CLASSES * counts), dtype=torch.float, device=device)
    return nn.CrossEntropyLoss(weight=weights)
