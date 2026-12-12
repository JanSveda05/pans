from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch.nn as nn

data_dir = Path("data/k49")

X_train_full = np.load(data_dir / "k49-train-imgs.npz")["arr_0"]
y_train_full = np.load(data_dir / "k49-train-labels.npz")["arr_0"]
X_test = np.load(data_dir / "k49-test-imgs.npz")["arr_0"]
y_test = np.load(data_dir / "k49-test-labels.npz")["arr_0"]

print(f"Train imgs: {X_train_full.shape}, dtype: {X_train_full.dtype}, labels: {y_train_full.shape}")
print(f"Test  imgs: {X_test.shape}, dtype: {X_test.dtype}, labels: {y_test.shape}")

RANDOM_SEED = 42
SPLIT_SIZE = 0.10

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=SPLIT_SIZE,
    random_state=RANDOM_SEED,
    stratify=y_train_full,
)

print(f"Train split: {X_train.shape}, {y_train.shape}")
print(f"Val   split: {X_val.shape}, {y_val.shape}")
print(f"Test  split: {X_test.shape}, {y_test.shape}")


class KDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None):
        self.images = images
        self.labels = labels.astype(np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img = Image.fromarray(self.images[idx], mode="L")
        label = int(self.labels[idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, label

mean = (0.5,)
std = (0.5,)

train_transform = transforms.Compose([
    transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

train_dataset = KDataset(X_train, y_train, transform=train_transform)
val_dataset = KDataset(X_val, y_val, transform=eval_transform)
test_dataset = KDataset(X_test, y_test, transform=eval_transform)

BATCH_SIZE = 128
generator = torch.Generator().manual_seed(42)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=generator,
    num_workers=0,
)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

xb, yb = next(iter(train_loader))
print("Batch images shape:", xb.shape, "dtype:", xb.dtype)
print("Batch labels shape:", yb.shape, "min/max:", yb.min().item(), yb.max().item())

class KuzushijiCNN(nn.Module):
    def __init__(self, num_classes: int = 49):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 28x28 -> 14x14

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14x14 -> 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)