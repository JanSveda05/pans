# -*- coding: utf-8 -*-
import copy
import random
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch.nn as nn
import torch.optim as optim


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Používané zariadenie: {device}")

# Cesty sú od priečinka, v ktorom leží skript, nech sa spúšťa odkiaľkoľvek
BASE_DIR = Path(__file__).resolve().parent
data_dir = BASE_DIR / "data/k49"

# Vlastný podpriečinok, aby sa neprepísali výsledky z kuzushiji-MNIST.py
out_dir = BASE_DIR / "outputs/k49"
out_dir.mkdir(parents=True, exist_ok=True)

NUM_CLASSES = 49

# Poradie podľa k49_classmap.csv, posledná trieda je opakovacia značka (ゝ)
class_names = [
    "a", "i", "u", "e", "o", "ka", "ki", "ku", "ke", "ko",
    "sa", "shi", "su", "se", "so", "ta", "chi", "tsu", "te", "to",
    "na", "ni", "nu", "ne", "no", "ha", "hi", "fu", "he", "ho",
    "ma", "mi", "mu", "me", "mo", "ya", "yu", "yo",
    "ra", "ri", "ru", "re", "ro", "wa", "wi", "we", "wo", "n", "iter",
]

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
    def __init__(self, num_classes: int = NUM_CLASSES):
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

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def train_epoch(model, dataloader, criterion, optimizer, dev):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in dataloader:
        images, labels = images.to(dev), labels.to(dev)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(outputs, dim=1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

    return running_loss / len(dataloader.dataset), 100.0 * correct / total


def evaluate(model, dataloader, criterion, dev):
    model.eval()
    running_loss = 0.0
    y_true, y_pred = [], []

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(dev), labels.to(dev)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    eval_loss = running_loss / len(dataloader.dataset)
    eval_acc = 100.0 * accuracy_score(y_true, y_pred)
    return eval_loss, eval_acc, np.array(y_true), np.array(y_pred)


def run_training(model, train_dl, val_dl, dev, epochs: int = 10, lr: float = 1e-3):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        tr_loss, tr_acc = train_epoch(model, train_dl, criterion, optimizer, dev)
        va_loss, va_acc, _, _ = evaluate(model, val_dl, criterion, dev)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_weights = copy.deepcopy(model.state_dict())

        print(
            f"Epocha [{epoch + 1}/{epochs}] | "
            f"Train Loss: {tr_loss:.4f}, Train Acc: {tr_acc:.2f}% | "
            f"Val Loss: {va_loss:.4f}, Val Acc: {va_acc:.2f}%"
        )

    model.load_state_dict(best_weights)
    return history


EPOCHS = 1
cnn_model = KuzushijiCNN(num_classes=NUM_CLASSES).to(device)
history = run_training(cnn_model, train_loader, val_loader, device, epochs=EPOCHS, lr=1e-3)

# Graf priebehu učenia
epochs_range = range(1, EPOCHS + 1)
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(epochs_range, history["train_loss"], "-o", label="Train Loss")
plt.plot(epochs_range, history["val_loss"], "-o", label="Val Loss")
plt.title("Priebeh stratovej funkcie (Loss)")
plt.xlabel("Epocha")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(epochs_range, history["train_acc"], "-o", label="Train Acc")
plt.plot(epochs_range, history["val_acc"], "-o", label="Val Acc")
plt.title("Priebeh presnosti (Accuracy %)")
plt.xlabel("Epocha")
plt.ylabel("Presnosť (%)")
plt.legend()
plt.grid(True)

plt.tight_layout()
history_path = out_dir / "training_history.png"
plt.savefig(history_path, dpi=200)
plt.close()

# Testovanie, Confusion Matrix a uloženie modelu
# Testovanie, Confusion Matrix a uloženie modelu
criterion = nn.CrossEntropyLoss()
test_loss, test_acc, y_true, y_pred = evaluate(
    cnn_model, test_loader, criterion, device
)
test_bal_acc = 100.0 * balanced_accuracy_score(y_true, y_pred)

print("\n=== Testovacia sada ===")
print(f"Test Loss:         {test_loss:.4f}")
print(f"Test Accuracy:     {test_acc:.2f} %")
print(f"Balanced Accuracy: {test_bal_acc:.2f} %")

# Normalizované po riadkoch, lebo triedy nemajú rovnaký počet obrázkov
cm = confusion_matrix(
    y_true, y_pred, labels=np.arange(NUM_CLASSES), normalize="true"
)
cm_counts = confusion_matrix(y_true, y_pred, labels=np.arange(NUM_CLASSES))

# 1. Prehľadná matica 49x49 bez čísel
fig, ax = plt.subplots(figsize=(14, 13))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(
    ax=ax, cmap="Blues", xticks_rotation=90, colorbar=False, include_values=False
)
ax.set_title(
    f"Kuzushiji-49 CNN – Confusion Matrix (Acc: {test_acc:.2f} %, Balanced:"
    f" {test_bal_acc:.2f} %)"
)
plt.tight_layout()
cm_path = out_dir / "confusion_matrix.png"
plt.savefig(cm_path, dpi=200)
plt.close(fig)

# 2. Veľká matica 49x49 priamo cez imshow (čísla len pre hodnoty >= 0.05)
fig_num, ax_num = plt.subplots(figsize=(28, 28))
im = ax_num.imshow(cm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")

ax_num.set_xticks(np.arange(NUM_CLASSES))
ax_num.set_yticks(np.arange(NUM_CLASSES))
ax_num.set_xticklabels(class_names, rotation=90, fontsize=9)
ax_num.set_yticklabels(class_names, fontsize=9)
ax_num.set_xlabel("Predicted label", fontsize=12)
ax_num.set_ylabel("True label", fontsize=12)
ax_num.set_title(
    f"Kuzushiji-49 CNN – Normalizovaná matica (hodnoty >= 0.05)",
    fontsize=14,
    pad=14,
)

for i in range(NUM_CLASSES):
  for j in range(NUM_CLASSES):
    val = cm[i, j]
    if val >= 0.05:
      ax_num.text(
          j,
          i,
          f"{val:.2f}",
          ha="center",
          va="center",
          fontsize=6,
          color="white" if val > 0.5 else "black",
      )

plt.colorbar(im, ax=ax_num, fraction=0.035, pad=0.02)
plt.tight_layout()
cm_num_path = out_dir / "confusion_matrix_numbers.png"
plt.savefig(cm_num_path, dpi=200)
plt.close(fig_num)

# 3. Najčastejšie zámeny v absolútnych počtoch (čitateľné presné čísla)
cm_errors = cm_counts.copy()
np.fill_diagonal(cm_errors, 0)
top_indices = np.argsort(cm_errors.ravel())[::-1][:15]

print("\n=== Top 15 najčastejších zámen (skutočný -> predikovaný) ===")
for flat_idx in top_indices:
  r, c = divmod(int(flat_idx), NUM_CLASSES)
  count = int(cm_errors[r, c])
  if count == 0:
    break
  row_total = int(cm_counts[r].sum())
  pct = 100.0 * count / row_total if row_total > 0 else 0.0
  print(
      f"{class_names[r]:>4s} -> {class_names[c]:<4s} : {count:3d}x ({pct:5.2f}%"
      " z triedy)"
  )
