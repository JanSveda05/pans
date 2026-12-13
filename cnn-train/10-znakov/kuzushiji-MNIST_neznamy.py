# -*- coding: utf-8 -*-
"""
Trénovanie siete s 11 triedami: 10 znakov z KMNIST + "neznámy".

Sieť s 10 triedami musí vždy vybrať jeden zo znakov, aj keď dostane čmáranicu. Tu sa preto učí
aj na príkladoch, ktoré medzi 10 znakov nepatria:
    - ostatných 39 znakov zo sady Kuzushiji-49 (z ../49-znakov/data/k49)
    - náhodne vygenerované čmáranice
"""
import copy
import random
import sys
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as transforms


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Používané zariadenie: {device}")

BASE_DIR = Path(__file__).resolve().parent
K49_DIR = BASE_DIR.parent / "49-znakov/data/k49"
out_dir = BASE_DIR / "outputs/neznamy"
out_dir.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 64
EPOCHS = 15
UNKNOWN = 10  # číslo triedy "neznámy"
NUM_CLASSES = 11
class_names = ["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo", "neznámy"]

# Čísla našich 10 znakov v K49 (podľa k49_classmap.csv), tie medzi neznáme nepatria
K49_KNOWN = [4, 6, 12, 17, 20, 25, 30, 35, 41, 46]

# Počet neznámych príkladov na trénovanie + validáciu (každý z 10 znakov má 6000)
NUM_OTHER_CHARS = 12000
NUM_SCRIBBLES = 6000


# 1. Dáta
def make_scribble(rng: np.random.Generator) -> np.ndarray:
    """Náhodná čmáranica 28x28: niekoľko lomených alebo oblých čiar cez seba."""
    strokes = []
    for _ in range(rng.integers(2, 10)):
        center, spread = rng.uniform(60, 160, 2), rng.uniform(20, 90)
        points = center + rng.uniform(-spread, spread, (rng.integers(3, 8), 2))
        if rng.random() < 0.7:
            # Zaoblenie rohov (Chaikinov algoritmus)
            for _ in range(3):
                a, b = points[:-1], points[1:]
                points = np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], axis=1).reshape(-1, 2)
        strokes.append(points)

    # Posun a zväčšenie, aby čmáranica vyplnila celý obrázok ako znaky v KMNIST
    everything = np.concatenate(strokes)
    low, size = everything.min(axis=0), np.ptp(everything, axis=0)
    scale, width = 224 / size.max(), int(rng.uniform(1.5, 4.5) * 8)
    offset = (224 - size * scale) / 2

    img = Image.new("L", (224, 224))
    draw = ImageDraw.Draw(img)
    for points in strokes:
        draw.line([tuple(p) for p in (points - low) * scale + offset], fill=255, width=width, joint="curve")
    return np.asarray(img.resize((28, 28), Image.Resampling.BILINEAR))


def load_other_chars(split: str, count: int | None, rng: np.random.Generator) -> np.ndarray:
    """Obrázky z K49, ktoré nepatria medzi našich 10 znakov (count = koľko náhodných, None = všetky)."""
    images = np.load(K49_DIR / f"k49-{split}-imgs.npz")["arr_0"]
    labels = np.load(K49_DIR / f"k49-{split}-labels.npz")["arr_0"]
    other = np.flatnonzero(~np.isin(labels, K49_KNOWN))
    if count is not None:
        other = rng.choice(other, count, replace=False)
    return images[other]


class ArrayDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        return self.transform(Image.fromarray(self.images[idx])), int(self.labels[idx])


train_transform = transforms.Compose([
    transforms.RandomAffine(degrees=8, translate=(0.05, 0.05), fill=0),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])
eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

rng = np.random.default_rng(42)
kmnist_train = torchvision.datasets.KMNIST(root=BASE_DIR / "data", train=True, download=False)
kmnist_test = torchvision.datasets.KMNIST(root=BASE_DIR / "data", train=False, download=False)

unknown = np.concatenate([
    load_other_chars("train", NUM_OTHER_CHARS, rng),
    np.stack([make_scribble(rng) for _ in range(NUM_SCRIBBLES)]),
])
images = np.concatenate([kmnist_train.data.numpy(), unknown])
labels = np.concatenate([kmnist_train.targets.numpy(), np.full(len(unknown), UNKNOWN)])

X_train, X_val, y_train, y_val = train_test_split(
    images, labels, test_size=0.2, random_state=42, stratify=labels
)
train_loader = DataLoader(ArrayDataset(X_train, y_train, train_transform), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(ArrayDataset(X_val, y_val, eval_transform), batch_size=BATCH_SIZE, shuffle=False)
print(f"Train: {len(X_train)} | Val: {len(X_val)} | z toho neznámych: {len(unknown)}")


# 2. Architektúra CNN (rovnaká ako v kuzushiji-MNIST.py, iba s 11 výstupmi)
class KuzushijiCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, dropout_p: float = 0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 28x28 -> 14x14

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 14x14 -> 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


# 3. Trénovanie a vyhodnotenie
def train_epoch(model, dataloader, criterion, optimizer, dev, epoch_label: str = ""):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for batch, (images, labels) in enumerate(dataloader, start=1):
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

        # Priebežný stav na jednom riadku, ktorý sa prepisuje (\r = návrat na začiatok riadku)
        if sys.stdout.isatty() and batch % 25 == 0:
            print(
                f"\r{epoch_label} | trénujem {100 * batch / len(dataloader):3.0f} % | "
                f"loss {running_loss / total:.4f} | acc {100 * correct / total:.2f} %   ",
                end="", flush=True,
            )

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


criterion = nn.CrossEntropyLoss()
cnn_model = KuzushijiCNN().to(device)
optimizer = optim.Adam(cnn_model.parameters(), lr=1e-3)
history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_val_loss = float("inf")
best_weights = copy.deepcopy(cnn_model.state_dict())
best_epoch = 0

print("\nEpocha | Train Loss | Val Loss | Train Acc | Val Acc |  Čas")
print("-------+------------+----------+-----------+---------+------")
training_start = time.time()

for epoch in range(EPOCHS):
    epoch_start = time.time()
    epoch_label = f"{epoch + 1:>3}/{EPOCHS:<2}"
    tr_loss, tr_acc = train_epoch(cnn_model, train_loader, criterion, optimizer, device, epoch_label)
    va_loss, va_acc, _, _ = evaluate(cnn_model, val_loader, criterion, device)

    history["train_loss"].append(tr_loss)
    history["val_loss"].append(va_loss)
    history["train_acc"].append(tr_acc)
    history["val_acc"].append(va_acc)

    is_best = va_loss < best_val_loss
    if is_best:
        best_val_loss = va_loss
        best_epoch = epoch + 1
        best_weights = copy.deepcopy(cnn_model.state_dict())

    row = (
        f"{epoch_label} | {tr_loss:10.4f} | {va_loss:8.4f} | {tr_acc:7.2f} % | {va_acc:5.2f} % | "
        f"{time.time() - epoch_start:3.0f} s{'  * najlepšia' if is_best else ''}"
    )
    # Na konzole najprv zmaže priebežný stav, potom vypíše hotový riadok tabuľky
    print(f"\r{' ' * 70}\r{row}" if sys.stdout.isatty() else row, flush=True)

print(f"\nHotovo za {(time.time() - training_start) / 60:.1f} min. Použije sa epocha {best_epoch}:")
print(f"  Train: loss {history['train_loss'][best_epoch - 1]:.4f}, acc {history['train_acc'][best_epoch - 1]:.2f} %")
print(f"  Val:   loss {history['val_loss'][best_epoch - 1]:.4f}, acc {history['val_acc'][best_epoch - 1]:.2f} %")

cnn_model.load_state_dict(best_weights)
model_path = out_dir / "kuzushiji_cnn_neznamy.pt"
torch.save(cnn_model.state_dict(), model_path)

# Graf priebehu učenia
epochs_range = range(1, EPOCHS + 1)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, key, title in zip(axes, ("loss", "acc"), ("Priebeh stratovej funkcie (Loss)", "Priebeh presnosti (Accuracy %)")):
    ax.plot(epochs_range, history[f"train_{key}"], "-o", label="Train")
    ax.plot(epochs_range, history[f"val_{key}"], "-o", label="Val")
    ax.set_title(title)
    ax.set_xlabel("Epocha")
    ax.legend()
    ax.grid(True)
plt.tight_layout()
plt.savefig(out_dir / "training_history.png", dpi=200)
plt.close()

# 4. Testovanie na dátach, ktoré sieť nevidela
test_rng = np.random.default_rng(123)
test_sets = [
    (kmnist_test.data.numpy(), kmnist_test.targets.numpy()),
    (load_other_chars("test", None, test_rng), None),
    (np.stack([make_scribble(test_rng) for _ in range(2000)]), None),
]
predictions = []
for test_images, test_labels in test_sets:
    if test_labels is None:
        test_labels = np.full(len(test_images), UNKNOWN)
    loader = DataLoader(ArrayDataset(test_images, test_labels, eval_transform), batch_size=256)
    predictions.append(evaluate(cnn_model, loader, criterion, device))

(_, known_acc, known_true, known_pred), (_, other_acc, other_true, other_pred), (_, scribble_acc, _, _) = predictions
print("\n=== Testovacia sada ===")
print(f"10 znakov správne určených:      {known_acc:.2f} %")
print(f"10 znakov omylom ako neznámy:    {100 * np.mean(known_pred == UNKNOWN):.2f} %")
print(f"Iné znaky z K49 odmietnuté:      {other_acc:.2f} %")
print(f"Čmáranice odmietnuté:            {scribble_acc:.2f} %")

cm = confusion_matrix(
    np.concatenate([known_true, other_true]), np.concatenate([known_pred, other_pred]),
    labels=np.arange(NUM_CLASSES), normalize="true",
)
fig, ax = plt.subplots(figsize=(9, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=100 * cm, display_labels=class_names)
disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False, values_format=".1f")
ax.set_title(f"KMNIST + neznámy – Confusion Matrix v % (10 znakov: {known_acc:.2f} %)")
plt.tight_layout()
plt.savefig(out_dir / "confusion_matrix.png", dpi=200)
plt.close()

print(f"\nVýsledky uložené do: {out_dir}")
