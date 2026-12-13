# -*- coding: utf-8 -*-
import random
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

import copy
import random

from dataset_preview import show_images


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
out_dir = BASE_DIR / "outputs"
out_dir.mkdir(parents=True, exist_ok=True)

# 1. Dáta: Kuzushiji-MNIST (28x28, grayscale, 10 tried)
BATCH_SIZE = 64
NUM_CLASSES = 10

class_names = ["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"]

train_transform = transforms.Compose([
    transforms.RandomAffine(
        degrees=8,
        translate=(0.05, 0.05),
        fill=0,
    ),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

full_train_aug = torchvision.datasets.KMNIST(
    root=BASE_DIR / "data", train=True, download=False, transform=train_transform
)
full_train_eval = torchvision.datasets.KMNIST(
    root=BASE_DIR / "data", train=True, download=False, transform=eval_transform
)
test_dataset = torchvision.datasets.KMNIST(
    root=BASE_DIR / "data", train=False, download=False, transform=eval_transform
)

indices = np.arange(len(full_train_eval))
train_idx, val_idx = train_test_split(
    indices, test_size=0.2, random_state=42, stratify=full_train_eval.targets.numpy()
)

train_dataset = Subset(full_train_aug, train_idx)
val_dataset = Subset(full_train_eval, val_idx)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")


# Ukážka znakov, z každej triedy jeden
#show_images(full_train_eval, class_names, save_path=out_dir / "sample_chars.png", show=False)


# 2. Architektúra CNN
class KuzushijiCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, dropout_p: float = 0.3):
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
            nn.Dropout(p = dropout_p),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


# 3. Trénovanie a vyhodnotenie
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


EPOCHS = 15
cnn_model = KuzushijiCNN(num_classes=NUM_CLASSES, dropout_p=0.2).to(device)
history = run_training(cnn_model, train_loader, val_loader, device, epochs=EPOCHS, lr=1e-3)

# Graf priebehu učenia + uloženie do outputs/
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
#plt.show()
plt.close()

# 4. testovanie, Confusion Matrix a uloženie modelu
criterion = nn.CrossEntropyLoss()
test_loss, test_acc, y_true, y_pred = evaluate(cnn_model, test_loader, criterion, device)
print(f"\n=== Testovacia sada ===")
print(f"Test Loss:     {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.2f} %")

cm = confusion_matrix(y_true, y_pred, labels=np.arange(NUM_CLASSES))
fig, ax = plt.subplots(figsize=(9, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
ax.set_title(f"Kuzushiji-MNIST CNN – Confusion Matrix (Acc: {test_acc:.2f} %)")
plt.tight_layout()
cm_path = out_dir / "confusion_matrix.png"
plt.savefig(cm_path, dpi=200)
#plt.show()
plt.close()

# Najčastejšie zámeny (mimo diagonály, tá obsahuje správne odpovede)
cm_errors = cm.copy()
np.fill_diagonal(cm_errors, 0)
top_indices = np.argsort(cm_errors.ravel())[::-1][:5]

print("\n=== Top 5 najčastejších zámen (skutočný -> predikovaný) ===")
for flat_idx in top_indices:
    r, c = divmod(int(flat_idx), NUM_CLASSES)
    count = cm_errors[r, c]
    if count == 0:
        break
    pct = 100.0 * count / cm[r].sum()
    print(f"{class_names[r]:>4s} -> {class_names[c]:<4s} : {count:3d}x ({pct:5.2f}% z triedy)")

model_path = out_dir / "kuzushiji_cnn.pt"
torch.save(cnn_model.state_dict(), model_path)

print("\nUložené súbory:")
print(f"- Graf učenia:     {history_path}")
print(f"- Confusion Matrix: {cm_path}")
print(f"- Váhy modelu:      {model_path}")