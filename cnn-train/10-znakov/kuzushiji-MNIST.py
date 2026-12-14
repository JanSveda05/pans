import random                                                                                               # Random pre reproducibilitu
import copy                                                                                                 # Copy pre kopírovanie váh modelu
from pathlib import Path                                                                                    # Práca s cestami k súborom
import numpy as np                                                                                          # NumPy pre numerické operácie                                                                
import matplotlib.pyplot as plt                                                                             # Matplotlib pre vizualizáciu grafov a matíc
import torch                                                                                                # PyTorch pre tvorbu a trénovanie modelov
import torch.nn as nn                                                                                       # PyTorch neurónové siete                   
import torch.optim as optim                                                                                 # PyTorch optimalizátory
import torchvision                                                                                          # PyTorch vision pre prácu s obrazovými dátami
import torchvision.transforms as transforms                                                                 # PyTorch transforms pre predspracovanie obrazov
from torch.utils.data import DataLoader, Subset                                                             # PyTorch DataLoader a Subset pre prácu s datasetmi
from sklearn.model_selection import train_test_split                                                        # Sklearn pre rozdelenie datasetu na trénovaciu a validačnú množinu
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay                        # Sklearn pre vyhodnotenie modelu a vizualizáciu Confusion Matrix

from dataset_preview import show_images                                                                     # Vlastná funkcia na zobrazenie obrázkov z datasetu

# Nastavenie seed pre pravidelné výsledky
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

# Nastavenie zariadenia (GPU ak je dostupná, inak CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Používané zariadenie: {device}")

# Cesty sú od priečinka, v ktorom leží skript, nech sa spúšťa odkiaľkoľvek
BASE_DIR = Path(__file__).resolve().parent
out_dir = BASE_DIR / "outputs"
out_dir.mkdir(parents=True, exist_ok=True)

# 1. Dáta: Kuzushiji-MNIST (28x28, grayscale, 10 tried)
BATCH_SIZE = 64
NUM_CLASSES = 10
# Triedy znakov (v poradí podľa labelov 0-9)
class_names = ["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"]
# Transformácie dát: augmentácia pre trénovaciu množinu, normalizácia pre všetky
train_transform = transforms.Compose([
    transforms.RandomAffine(
        degrees=8,
        translate=(0.05, 0.05),
        fill=0,
    ),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])
# Transformácie pre validačnú a testovaciu množinu (len normalizácia)
eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])
# Načítanie datasetu a rozdelenie na trénovaciu, validačnú a testovaciu množinu
full_train_aug = torchvision.datasets.KMNIST(
    root=BASE_DIR / "data", train=True, download=False, transform=train_transform
)
full_train_eval = torchvision.datasets.KMNIST(
    root=BASE_DIR / "data", train=True, download=False, transform=eval_transform
)
test_dataset = torchvision.datasets.KMNIST(
    root=BASE_DIR / "data", train=False, download=False, transform=eval_transform
)
# Rozdelenie trénovacej množiny na trénovaciu a validačnú (80%/20%)
indices = np.arange(len(full_train_eval))
train_idx, val_idx = train_test_split(
    indices, test_size=0.2, random_state=42, stratify=full_train_eval.targets.numpy()
)
# Podmnožiny pre DataLoader
train_dataset = Subset(full_train_aug, train_idx)
val_dataset = Subset(full_train_eval, val_idx)

# DataLoadery pre trénovanie, validáciu a testovanie
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
# Zobrazenie veľkosti datasetov
print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")
# Ukážka znakov
#show_images(full_train_eval, class_names, save_path=out_dir / "sample_chars.png", show=False)

# 2. Architektúra CNN
class KuzushijiCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, dropout_p: float = 0.3):
        # Initializácia vrstiev CNN
        super().__init__()
        # Prejde cez vrstvy a hlada ukazateľné znaky
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),    # 28x28 -> 28x28
            nn.BatchNorm2d(32),                                                     #32 kanálov, normalizácia
            nn.ReLU(),                                                              # ReLU aktivácia max(0, x)
            nn.MaxPool2d(kernel_size=2, stride=2),  # 28x28 -> 14x14                # Pooling zmenší rozmer obrazu na polovicu

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),   # 14x14 -> 14x14
            nn.BatchNorm2d(64),                                                     #64 kanálov, normalizácia
            nn.ReLU(),                                                              # ReLU aktivácia max(0, x)
            nn.MaxPool2d(kernel_size=2, stride=2),  # 14x14 -> 7x7                  # Pooling zmenší rozmer obrazu na polovicu
        )
        # Klasifikátor: plne prepojené vrstvy
        self.classifier = nn.Sequential(
            nn.Flatten(),                                                           # Zploštenie výstupu z konvolučných vrstiev na 1D vektor
            nn.Linear(64 * 7 * 7, 128),                                             # Plne prepojená vrstva z 64*7*7 na 128 neurónov
            nn.ReLU(),                                                              # ReLU aktivácia max(0, x)  
            nn.Dropout(p = dropout_p),                                              # Dropout pre regularizáciu a zníženie overfittingu
            nn.Linear(128, num_classes),                                            # Plne prepojená vrstva z 128 neurónov na počet tried (10)
        )

    # Definícia doprednej metódy (forward pass) pre model
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


# 3. Trénovanie a vyhodnotenie
def train_epoch(model, dataloader, criterion, optimizer, dev):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    # Trénovanie modelu na jednej epoche
    for images, labels in dataloader:
        images, labels = images.to(dev), labels.to(dev)
        # zero_grad vymaže gradienty z predchádzajúcej iterácie, aby sa zabránilo ich akumulácii
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        # Backpropagation: výpočet gradientov a aktualizácia váh modelu
        loss.backward()
        # Aktualizácia váh modelu na základe vypočítaných gradientov
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        # Predikcie: vyberie index s najvyššou pravdepodobnosťou pre každý obrázok
        preds = torch.argmax(outputs, dim=1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

    # Vráti priemernú stratu a presnosť modelu na trénovacej množine
    return running_loss / len(dataloader.dataset), 100.0 * correct / total

# Vyhodnotenie modelu na validačnej alebo testovacej množine
def evaluate(model, dataloader, criterion, dev):
    model.eval()
    running_loss = 0.0
    y_true, y_pred = [], []

    # Deaktivácia výpočtu gradientov počas vyhodnocovania modelu
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(dev), labels.to(dev)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1)
            # Ukladanie skutočných a predikovaných hodnôt
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    eval_loss = running_loss / len(dataloader.dataset)
    eval_acc = 100.0 * accuracy_score(y_true, y_pred)
    return eval_loss, eval_acc, np.array(y_true), np.array(y_pred)


def run_training(model, train_dl, val_dl, dev, epochs: int = 10, lr: float = 1e-3):
    # Inicializácia stratovej funkcie a optimalizátora
    criterion = nn.CrossEntropyLoss()
    # Adam je vhodný optimalizátor pre CNN
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # Vypísanie informácií o trénovaní
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    # Ukladanie najlepších váh modelu
    # Tieto vahy budú použité na testovanie po skončení trénovania
    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())

    # Trénovanie modelu po zadaný počet epoch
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

# Najčastejšie zámeny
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