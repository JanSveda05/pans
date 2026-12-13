# -*- coding: utf-8 -*-
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
import torchvision.transforms as transforms

from dataset_preview import show_images


# Cesty sú od priečinka, v ktorom leží skript, nech sa spúšťa odkiaľkoľvek
BASE_DIR = Path(__file__).resolve().parent
KMNIST_DIR = BASE_DIR / "data/KMNIST"
K49_DIR = BASE_DIR.parent / "49-znakov/data/k49"

# Priečinok s modelom, je v ňom aj min_score.json, lebo prah platí len pre tento model
MODEL_DIR = BASE_DIR / "models/best_drop_0.2_batch_64_chan_32_augm_bNorm_epoch15"
WEIGHTS_PATH = MODEL_DIR / "kuzushiji_cnn.pt"
MIN_SCORE_PATH = MODEL_DIR / "min_score.json"

CLASS_NAMES = ["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"]
UNKNOWN = "neznámy"
OWN_PREFIX = "moj_"  # takto začínajú obrázky z convert_photo.py

# Čísla našich 10 znakov v K49 (podľa k49_classmap.csv), tie medzi neznáme nepatria
K49_KNOWN = [4, 6, 12, 17, 20, 25, 30, 35, 41, 46]


class KuzushijiCNN(nn.Module):
    """Rovnaká sieť ako v kuzushiji-MNIST.py."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 28x28 -> 14x14

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 14x14 -> 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(128, len(CLASS_NAMES)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def predict_batch(model: nn.Module, images: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Pre obrázky (N, 28, 28) vráti najvyššie skóre (logit pred softmaxom) a číslo triedy."""
    x = (torch.from_numpy(images).unsqueeze(1).float() / 255 - 0.5) / 0.5  # ako v preprocess_image
    scores, classes = [], []
    with torch.no_grad():
        for batch in x.split(1000):
            top = model(batch.to(device)).max(dim=1)
            scores.append(top.values.cpu())
            classes.append(top.indices.cpu())
    return torch.cat(scores).numpy(), torch.cat(classes).numpy()


def find_min_score(model: nn.Module, device: torch.device) -> None:
    """
    Nájde najnižšie skóre, pri ktorom sieti ešte veríme (pod ním je obrázok "neznámy"),
    a uloží ho do min_score.json k modelu.

    Ako prah vyskúša každé namerané skóre a vyberie to s najvyšším macro F1 (priemer F1
    cez 10 znakov a triedu "neznámy"). Známe znaky sú z KMNIST test, neznáme z K49 test.

    Spúšťa sa len raz, ručne po natrénovaní nového modelu (trvá asi 1,5 minúty). Výsledok je
    pri pevnom seede vždy rovnaký, preto ho main() pri bežnom behu iba číta zo súboru.
    """
    known_images = np.load(KMNIST_DIR / "kmnist-test-imgs.npz")["arr_0"]
    known_labels = np.load(KMNIST_DIR / "kmnist-test-labels.npz")["arr_0"]
    k49_images = np.load(K49_DIR / "k49-test-imgs.npz")["arr_0"]
    k49_labels = np.load(K49_DIR / "k49-test-labels.npz")["arr_0"]
    unknown_images = k49_images[~np.isin(k49_labels, K49_KNOWN)]

    # Neznámych rovnako veľa ako známych, lebo F1 závisí od ich pomeru
    rng = np.random.default_rng(42)
    unknown_images = rng.choice(unknown_images, len(known_images), replace=False)

    unknown_class = len(CLASS_NAMES)
    labels = np.concatenate([known_labels, np.full(len(unknown_images), unknown_class)])
    scores, classes = predict_batch(model, np.concatenate([known_images, unknown_images]), device)

    best_min_score, best_f1 = 0.0, 0.0
    for min_score in np.unique(scores):
        predictions = np.where(scores >= min_score, classes, unknown_class)
        f1 = f1_score(labels, predictions, average="macro")
        if f1 > best_f1:
            best_min_score, best_f1 = float(min_score), f1

    result = {"min_score": round(best_min_score, 4), "f1": round(best_f1, 4)}
    MIN_SCORE_PATH.write_text(json.dumps(result, indent=4), encoding="utf-8")
    print(f"Uložené do {MIN_SCORE_PATH.name}: {result}")


def preprocess_image(image_path: Path) -> torch.Tensor:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    img = Image.open(image_path).convert("L")  # prevod na odtiene sivej
    img = img.resize((28, 28), Image.Resampling.BILINEAR)
    return transform(img).unsqueeze(0)  # tvar (1, 1, 28, 28)


def label_from_name(image_path: Path) -> str:
    """Správna odpoveď podľa názvu súboru: ki.png, moj_ki.png aj moj_ki_2.png -> "ki"."""
    name = image_path.stem.removeprefix(OWN_PREFIX).split("_")[0]
    return name if name in CLASS_NAMES else UNKNOWN


def print_score(name: str, rows: list[tuple[Path, str, str]]) -> None:
    """Vypíše úspešnosť a zoznam omylov; rows = (cesta, správny znak, tip siete)."""
    if not rows:
        return
    wrong = [row for row in rows if row[1] != row[2]]
    correct = len(rows) - len(wrong)
    print(f"{name}: {correct}/{len(rows)} správne ({100 * correct / len(rows):.1f} %)")
    for path, true_label, pred_label in wrong:
        print(f"  - {path.name}: správne {true_label}, sieť povedala {pred_label}")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = KuzushijiCNN().to(device)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device, weights_only=True))
    model.eval()

    # Iba po natrénovaní nového modelu: raz odkomentujte, spustite a znova zakomentujte
    # find_min_score(model, device)
    MIN_SCORE = json.loads(MIN_SCORE_PATH.read_text(encoding="utf-8"))["min_score"]

    # Sem doplňte cesty k vlastným obrázkom
    custom_images = [
        BASE_DIR / "data/test/tsu.png",
        BASE_DIR / "data/test/su.png",
        BASE_DIR / "data/test/ya.png",
        BASE_DIR / "data/test/o.png",
        BASE_DIR / "data/test/ki.png",
        BASE_DIR / "data/test/na.png",
        BASE_DIR / "data/test/ha.png",
        BASE_DIR / "data/test/ma.png",
        BASE_DIR / "data/test/re.png",
        BASE_DIR / "data/test/wo.png",
        BASE_DIR / "data/test/moj_ki.png",
        BASE_DIR / "data/test/moj_su.png",
        BASE_DIR / "data/test/moj_tsu.png",
        BASE_DIR / "data/test/moj_e.png",
        BASE_DIR / "data/test/moj_ku.png",
        BASE_DIR / "data/test/moj_ke.png",
        BASE_DIR / "data/test/moj_ultimate_test.png",
    ]

    results = []  # dvojice (obrázok, predpovedaná trieda) pre show_images
    titles = []
    scored = []  # trojice (cesta, správny znak, tip siete)

    for img_path in custom_images:
        x = preprocess_image(img_path).to(device)

        with torch.no_grad():
            logits = model(x)[0]
        probs = torch.softmax(logits, dim=0)
        top_idx = logits.argmax().item()
        score = logits[top_idx].item()
        confidence = probs[top_idx].item() * 100

        print(f"\nObrázok: {img_path.name}")
        if score < MIN_SCORE:
            pred_label = UNKNOWN
            title = f"{img_path.stem}\nPred: {pred_label}"
            print(f"Predpoveď: {pred_label} (skóre {score:.2f} je pod minimom {MIN_SCORE})")
        else:
            pred_label = CLASS_NAMES[top_idx]
            title = f"{img_path.stem}\nPred: {pred_label} ({confidence:.1f}%)"
            print(f"Predpoveď: {pred_label} (istota: {confidence:.2f} %, skóre: {score:.2f})")

        # Top 3 najpravdepodobnejšie triedy
        top3_probs, top3_indices = torch.topk(probs, k=3)
        for rank, (p, idx) in enumerate(zip(top3_probs, top3_indices), start=1):
            print(f"  {rank}. {CLASS_NAMES[idx.item()]} – {p.item() * 100:.2f} %")

        results.append((x[0], top_idx))
        titles.append(title)
        scored.append((img_path, label_from_name(img_path), pred_label))

    print("\n=== Úspešnosť ===")
    print_score("Vlastné fotky", [row for row in scored if row[0].name.startswith(OWN_PREFIX)])
    print_score("Ostatné obrázky", [row for row in scored if not row[0].name.startswith(OWN_PREFIX)])

    show_images(results, CLASS_NAMES, one_per_class=False, titles=titles, max_cols=8)


if __name__ == "__main__":
    main()
