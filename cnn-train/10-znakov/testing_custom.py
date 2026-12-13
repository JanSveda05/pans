# -*- coding: utf-8 -*-
import re
from pathlib import Path
import torch
import torch.nn as nn
from PIL import Image, ImageOps
import torchvision.transforms as transforms

from dataset_preview import show_images


# Cesty sú od priečinka, v ktorom leží skript, nech sa spúšťa odkiaľkoľvek
BASE_DIR = Path(__file__).resolve().parent

NUM_CLASSES = 10
CLASS_NAMES = ["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"]
OWN_PREFIX = "moj_"  # takto začínajú obrázky z convert_photo.py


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


def load_trained_model(weights_path: Path, device: torch.device) -> KuzushijiCNN:
    model = KuzushijiCNN(num_classes=NUM_CLASSES, dropout_p=0.2).to(device)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def preprocess_image(image_path: Path, invert_colors: bool = False):
    img = Image.open(image_path).convert("L")  # prevod na odtiene sivej
    if invert_colors:
        img = ImageOps.invert(img)

    # Zmena veľkosti na 28x28 ako v KMNIST
    img_resized = img.resize((28, 28), Image.Resampling.BILINEAR)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    tensor = transform(img_resized).unsqueeze(0)  # tvar (1, 1, 28, 28)
    return tensor, img_resized


def label_from_name(image_path: Path) -> str | None:
    """Správny znak podľa názvu súboru: ki.png, moj_ki.png aj moj_ki_2.png -> "ki"."""
    match = re.match(r"[a-z]+", image_path.stem.lower().removeprefix(OWN_PREFIX))
    return match.group() if match and match.group() in CLASS_NAMES else None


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
    weights_path = BASE_DIR / "models/best_drop_0.2_batch_64_chan_32_augm_bNorm_epoch15/kuzushiji_cnn.pt"

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Nenašiel sa súbor s váhami: {weights_path}. Najprv spustite tréningový skript."
        )

    model = load_trained_model(weights_path, device)

    # Sem doplňte cesty k vlastným obrázkom
    custom_images = [
        #BASE_DIR / "data/test/tsu.png",
        #BASE_DIR / "data/test/su.png",
        #BASE_DIR / "data/test/ya.png",
        #BASE_DIR / "data/test/o.png",
        #BASE_DIR / "data/test/ki.png",
        #BASE_DIR / "data/test/na.png",
        #BASE_DIR / "data/test/ha.png",
        #BASE_DIR / "data/test/ma.png",
        #BASE_DIR / "data/test/re.png",
        #BASE_DIR / "data/test/wo.png",
        #BASE_DIR / "data/test/moj_ki.png",
        #BASE_DIR / "data/test/moj_su.png",
        #BASE_DIR / "data/test/moj_tsu.png",
        BASE_DIR / "data/test/moj_e.png",
        BASE_DIR / "data/test/moj_ku.png",
        BASE_DIR / "data/test/moj_ke.png",
        

    ]

    INVERT_COLORS = False

    results = []  # dvojice (obrázok, predpovedaná trieda) pre show_images
    titles = []
    scored = []  # trojice (cesta, správny znak, tip siete)

    for img_path in custom_images:
        if not img_path.exists():
            print(f"Preskakujem (neexistuje): {img_path}")
            continue

        x, _ = preprocess_image(img_path, invert_colors=INVERT_COLORS)
        x = x.to(device)

        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[0]
            top_prob, top_idx = torch.max(probs, dim=0)

        pred_label = CLASS_NAMES[top_idx.item()]
        confidence = top_prob.item() * 100.0

        print(f"\nObrázok: {img_path.name}")
        print(f"Predpoveď: {pred_label} (istota: {confidence:.2f} %)")

        # Top 3 najpravdepodobnejšie triedy
        top3_probs, top3_indices = torch.topk(probs, k=3)
        for rank, (p, idx) in enumerate(zip(top3_probs, top3_indices), start=1):
            print(f"  {rank}. {CLASS_NAMES[idx.item()]} – {p.item() * 100:.2f} %")

        results.append((x[0], top_idx.item()))
        titles.append(f"{img_path.stem}\nPred: {pred_label} ({confidence:.1f}%)")

        true_label = label_from_name(img_path)
        if true_label is None:
            print("  Názov súboru nezačína známym znakom, do úspešnosti sa nepočíta")
        else:
            scored.append((img_path, true_label, pred_label))

    print("\n=== Úspešnosť ===")
    print_score("Vlastné fotky", [row for row in scored if row[0].name.startswith(OWN_PREFIX)])
    print_score("Ostatné obrázky", [row for row in scored if not row[0].name.startswith(OWN_PREFIX)])

    if results:
        show_images(results, CLASS_NAMES, one_per_class=False, titles=titles, max_cols=8)
    else:
        print("Žiadny obrázok zo zoznamu custom_images sa nenašiel.")


if __name__ == "__main__":
    main()