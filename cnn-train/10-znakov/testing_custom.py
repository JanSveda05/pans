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

UNKNOWN = "neznámy"
CLASSES_10 = ["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"]
CLASSES_49 = [
    "a", "i", "u", "e", "o", "ka", "ki", "ku", "ke", "ko",
    "sa", "shi", "su", "se", "so", "ta", "chi", "tsu", "te", "to",
    "na", "ni", "nu", "ne", "no", "ha", "hi", "fu", "he", "ho",
    "ma", "mi", "mu", "me", "mo", "ya", "yu", "yo",
    "ra", "ri", "ru", "re", "ro", "wa", "wi", "we", "wo", "n", "iter",
]
# Názvy tried podľa toho, koľko výstupov má model
CLASS_NAMES = {10: CLASSES_10, 11: CLASSES_10 + [UNKNOWN], 49: CLASSES_49}
OWN_PREFIX = "moj_"  # takto začínajú obrázky z convert_photo.py

# Najnižšie skóre (logit pred softmaxom), pri ktorom sieti ešte veríme. Pod ním je obrázok
# "neznámy". Pri hodnote 5 sa odmietnu asi 2 % skutočných znakov z validačnej sady.
# Používa sa iba pri modeloch s 10 triedami a je určené pre model s 96.54 %.
MIN_SCORE = 5.0


class KuzushijiCNN(nn.Module):
    def __init__(self, num_classes: int, channels: int = 32, batch_norm: bool = True, dropout: bool = True):
        super().__init__()
        layers = []
        for c_in, c_out in ((1, channels), (channels, 2 * channels)):
            layers.append(nn.Conv2d(c_in, c_out, kernel_size=3, padding=1))
            if batch_norm:
                layers.append(nn.BatchNorm2d(c_out))
            layers += [nn.ReLU(), nn.MaxPool2d(kernel_size=2, stride=2)]  # 28x28 -> 14x14 -> 7x7
        self.features = nn.Sequential(*layers)

        layers = [nn.Flatten(), nn.Linear(2 * channels * 7 * 7, 128), nn.ReLU()]
        if dropout:
            layers.append(nn.Dropout(p=0.2))  # pri testovaní je vypnutý, hodnota nehrá rolu
        self.classifier = nn.Sequential(*layers, nn.Linear(128, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def load_trained_model(weights_path: Path, device: torch.device) -> KuzushijiCNN:
    """Načíta váhy a podľa nich postaví sieť (počet tried, kanálov, BatchNorm, Dropout)."""
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    # Dropout nemá váhy, ale posúva číslo poslednej vrstvy z 3 na 4
    dropout = "classifier.4.weight" in state_dict
    last_layer = state_dict["classifier.4.weight" if dropout else "classifier.3.weight"]
    model = KuzushijiCNN(
        num_classes=last_layer.shape[0],
        channels=state_dict["features.0.weight"].shape[0],
        batch_norm="features.1.running_mean" in state_dict,
        dropout=dropout,
    ).to(device)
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


def label_from_name(image_path: Path, class_names: list[str]) -> str | None:
    """
    Správna odpoveď podľa názvu súboru: ki.png, moj_ki.png aj moj_ki_2.png -> "ki".

    Znak, ktorý model nepozná (napr. "ke" pri 10 znakoch), a súbor neznamy_1.png -> "neznámy".
    """
    match = re.match(r"[a-z]+", image_path.stem.lower().removeprefix(OWN_PREFIX))
    name = match.group() if match else ""
    if name in class_names:
        return name
    return UNKNOWN if name in CLASSES_49 or name == "neznamy" else None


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

    # Ktorý model sa má testovať: nechajte odkomentovaný jeden riadok, ostatné sa zistí samo
    #weights_path = BASE_DIR / "models/best_drop_0.2_batch_64_chan_32_augm_bNorm_epoch15/kuzushiji_cnn.pt"
    weights_path = BASE_DIR / "outputs/neznamy/kuzushiji_cnn_neznamy.pt"
    #weights_path = BASE_DIR.parent / "49-znakov/outputs/k49/kuzushiji49_cnn.pt"

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Nenašiel sa súbor s váhami: {weights_path}. Najprv spustite tréningový skript."
        )

    model = load_trained_model(weights_path, device)
    class_names = CLASS_NAMES[model.classifier[-1].out_features]
    print(f"Model: {weights_path.name} ({len(class_names)} tried)")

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
        BASE_DIR / "data/test/moj_ultimate_test.png"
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

        pred_label = class_names[top_idx.item()]
        confidence = top_prob.item() * 100.0
        # Model s 10 triedami nevie povedať "neznámy", preto pri ňom rozhoduje aj skóre
        score = logits.max().item()
        rejected = len(class_names) == 10 and score < MIN_SCORE
        if rejected:
            pred_label = UNKNOWN

        print(f"\nObrázok: {img_path.name}")
        if rejected:
            print(f"Predpoveď: {pred_label} (skóre {score:.2f} je pod minimom {MIN_SCORE})")
        else:
            print(f"Predpoveď: {pred_label} (istota: {confidence:.2f} %, skóre: {score:.2f})")

        # Top 3 najpravdepodobnejšie triedy
        top3_probs, top3_indices = torch.topk(probs, k=3)
        for rank, (p, idx) in enumerate(zip(top3_probs, top3_indices), start=1):
            print(f"  {rank}. {class_names[idx.item()]} – {p.item() * 100:.2f} %")

        results.append((x[0], top_idx.item()))
        titles.append(f"{img_path.stem}\nPred: {pred_label}" + ("" if pred_label == UNKNOWN else f" ({confidence:.1f}%)"))

        true_label = label_from_name(img_path, class_names)
        if true_label is None:
            print("  Názov súboru nezačína známym znakom, do úspešnosti sa nepočíta")
        else:
            scored.append((img_path, true_label, pred_label))

    print("\n=== Úspešnosť ===")
    print_score("Vlastné fotky", [row for row in scored if row[0].name.startswith(OWN_PREFIX)])
    print_score("Ostatné obrázky", [row for row in scored if not row[0].name.startswith(OWN_PREFIX)])

    if results:
        show_images(results, class_names, one_per_class=False, titles=titles, max_cols=8)
    else:
        print("Žiadny obrázok zo zoznamu custom_images sa nenašiel.")


if __name__ == "__main__":
    main()