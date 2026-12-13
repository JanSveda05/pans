# -*- coding: utf-8 -*-
import random
from pathlib import Path
import matplotlib.pyplot as plt


def show_images(
    dataset,
    class_names: list[str],
    n: int | None = None,
    save_path: Path | None = None,
    one_per_class: bool = True,
    titles: list[str] | None = None,
    max_cols: int = 5,
    show: bool = True,
    shuffle: bool = False,
) -> None:
    """
    Nakreslí obrázky do mriežky v jednom okne.

    dataset       - KMNIST, vlastný Dataset alebo obyčajný zoznam dvojíc (obrázok, číslo triedy)
    class_names   - názvy tried v poradí podľa ich čísel (10 alebo 49 znakov)
    n             - koľko obrázkov najviac ukázať (None = všetky)
    save_path     - kam obrázok uložiť (None = iba zobraziť)
    one_per_class - True = z každej triedy jeden, False = všetky po poradí
    titles        - vlastné nadpisy, jeden pre každý obrázok (None = názov triedy a index)
    max_cols      - najviac obrázkov v jednom riadku
    show          - False = neotvárať okno, iba uložiť (okno zastaví skript, kým ho nezavrieš)
    shuffle       - True = pri každom spustení iné náhodné obrázky, False = vždy tie isté
    """
    num_classes = len(class_names)
    order = list(range(len(dataset)))
    if shuffle:
        random.shuffle(order)

    if one_per_class:
        found: dict[int, int] = {}
        for idx in order:
            _, label = dataset[idx]
            cls_idx = int(label)
            if cls_idx not in found:
                found[cls_idx] = idx
            if len(found) == num_classes:
                break

        # Zoradíme podľa indexu triedy a prípadne obmedzíme na n
        ordered_classes = sorted(found.keys())
        if n is not None:
            ordered_classes = ordered_classes[:n]
        indices = [found[c] for c in ordered_classes]
    else:
        indices = order[:n]  # n = None znamená všetky

    total = len(indices)
    cols = min(total, max_cols)
    rows = (total + cols - 1) // cols
    width, height = 2.6 * cols, 2.8 * rows
    scale = min(1, 16 / width, 9 / height)  # aby sa okno zmestilo na obrazovku
    plt.figure(figsize=(width * scale, height * scale))

    for i, idx in enumerate(indices):
        x, y = dataset[idx]
        img = x[0].detach().cpu().numpy() * 0.5 + 0.5

        plt.subplot(rows, cols, i + 1)
        plt.imshow(img, cmap="gray")
        title = titles[idx] if titles is not None else f"{class_names[int(y)]} (idx {idx})"
        plt.title(title, fontsize=10)
        plt.axis("off")

    plt.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200)
    if show:
        plt.show()
    plt.close()