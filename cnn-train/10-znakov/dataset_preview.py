# -*- coding: utf-8 -*-
from pathlib import Path
import matplotlib.pyplot as plt

CLASS_NAMES = ["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"]


def show_images(
    dataset,
    n: int | None = None,
    class_names: list[str] = CLASS_NAMES,
    save_path: Path | None = None,
    one_per_class: bool = True,
) -> None:
    num_classes = len(class_names)

    if one_per_class:
        found: dict[int, int] = {}
        for idx in range(len(dataset)):
            _, label = dataset[idx]
            cls_idx = int(label)
            if cls_idx not in found:
                found[cls_idx] = idx
            if len(found) == num_classes:
                break

        # Zoradíme podľa indexu triedy 0..9 a prípadne obmedzíme na n
        ordered_classes = sorted(found.keys())
        if n is not None:
            ordered_classes = ordered_classes[:n]
        indices = [found[c] for c in ordered_classes]
    else:
        count = len(dataset) if n is None else min(n, len(dataset))
        indices = list(range(count))

    total = len(indices)
    cols = min(total, 5)
    rows = (total + cols - 1) // cols
    plt.figure(figsize=(2.6 * cols, 2.8 * rows))

    for i, idx in enumerate(indices):
        x, y = dataset[idx]
        img = x[0].detach().cpu().numpy() * 0.5 + 0.5

        plt.subplot(rows, cols, i + 1)
        plt.imshow(img, cmap="gray")
        plt.title(f"{class_names[int(y)]} (idx {idx})", fontsize=10)
        plt.axis("off")

    plt.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200)
    plt.show()