# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import TensorDataset
from dataset_preview import show_images

# Poradie podľa k49_classmap.csv, posledná trieda je opakovacia značka (ゝ)
CLASS_NAMES = [
    "a", "i", "u", "e", "o", "ka", "ki", "ku", "ke", "ko",
    "sa", "shi", "su", "se", "so", "ta", "chi", "tsu", "te", "to",
    "na", "ni", "nu", "ne", "no", "ha", "hi", "fu", "he", "ho",
    "ma", "mi", "mu", "me", "mo", "ya", "yu", "yo",
    "ra", "ri", "ru", "re", "ro", "wa", "wi", "we", "wo", "n", "iter",
]


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data/k49"
    out_dir = base_dir / "outputs/k49"

    # K49 nie je v torchvision, preto sa načíta priamo z .npz súborov
    images = np.load(data_dir / "k49-train-imgs.npz")["arr_0"]
    labels = np.load(data_dir / "k49-train-labels.npz")["arr_0"]
    train_dataset = TensorDataset(torch.from_numpy(images).unsqueeze(1), torch.from_numpy(labels))

    # Z každého znaku jeden obrázok
    show_images(train_dataset, CLASS_NAMES, max_cols=10, save_path=out_dir / "sample_chars.png")


if __name__ == "__main__":
    main()
