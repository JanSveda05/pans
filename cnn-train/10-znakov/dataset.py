# -*- coding: utf-8 -*-
from pathlib import Path
import torchvision
import torchvision.transforms as transforms
from dataset_preview import show_images


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"
    out_dir = base_dir / "outputs"

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    train_dataset = torchvision.datasets.KMNIST(
        root=data_dir, train=True, download=False, transform=transform
    )

    show_images(train_dataset, train_dataset.classes, n=10, one_per_class=True, max_cols=5, shuffle=True,
                save_path=out_dir / "sample_chars.png")


if __name__ == "__main__":
    main()