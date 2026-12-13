# -*- coding: utf-8 -*-
"""
Prevod fotky ručne napísaného znaku na obrázok, aký pozná sieť (28x28, biely znak na čiernom).

Použitie:
    1. fotky (jeden znak na fotku) vložte do data/foto/ a pomenujte ich podľa znaku,
       napr. ki.jpg, ki_2.jpg (podľa názvu sa počíta úspešnosť)
    2. spustite tento skript, výsledky uloží do data/test/ ako moj_<názov fotky>.png
    3. vypísané riadky doplňte do custom_images v testing_custom.py a spustite ho
"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy import ndimage
import torchvision.transforms as transforms

from dataset_preview import show_images

BASE_DIR = Path(__file__).resolve().parent

IMAGE_SIZE = 28
STROKE_WIDTH = 2.9  # typická hrúbka ťahu v KMNIST (v pixeloch)


def convert_photo(
    photo_path: Path,
    save_path: Path | None = None,
    stroke_width: float = STROKE_WIDTH,
    dark_ink: bool | None = None,
) -> Image.Image:
    """
    Prevedie fotku jedného znaku na obrázok 28x28 v štýle KMNIST.

    photo_path   - cesta k fotke (JPG, PNG...)
    save_path    - kam výsledok uložiť (None = iba vrátiť)
    stroke_width - na akú hrúbku zosilniť tenké ťahy (v pixeloch výsledku)
    dark_ink     - True = tmavý znak na svetlom, False = svetlý na tmavom, None = zistiť automaticky
    """
    # Otočenie podľa údajov z mobilu, odtiene sivej, zmenšenie kvôli rýchlosti
    img = ImageOps.exif_transpose(Image.open(photo_path)).convert("RGBA")
    img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert("L")
    img.thumbnail((800, 800))
    gray = np.asarray(img, dtype=np.float32)

    if dark_ink is None:
        # Väčšinu fotky tvorí papier, takže medián je jeho jas
        low, high = np.percentile(gray, [0.5, 99.5])
        dark_ink = np.median(gray) > (low + high) / 2
    if not dark_ink:
        gray = 255 - gray

    # Odhad jasu prázdneho papiera na každom mieste, aby neprekážali tiene
    small = img.resize((max(1, img.width // 4), max(1, img.height // 4)))
    small = np.asarray(small, dtype=np.float32)
    if not dark_ink:
        small = 255 - small
    background = ndimage.grey_closing(small, size=max(3, max(small.shape) // 5), mode="nearest")
    background = ndimage.gaussian_filter(background, 5)
    background = np.asarray(Image.fromarray(background).resize(img.size, Image.Resampling.BILINEAR))

    # Atrament = o koľko je miesto tmavšie než papier
    ink = ndimage.gaussian_filter(np.clip(background - gray, 0, None), 1)
    strongest = np.sort(ink, axis=None)[-max(1, ink.size // 500):].mean()
    if strongest < 25:
        raise ValueError("na fotke sa nenašiel dostatočne výrazný znak")
    mask = ink > 0.45 * strongest

    # Odstránenie bodiek a nečistôt, ktoré sú oproti znaku zanedbateľné
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    areas = ndimage.sum(mask, labels, range(1, count + 1))
    mask = np.isin(labels, np.flatnonzero(areas >= 0.015 * areas.max()) + 1)
    mask = _crop(mask)

    # Zosilnenie tenkých ťahov, inak by sa pri zmenšení na 28x28 stratili
    current = 4 * ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1][mask].mean()
    ratio = stroke_width / IMAGE_SIZE
    grow = (ratio * max(mask.shape) - current) / (2 * (1 - ratio))
    if grow > 0:
        mask = np.pad(mask, int(grow) + 2)
        mask = _crop(ndimage.distance_transform_edt(~mask) <= grow)

    # Doplnenie na štvorec (znak v strede, bez deformácie) a zmenšenie
    height, width = mask.shape
    side = max(height, width)
    square = np.zeros((side, side), dtype=np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    square[top:top + height, left:left + width] = mask * 255
    result = Image.fromarray(square).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        result.save(save_path)
    return result


def _crop(mask: np.ndarray) -> np.ndarray:
    """Oreže prázdne okraje okolo znaku."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    return mask[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def main() -> None:
    photo_dir = BASE_DIR / "data/foto"
    test_dir = BASE_DIR / "data/test"
    photo_dir.mkdir(parents=True, exist_ok=True)

    photos = sorted(p for p in photo_dir.iterdir() if p.is_file())
    if not photos:
        print(f"Priečinok je prázdny, vložte doň fotky znakov: {photo_dir}")
        return

    to_tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    results, names = [], []

    for photo_path in photos:
        # Predpona moj_ zabráni prepísaniu obrázkov, ktoré už v data/test sú
        save_path = test_dir / f"moj_{photo_path.stem}.png"
        try:
            result = convert_photo(photo_path, save_path)
        except UnidentifiedImageError:
            print(f"Preskakujem {photo_path.name}: neznámy formát, uložte fotku ako JPG alebo PNG")
            continue
        except ValueError as error:
            print(f"Preskakujem {photo_path.name}: {error}")
            continue
        results.append((to_tensor(result), 0))
        names.append(save_path.name)

    if results:
        print("\nDoplňte do custom_images v testing_custom.py (ak tam ešte nie sú):")
        for name in names:
            print(f'        BASE_DIR / "data/test/{name}",')
        show_images(results, class_names=[], one_per_class=False, titles=names)


if __name__ == "__main__":
    main()
