# Rozpoznávanie japonských znakov Kuzushiji pomocou CNN

Semestrálny projekt, v ktorom konvolučná neurónová sieť (CNN) v PyTorchi rozpoznáva ručne písané znaky hiragany v historickom písme **kuzushiji**. Vstupom je čiernobiely obrázok 28×28 pixelov, výstupom názov znaku.

Projekt má dve časti:

| Časť | Dataset | Počet tried | Presnosť na testovacej sade |
|---|---|---|---|
| [`cnn-train/10-znakov`](cnn-train/10-znakov) | Kuzushiji-MNIST | 10 | **96,54 %** |
| [`cnn-train/49-znakov`](cnn-train/49-znakov) | Kuzushiji-49 | 49 | **95,21 %** (vyvážená 94,50 %) |

Model pre 10 znakov sa dá vyskúšať aj na vlastných fotkách.

![Ukážka znakov z Kuzushiji-MNIST](cnn-train/10-znakov/outputs/sample_chars.png)

## Dataset

Oba datasety vytvorilo japonské centrum **CODH** (Center for Open Data in the Humanities) z naskenovaných historických kníh. Oficiálny zdroj je <https://github.com/rois-codh/kmnist>.

| | Kuzushiji-MNIST | Kuzushiji-49 |
|---|---|---|
| Trénovacie obrázky | 60 000 | 232 365 |
| Testovacie obrázky | 10 000 | 38 547 |
| Triedy | o, ki, su, tsu, na, ha, ma, ya, re, wo | 48 znakov hiragany a opakovacia značka ゝ (`iter`) |
| Vyváženosť | 6 000 trénovacích obrázkov na triedu | nevyvážený, 392 až 6 000 na triedu |

**Kuzushiji-MNIST** je priamo v repozitári (`cnn-train/10-znakov/data/KMNIST/raw`), netreba nič sťahovať.

**Kuzushiji-49** v repozitári nie je, lebo súbory `.npz` sú v `.gitignore`. Stiahnite tieto štyri súbory do `cnn-train/49-znakov/data/k49/`:

- [k49-train-imgs.npz](https://codh.rois.ac.jp/kmnist/dataset/k49/k49-train-imgs.npz) (63 MB)
- [k49-train-labels.npz](https://codh.rois.ac.jp/kmnist/dataset/k49/k49-train-labels.npz)
- [k49-test-imgs.npz](https://codh.rois.ac.jp/kmnist/dataset/k49/k49-test-imgs.npz) (11 MB)
- [k49-test-labels.npz](https://codh.rois.ac.jp/kmnist/dataset/k49/k49-test-labels.npz)

## Ako to funguje

1. **Príprava dát.** Trénovacia sada sa rozdelí na trénovaciu a validačnú časť (80/20 pri 10 znakoch, 90/10 pri 49) tak, aby pomer tried ostal rovnaký. Hodnoty pixelov sa normalizujú na rozsah −1 až 1. Trénovacie obrázky sa navyše náhodne pootáčajú a posúvajú (pri 49 znakoch aj zväčšujú a zmenšujú), aby sa sieť neučila konkrétne obrázky naspamäť.
2. **Sieť.** Konvolučné vrstvy hľadajú v obrázku ťahy a tvary, plne prepojené vrstvy z nich určia znak.
3. **Trénovanie.** Používa sa optimalizátor Adam (learning rate 0,001) a stratová funkcia cross-entropy. Po poslednej epoche sa vrátia váhy z epochy s najnižšou validačnou stratou.
4. **Vyhodnotenie.** Výsledný model sa otestuje na testovacej sade, ktorú pri trénovaní nevidel. Skript uloží graf učenia a maticu zámen (confusion matrix) a vypíše najčastejšie zámeny.

| | 10 znakov | 49 znakov |
|---|---|---|
| Konvolučné vrstvy (kanály) | 32 → 64 | 32 → 64 → 128 |
| Po každej konvolúcii | BatchNorm, ReLU, MaxPool | BatchNorm, ReLU, MaxPool (po tretej už bez MaxPool) |
| Klasifikátor | 128 neurónov, dropout 0,2, 10 výstupov | 128 neurónov, dropout 0,25, 49 výstupov |
| Veľkosť dávky | 64 | 128 |
| Počet epoch pre uvedený výsledok | 15 | 15 |

Pri 49 znakoch sledujeme aj **vyváženú presnosť** (balanced accuracy), teda priemer presností jednotlivých tried. Triedy nie sú rovnako veľké a bežná presnosť by zakryla chyby pri zriedkavých znakoch. Tretia konvolučná vrstva zvýšila presnosť z 90,72 % na 95,21 %.

### Vlastné fotky a neznáme znaky

Skript `convert_photo.py` upraví fotku do podoby, akú sieť pozná z datasetu: potlačí tiene, oddelí znak od papiera, oreže ho, zosilní tenké ťahy a zmenší na 28×28 (biely znak na čiernom pozadí).

Sieť by inak každému obrázku priradila jeden z 10 znakov, aj keby na ňom bolo niečo iné. Preto `testing_custom.py` porovná najvyššie skóre siete s prahom zo súboru `min_score.json`, a ak je nižšie, odpovie **„neznámy“**. Prah je zvolený tak, aby bolo makro F1 čo najvyššie na zmesi testovacích obrázkov Kuzushiji-MNIST a rovnakého počtu iných znakov z Kuzushiji-49. Dosiahnuté F1 je 0,85.

## Spustenie

Potrebný je Python 3.10 alebo novší. Ak je dostupná grafická karta s CUDA, skripty ju použijú automaticky, inak bežia na procesore.

```bash
pip install torch torchvision numpy pandas matplotlib scikit-learn scipy pillow
```

Skripty sa dajú spustiť z ľubovoľného priečinka.

### 10 znakov

```bash
python cnn-train/10-znakov/dataset.py           # ukážka znakov z datasetu
python cnn-train/10-znakov/kuzushiji-MNIST.py   # trénovanie a vyhodnotenie
```

Grafy a váhy modelu (`kuzushiji_cnn.pt`) sa uložia do `cnn-train/10-znakov/outputs/`.

### 49 znakov

```bash
python cnn-train/49-znakov/kuzushiji-49_preview.py   # počty obrázkov v triedach
python cnn-train/49-znakov/dataset.py                # ukážka znakov z datasetu
python cnn-train/49-znakov/kuzushiji-49.py           # trénovanie a vyhodnotenie
```

V `kuzushiji-49.py` je nastavené `EPOCHS = 1` na rýchle vyskúšanie. Pre výsledok z tabuľky ho zmeňte na 15. Grafy sa uložia do `cnn-train/49-znakov/outputs/k49/`, váhy tohto modelu sa neukladajú.

### Vlastné fotky

Váhy modelu (`.pt`) nie sú v repozitári, preto treba model pre 10 znakov najprv natrénovať.

1. Skopírujte `outputs/kuzushiji_cnn.pt` do `models/best_drop_0.2_batch_64_chan_32_augm_bNorm_epoch15/` (oboje v `cnn-train/10-znakov/`).
2. Prah v `min_score.json` platí len pre konkrétne váhy. Pre nový model ho prepočítajte tak, že v `testing_custom.py` pri prvom spustení odkomentujete riadok `find_min_score(model, device)`. Potrebné sú na to testovacie súbory Kuzushiji-49 (vyššie) a v `cnn-train/10-znakov/data/KMNIST/` aj [kmnist-test-imgs.npz](https://codh.rois.ac.jp/kmnist/dataset/kmnist/kmnist-test-imgs.npz) a [kmnist-test-labels.npz](https://codh.rois.ac.jp/kmnist/dataset/kmnist/kmnist-test-labels.npz).
3. Vložte fotky do `cnn-train/10-znakov/data/foto/`, na každej jeden znak. Pomenujte ich podľa znaku, napr. `ki.jpg` alebo `ki_2.jpg`, lebo z názvu sa počíta úspešnosť.
4. Spustite `python cnn-train/10-znakov/convert_photo.py`. Upravené obrázky sa uložia do `data/test/` s predponou `moj_`.
5. Vypísané riadky doplňte do zoznamu `custom_images` v `testing_custom.py` a spustite `python cnn-train/10-znakov/testing_custom.py`.

## Štruktúra repozitára

```text
cnn-train/
├── 10-znakov/
│   ├── kuzushiji-MNIST.py        trénovanie a vyhodnotenie
│   ├── convert_photo.py          prevod vlastnej fotky na obrázok 28×28
│   ├── testing_custom.py         rozpoznanie vlastných obrázkov
│   ├── dataset.py                ukážka znakov z datasetu
│   ├── dataset_preview.py        pomocná funkcia na kreslenie obrázkov
│   ├── data/                     dataset, vlastné fotky (foto) a testovacie obrázky (test)
│   ├── models/                   výsledky vyskúšaných nastavení
│   └── outputs/                  výstupy posledného trénovania
└── 49-znakov/
    ├── kuzushiji-49.py           trénovanie a vyhodnotenie
    ├── kuzushiji-49_preview.py   štatistika datasetu
    ├── dataset.py                ukážka znakov z datasetu
    ├── dataset_preview.py        pomocná funkcia na kreslenie obrázkov
    ├── data/k49/                 sem patria stiahnuté súbory .npz
    ├── models/                   výsledky vyskúšaných nastavení
    └── outputs/k49/              výstupy posledného trénovania
```

## Licencia a citácia datasetu

Datasety sú pod licenciou [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/):

> "KMNIST Dataset" (created by CODH), adapted from "Kuzushiji Dataset" (created by NIJL and others), doi:10.20676/00000341

Článok k datasetom: Tarin Clanuwat et al., *Deep Learning for Classical Japanese Literature*, 2018, [arXiv:1812.01718](https://arxiv.org/abs/1812.01718).
