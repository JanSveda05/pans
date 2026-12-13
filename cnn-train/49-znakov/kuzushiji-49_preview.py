from pathlib import Path
import numpy as np
import pandas as pd

# Cesty sú od priečinka, v ktorom leží skript, nech sa spúšťa odkiaľkoľvek
BASE_DIR = Path(__file__).resolve().parent
data_dir = BASE_DIR / "data/k49"

X_train = np.load(data_dir / "k49-train-imgs.npz")["arr_0"]
y_train = np.load(data_dir / "k49-train-labels.npz")["arr_0"]
X_test = np.load(data_dir / "k49-test-imgs.npz")["arr_0"]
y_test = np.load(data_dir / "k49-test-labels.npz")["arr_0"]

print(f"Train imgs: {X_train.shape}, dtype: {X_train.dtype}, labels: {y_train.shape}")
print(f"Test  imgs: {X_test.shape}, dtype: {X_test.dtype}, labels: {y_test.shape}")

unique_classes, train_counts = np.unique(y_train, return_counts=True)
_, test_counts = np.unique(y_test, return_counts=True)
print(f"Počet unikátnych tried v train: {len(unique_classes)} (min: {unique_classes.min()}, max: {unique_classes.max()})")

df_counts = pd.DataFrame({
    "class_idx": unique_classes,
    "train_count": train_counts,
    "test_count": test_counts,
})

classmap_path = data_dir / "k49_classmap.csv"
if classmap_path.exists():
    classmap = pd.read_csv(classmap_path)
    print("\nStĺpce v k49_classmap.csv:", list(classmap.columns))
    print(classmap.head(5))
    # Ak má classmap stĺpec 'index' (alebo podobný), vieme ho spojiť:
    if "index" in classmap.columns:
        df_counts = df_counts.merge(classmap, left_on="class_idx", right_on="index", how="left")



df_counts = df_counts.sort_values("train_count", ascending=False).reset_index(drop=True)

full_classes = df_counts[(df_counts["train_count"] == 6000) & (df_counts["test_count"] == 1000)]
incomplete_classes = df_counts[~((df_counts["train_count"] == 6000) & (df_counts["test_count"] == 1000))]

print(f"Plné triedy: {len(full_classes)}")
print(f"Nekompletné triedy: {len(incomplete_classes)}")
print("\nNekompletné triedy zoradené podľa train_count:")
print(incomplete_classes.sort_values("train_count").to_string(index=False))

print("\nTop 10 najpočetnejších tried (train):")
print(df_counts.head(10).to_string(index=False))

print("\nTop 10 najmenej početných tried (train):")
print(df_counts.tail(10).to_string(index=False))

print("\nŠtatistika počtov vzoriek na triedu (train):")
print(df_counts["train_count"].describe())