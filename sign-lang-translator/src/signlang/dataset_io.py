import os
import glob
import numpy as np

def load_dataset(root_dir: str):
    X_list, y_list = [], []
    classes = []

    for cls in sorted(os.listdir(root_dir)):
        cls_dir = os.path.join(root_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        classes.append(cls)
        for f in sorted(glob.glob(os.path.join(cls_dir, "*.npz"))):
            try:
                data = np.load(f, allow_pickle=False)
                feat = data["features"]  # (T, F)
                label = cls
                X_list.append(feat.astype(np.float32))
                y_list.append(label)
            except Exception as e:
                print(f"No pude leer {f}: {e}")

    if not X_list:
        raise RuntimeError("No se encontraron muestras en el dataset.")

    X = np.stack(X_list, axis=0)  # (N, T, F)
    labels = sorted(list(set(y_list)))
    cls_to_idx = {c: i for i, c in enumerate(labels)}
    y = np.array([cls_to_idx[s] for s in y_list], dtype=np.int32)
    return X, y, labels


def train_val_split(X, y, val_ratio: float = 0.2, seed: int = 123):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X))
    rng.shuffle(idx)
    n_val = int(len(X) * val_ratio)
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    return (X[train_idx], y[train_idx]), (X[val_idx], y[val_idx])


def standardize_train(X_train, X_val):
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True) + 1e-6
    X_train_n = (X_train - mean) / std
    X_val_n = (X_val - mean) / std
    return X_train_n, X_val_n, mean, std
