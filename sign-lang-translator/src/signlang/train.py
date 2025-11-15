import os
import argparse
import json
import numpy as np
from tensorflow import keras

from .dataset_io import load_dataset, train_val_split, standardize_train
from .model_def import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="dataset")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--model_out", default="models/signseq_v1")
    ap.add_argument("--patience", type=int, default=8)
    args = ap.parse_args()

    X, y, labels = load_dataset(args.data_dir)
    (Xtr, ytr), (Xva, yva) = train_val_split(X, y, val_ratio=args.val_ratio)
    Xtr, Xva, mean, std = standardize_train(Xtr, Xva)

    T, F = Xtr.shape[1], Xtr.shape[2]
    n_classes = len(labels)
    print(f"[INFO] N={len(X)} | T={T} | F={F} | clases={labels}")

    model = build_model(T, F, n_classes)
    model.summary()

    os.makedirs(args.model_out, exist_ok=True)

    cbs = [
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_accuracy",
            factor=0.5,
            patience=max(2, args.patience // 2),
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            os.path.join(args.model_out, "best.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(
            os.path.join(args.model_out, "training_log.csv")
        ),
    ]

    hist = model.fit(
        Xtr,
        ytr,
        validation_data=(Xva, yva),
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        callbacks=cbs,
    )

    # Guardados para inferencia
    model.save(os.path.join(args.model_out, "final.keras"))
    with open(
        os.path.join(args.model_out, "label_map.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump({"labels": labels}, f, ensure_ascii=False, indent=2)
    np.save(os.path.join(args.model_out, "feat_mean.npy"), mean)
    np.save(os.path.join(args.model_out, "feat_std.npy"), std)

    print("Modelo y artefactos guardados en:", args.model_out)


if __name__ == "__main__":
    main()
