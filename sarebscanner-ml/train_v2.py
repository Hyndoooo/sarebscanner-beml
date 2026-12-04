"""
Pelatihan KNN-PSO versi 2 (k >= 5).

Menjalankan:
    python train_v2.py
    python train_v2.py --particles 8 --iters 10 --folds 3     # cepat (uji coba)

Prasyarat: dataset/processed/features.csv dan labels.csv (dari extract_features.py).

Keluaran:
    models/knn_pso_v2.joblib
    models/model_meta_v2.json
    outputs/evaluation/v2_*.csv, outputs/optimization/pso_history_v2.csv

Aturan: data uji dipakai SATU KALI untuk evaluasi akhir. Model tidak dilatih
ulang setelah melihat hasil uji.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neighbors import NearestNeighbors

from src.knn_pso_v2 import (
    CLASS_NAMES, PSO, RANDOM_STATE, TEST_SIZE,
    build_pipeline, decode, load_data, make_fitness, split_data,
)

MODELS_DIR = Path("models")
EVAL_DIR = Path("outputs/evaluation")
OPT_DIR = Path("outputs/optimization")

MODEL_NAME = "KNN-PSO-v2"
OOD_MARGIN = 1.5  # ambang penolakan = jarak acuan x margin (bisa diubah di JSON)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--particles", type=int, default=20)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-select", type=int, default=20)
    ap.add_argument("--features", default="dataset/processed/features.csv")
    ap.add_argument("--labels", default="dataset/processed/labels.csv")
    args = ap.parse_args()

    for d in (MODELS_DIR, EVAL_DIR, OPT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("SAREBSCANNER - TRAINING KNN-PSO v2 (k >= 5)")
    print("=" * 60)

    paths, X, y, names = load_data(args.features, args.labels)
    print(f"Gambar: {len(X)}   Fitur: {len(names)}")
    print(y.value_counts().sort_index().rename(CLASS_NAMES).to_string())

    X_tr, X_te, y_tr, y_te, p_tr, p_te = split_data(X, y, paths)
    print(f"\nLatih: {len(X_tr)}   Uji: {len(X_te)}")

    # ---------------- Baseline (pembanding) ----------------
    base = build_pipeline(5, "uniform", "euclidean").fit(X_tr, y_tr)
    base_pred = base.predict(X_te)
    base_acc = accuracy_score(y_te, base_pred)
    base_f1 = f1_score(y_te, base_pred, average="macro")

    # ---------------- PSO ----------------
    print("\n========== OPTIMASI PSO ==========")
    n_features = len(names)
    fitness = make_fitness(X_tr, y_tr, args.n_select, args.folds)
    pso = PSO(dim=n_features + 3, n_particles=args.particles, n_iter=args.iters)
    best_x, best_f, history = pso.run(fitness)
    params = decode(best_x, n_features, args.n_select)
    selected = [names[i] for i in params["feature_idx"]]

    print(f"\nF1-macro CV terbaik : {best_f:.4f}")
    print(f"k / bobot / metrik  : {params['k']} / {params['weights']} / {params['metric']}")
    print(f"Fitur terpilih      : {len(selected)}/{n_features}")

    pd.DataFrame(history).to_csv(OPT_DIR / "pso_history_v2.csv", index=False)

    # ---------------- Model akhir ----------------
    model = build_pipeline(params["k"], params["weights"], params["metric"])
    model.fit(X_tr[selected], y_tr)

    pred = model.predict(X_te[selected])
    acc = float(accuracy_score(y_te, pred))
    f1 = float(f1_score(y_te, pred, average="macro"))
    labels = [0, 1, 2]
    target_names = [CLASS_NAMES[i] for i in labels]

    report = classification_report(y_te, pred, labels=labels,
                                   target_names=target_names, output_dict=True,
                                   zero_division=0)
    matrix = confusion_matrix(y_te, pred, labels=labels)

    pd.DataFrame(report).transpose().to_csv(EVAL_DIR / "v2_classification_report.csv",
                                            encoding="utf-8-sig")
    pd.DataFrame(matrix, index=target_names, columns=target_names).to_csv(
        EVAL_DIR / "v2_confusion_matrix.csv", encoding="utf-8-sig")

    print("\n========== EVALUASI (DATA UJI) ==========")
    print(f"KNN baseline (51 fitur, k=5)  acc={base_acc:.4f}  f1={base_f1:.4f}")
    print(f"KNN-PSO v2                    acc={acc:.4f}  f1={f1:.4f}")
    print(pd.DataFrame(matrix, index=target_names, columns=target_names).to_string())

    # ---------------- Kalibrasi ambang "bukan beras" ----------------
    # Jarak ke tetangga terdekat pada ruang fitur terpilih yang sudah diskalakan.
    z_tr = model[:-1].transform(X_tr[selected])
    z_te = model[:-1].transform(X_te[selected])
    nn = NearestNeighbors(n_neighbors=2, metric=params["metric"]).fit(z_tr)
    d_loo = nn.kneighbors(z_tr)[0][:, 1]                       # tanpa dirinya sendiri
    d_test = model.named_steps["knn"].kneighbors(z_te, n_neighbors=1)[0][:, 0]

    reference = float(max(np.percentile(d_loo, 99), np.percentile(d_test, 99)))
    ood = {
        "metric": params["metric"],
        "train_loo_p50": float(np.percentile(d_loo, 50)),
        "train_loo_p99": float(np.percentile(d_loo, 99)),
        "test_p50": float(np.percentile(d_test, 50)),
        "test_p99": float(np.percentile(d_test, 99)),
        "reference_distance": reference,
        "margin": OOD_MARGIN,
        "threshold": reference * OOD_MARGIN,
    }
    print(f"\nAmbang jarak 'bukan beras': {ood['threshold']:.3f} "
          f"(acuan {reference:.3f} x margin {OOD_MARGIN})")

    # ---------------- Simpan ----------------
    joblib.dump(model, MODELS_DIR / "knn_pso_v2.joblib")

    meta = {
        "model_name": MODEL_NAME,
        "algorithm": "KNN-PSO",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        "total_features": n_features,
        "selected_feature_count": len(selected),
        "selected_features": selected,
        "knn_parameters": {"n_neighbors": params["k"], "weights": params["weights"],
                           "metric": params["metric"]},
        "pso": {"particles": args.particles, "iterations": args.iters,
                "cv_folds": args.folds, "best_cv_f1_macro": best_f},
        "split": {"test_size": TEST_SIZE, "random_state": RANDOM_STATE,
                  "n_train": int(len(X_tr)), "n_test": int(len(X_te))},
        "metrics_test": {"accuracy": acc, "f1_macro": f1,
                         "baseline_accuracy": float(base_acc),
                         "baseline_f1_macro": float(base_f1)},
        "ood": ood,
    }
    with open(MODELS_DIR / "model_meta_v2.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("\nTersimpan: models/knn_pso_v2.joblib, models/model_meta_v2.json")
    print("Langkah berikutnya: python train_recommender.py")


if __name__ == "__main__":
    main()
