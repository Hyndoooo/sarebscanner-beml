
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from src.pso_optimizer import PSOKNNOptimizer
from src.feature_selection import get_selected_feature_names
from src.knn_classifier import create_knn_model
from src.evaluation import evaluate_model


# =========================================================
# KONFIGURASI
# =========================================================

FEATURES_PATH = Path("dataset/processed/features.csv")
LABELS_PATH = Path("dataset/processed/labels.csv")

MODELS_DIR = Path("models")
OUTPUT_DIR = Path("outputs/evaluation")
OPTIMIZATION_DIR = Path("outputs/optimization")
CONFUSION_DIR = Path("outputs/confusion_matrix")

RANDOM_STATE = 42
TEST_SIZE = 0.20

CLASS_NAMES = [
    "Bagus",
    "Sedang",
    "Kurang Baik",
]


def save_evaluation(name, model, X_test, y_test):
    metrics, report, matrix = evaluate_model(
        model,
        X_test,
        y_test,
    )

    print(f"\n========== EVALUASI {name} ==========")

    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.4f}")

    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(
        OUTPUT_DIR / f"{name.lower()}_classification_report.csv",
        encoding="utf-8-sig",
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )

    matrix_df.to_csv(
        CONFUSION_DIR / f"{name.lower()}_confusion_matrix.csv",
        encoding="utf-8-sig",
    )

    return metrics


def main():
    print("=" * 60)
    print("SAREBSCANNER - TRAINING KNN DAN KNN-PSO")
    print("=" * 60)

    # Membuat folder output.
    for folder in [
        MODELS_DIR,
        OUTPUT_DIR,
        OPTIMIZATION_DIR,
        CONFUSION_DIR,
    ]:
        folder.mkdir(parents=True, exist_ok=True)

    # =====================================================
    # 1. MEMBACA DATA
    # =====================================================

    print("\n========== MEMUAT DATA FITUR ==========")

    if not FEATURES_PATH.exists() or not LABELS_PATH.exists():
        raise FileNotFoundError(
            "features.csv atau labels.csv tidak ditemukan. "
            "Jalankan python extract_features.py terlebih dahulu."
        )

    features_df = pd.read_csv(FEATURES_PATH)
    labels_df = pd.read_csv(LABELS_PATH)

    # Gabungkan berdasarkan image_path agar urutan data aman.
    data = pd.merge(
        features_df,
        labels_df[["image_path", "label_id"]],
        on="image_path",
        how="inner",
        validate="one_to_one",
    )

    feature_names = [
        column
        for column in features_df.columns
        if column != "image_path"
    ]

    if len(feature_names) != 51:
        raise ValueError(
            f"Seharusnya ada 51 fitur, ditemukan {len(feature_names)}"
        )

    if data.empty:
        raise ValueError("Tidak ada data yang berhasil digabungkan.")

    X = data[feature_names].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    y = data["label_id"].astype(int)

    if y.isna().any():
        raise ValueError("Label mengandung nilai kosong.")

    if set(y.unique()) != {0, 1, 2}:
        raise ValueError(
            f"Label harus 0, 1, 2. Ditemukan: {sorted(y.unique())}"
        )

    print(f"Jumlah gambar : {len(data)}")
    print(f"Jumlah fitur  : {len(feature_names)}")
    print("\nDistribusi kelas:")
    print(y.value_counts().sort_index())

    # =====================================================
    # 2. TRAIN-TEST SPLIT
    # =====================================================

    print("\n========== PEMBAGIAN DATASET ==========")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"Data training: {len(X_train)}")
    print(f"Data testing : {len(X_test)}")

    # =====================================================
    # 3. KNN BASELINE
    # =====================================================

    print("\n========== TRAINING KNN BASELINE ==========")

    baseline_model = create_knn_model(
        n_neighbors=3,
        weights="uniform",
        metric="euclidean",
    )

    baseline_model.fit(X_train, y_train)

    joblib.dump(
        baseline_model,
        MODELS_DIR / "knn_baseline.joblib",
    )

    baseline_metrics = save_evaluation(
        "KNN_Baseline",
        baseline_model,
        X_test,
        y_test,
    )

    # =====================================================
    # 4. OPTIMASI PSO
    # =====================================================

    print("\n========== OPTIMASI PSO ==========")

    optimizer = PSOKNNOptimizer(
        n_particles=8,
        max_iter=10,
        cv=3,
        random_state=RANDOM_STATE,
    )

    result = optimizer.optimize(
        X_train.to_numpy(dtype=np.float64),
        y_train.to_numpy(),
    )

    selected_features = get_selected_feature_names(
        feature_names,
        result["selected_features"],
    )

    print("\n========== HASIL OPTIMASI PSO ==========")
    print(f"Fitness terbaik : {result['best_fitness']:.5f}")
    print(f"Fitur terpilih  : {len(selected_features)}/51")
    print(f"Parameter KNN   : {result['params']}")

    # Simpan riwayat optimasi.
    pd.DataFrame(result["history"]).to_csv(
        OPTIMIZATION_DIR / "pso_history.csv",
        index=False,
    )

    # =====================================================
    # 5. TRAINING KNN-PSO
    # =====================================================

    print("\n========== TRAINING KNN-PSO ==========")

    X_train_selected = X_train[selected_features]
    X_test_selected = X_test[selected_features]

    pso_model = create_knn_model(
        n_neighbors=result["params"]["n_neighbors"],
        weights=result["params"]["weights"],
        metric=result["params"]["metric"],
    )

    pso_model.fit(
        X_train_selected,
        y_train,
    )

    joblib.dump(
        pso_model,
        MODELS_DIR / "knn_pso.joblib",
    )

    # Simpan scaler yang sudah dilatih dari data training.
    joblib.dump(
        pso_model.named_steps["scaler"],
        MODELS_DIR / "scaler.joblib",
    )

    pso_metrics = save_evaluation(
        "KNN_PSO",
        pso_model,
        X_test_selected,
        y_test,
    )

    # =====================================================
    # 6. SIMPAN KONFIGURASI MODEL
    # =====================================================

    feature_config = {
        "model_name": "KNN-PSO",
        "class_names": {
            "0": "Bagus",
            "1": "Sedang",
            "2": "Kurang Baik",
        },
        "total_features": 51,
        "selected_feature_count": len(selected_features),
        "selected_features": selected_features,
        "knn_parameters": result["params"],
        "pso_best_cv_f1_macro": result["best_fitness"],
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
    }

    with open(
        MODELS_DIR / "feature_config.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            feature_config,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # =====================================================
    # 7. PERBANDINGAN MODEL
    # =====================================================

    comparison = pd.DataFrame([
        {
            "model": "KNN Baseline",
            **baseline_metrics,
        },
        {
            "model": "KNN-PSO",
            **pso_metrics,
        },
    ])

    comparison.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False,
    )

    print("\n========== PERBANDINGAN MODEL ==========")
    print(comparison.to_string(index=False))

    print("\n========================================")
    print("TRAINING DAN EVALUASI SELESAI")
    print("========================================")

    print("\nModel tersimpan:")
    print("- models/knn_baseline.joblib")
    print("- models/knn_pso.joblib")
    print("- models/scaler.joblib")
    print("- models/feature_config.json")

    print("\nHasil evaluasi:")
    print("- outputs/evaluation/model_comparison.csv")
    print("- outputs/evaluation/")
    print("- outputs/confusion_matrix/")
    print("- outputs/optimization/pso_history.csv")


if __name__ == "__main__":
    main()
