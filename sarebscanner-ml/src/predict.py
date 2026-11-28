
import json
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import preprocess_image
from src.segmentation import segment_image
from src.feature_extraction import extract_features


# ============================================================
# KONFIGURASI PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "knn_pso.joblib"
CONFIG_PATH = PROJECT_ROOT / "models" / "feature_config.json"

CLASS_NAMES = {
    0: "Bagus",
    1: "Sedang",
    2: "Kurang Baik",
}


# ============================================================
# LOAD MODEL DAN KONFIGURASI
# ============================================================

@lru_cache(maxsize=1)
def load_model():
    """
    Memuat model KNN-PSO yang sudah dilatih.
    Model berupa Pipeline:
    Imputer -> StandardScaler -> KNN.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    return model


@lru_cache(maxsize=1)
def load_feature_config():
    """
    Membaca konfigurasi fitur hasil optimasi PSO.
    """

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Konfigurasi fitur tidak ditemukan: {CONFIG_PATH}"
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    # Mendukung beberapa kemungkinan nama key.
    selected_features = (
        config.get("selected_features")
        or config.get("selected_feature_names")
    )

    if not selected_features:
        raise ValueError(
            "Daftar fitur terpilih tidak ditemukan "
            "di feature_config.json."
        )

    if not isinstance(selected_features, list):
        raise ValueError(
            "selected_features harus berupa list."
        )

    return selected_features


# ============================================================
# EKSTRAKSI FITUR GAMBAR
# ============================================================

def extract_image_features(image_path):
    """
    Menjalankan preprocessing, segmentasi,
    dan ekstraksi 51 fitur pada satu gambar.
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Gambar tidak ditemukan: {image_path}"
        )

    # 1. Preprocessing
    original_rgb, enhanced_rgb = preprocess_image(
        str(image_path)
    )

    # 2. Segmentasi
    mask, segmented_rgb, edges = segment_image(
        enhanced_rgb
    )

    # 3. Ekstraksi fitur
    features = extract_features(
        segmented_rgb,
        mask,
        edges
    )

    if not isinstance(features, dict):
        raise TypeError(
            "extract_features() harus menghasilkan dictionary."
        )

    return features


# ============================================================
# PREDIKSI KUALITAS BERAS
# ============================================================

def predict_image(image_path):
    """
    Prediksi kualitas beras menggunakan model KNN-PSO.

    Returns:
        Dictionary berisi:
        - image_path
        - label_id
        - quality
        - confidence
        - probabilities
        - selected_feature_count
    """

    # 1. Memuat model
    model = load_model()

    # 2. Memuat daftar 27 fitur terpilih
    selected_features = load_feature_config()

    # 3. Ekstraksi seluruh fitur gambar
    all_features = extract_image_features(image_path)

    # 4. Memastikan semua fitur terpilih tersedia
    missing_features = [
        feature
        for feature in selected_features
        if feature not in all_features
    ]

    if missing_features:
        raise ValueError(
            "Fitur berikut tidak ditemukan: "
            + ", ".join(missing_features)
        )

    # 5. Mengambil fitur sesuai urutan saat training
    selected_values = [
        all_features[feature]
        for feature in selected_features
    ]

    # 6. Membentuk DataFrame dengan urutan kolom yang tepat
    X = pd.DataFrame(
        [selected_values],
        columns=selected_features
    )

    # Mengganti nilai tidak valid dengan NaN.
    X = X.replace([np.inf, -np.inf], np.nan)

    # 7. Prediksi kelas
    prediction = int(model.predict(X)[0])

    if prediction not in CLASS_NAMES:
        raise ValueError(
            f"Label prediksi tidak dikenal: {prediction}"
        )

    quality = CLASS_NAMES[prediction]

    # 8. Mengambil probabilitas prediksi jika tersedia
    probabilities = {}

    if hasattr(model, "predict_proba"):
        probability_values = model.predict_proba(X)[0]

        model_classes = model.classes_

        for class_id, probability in zip(
            model_classes,
            probability_values
        ):
            class_id = int(class_id)

            probabilities[CLASS_NAMES[class_id]] = round(
                float(probability) * 100,
                2
            )

        confidence = probabilities[quality]

    else:
        confidence = None

    # 9. Hasil akhir
    result = {
        "image_path": str(Path(image_path).resolve()),
        "label_id": prediction,
        "quality": quality,
        "confidence": confidence,
        "probabilities": probabilities,
        "selected_feature_count": len(selected_features),
    }

    return result


# ============================================================
# PENGUJIAN LANGSUNG
# ============================================================

if __name__ == "__main__":

    test_image = (
        PROJECT_ROOT
        / "dataset"
        / "raw"
        / "umum"
        / "bagus"
    )

    # Mengambil satu gambar pertama dari folder pengujian.
    image_extensions = [
        "*.jpg",
        "*.jpeg",
        "*.png",
        "*.bmp",
    ]

    image_files = []

    for extension in image_extensions:
        image_files.extend(test_image.glob(extension))

    if not image_files:
        print("Tidak ada gambar untuk pengujian.")
    else:
        image_path = image_files[0]

        print("=" * 50)
        print("PENGUJIAN PREDIKSI SAREBSCANNER")
        print("=" * 50)

        result = predict_image(image_path)

        print(f"Gambar       : {result['image_path']}")
        print(f"Kualitas     : {result['quality']}")
        print(f"Label ID     : {result['label_id']}")
        print(f"Confidence   : {result['confidence']}%")
        print(f"Jumlah fitur : {result['selected_feature_count']}")

        print("\nProbabilitas setiap kelas:")

        for label, probability in result["probabilities"].items():
            print(f"{label}: {probability}%")
