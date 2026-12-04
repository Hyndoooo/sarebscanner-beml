"""
Inferensi SarebScanner (menggantikan src/predict.py lama).

Alur:
  citra -> normalisasi -> segmentasi -> 51 fitur           (Visi Komputer)
  fitur numerik -> cek "bukan beras" -> KNN-PSO v2          (AI)
  fitur numerik + kelas -> pohon aturan + CF -> rekomendasi (AI)

predict_image(...) tetap bisa dipanggil dengan (image_path, on_stage=None),
dan menambah argumen output_dir untuk menyimpan gambar hasil pengolahan.
"""
import json
from functools import lru_cache
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

from src.feature_extraction import extract_features
from src.preprocessing import preprocess_image
from src.recommender import Recommender
from src.segmentation import segment_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODELS_DIR / "knn_pso_v2.joblib"
META_PATH = MODELS_DIR / "model_meta_v2.json"
RULES_PATH = MODELS_DIR / "recommendation_rules.json"

MIN_FOREGROUND_RATIO = 0.02   # objek terlalu sedikit -> bukan sampel beras
OUTPUT_SCALE = 2              # gambar hasil disimpan 2x (256 -> 512 px)


# ----------------------------------------------------------------------
# Muat model
# ----------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}. Jalankan train_v2.py terlebih dahulu."
        )
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_meta() -> dict:
    if not META_PATH.exists():
        raise FileNotFoundError(f"Metadata model tidak ditemukan: {META_PATH}")
    with open(META_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def load_recommender() -> Recommender:
    if not RULES_PATH.exists():
        raise FileNotFoundError(
            f"Aturan rekomendasi tidak ditemukan: {RULES_PATH}. "
            "Jalankan train_recommender.py terlebih dahulu."
        )
    return Recommender(RULES_PATH)


def get_model_info() -> dict:
    """Informasi model untuk disimpan di tabel model_versions."""
    meta = load_meta()
    params = meta["knn_parameters"]
    return {
        "name": meta["model_name"],
        "algorithm": meta.get("algorithm", "KNN-PSO"),
        "n_features": meta["selected_feature_count"],
        "accuracy": meta["metrics_test"]["accuracy"],
        "f1_macro": meta["metrics_test"]["f1_macro"],
        "k": params["n_neighbors"],
        "weights": params["weights"],
        "metric": params["metric"],
    }


# ----------------------------------------------------------------------
# Gambar hasil pengolahan
# ----------------------------------------------------------------------

def save_processed_images(output_dir, enhanced_rgb, mask) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    size = (enhanced_rgb.shape[1] * OUTPUT_SCALE, enhanced_rgb.shape[0] * OUTPUT_SCALE)

    big = cv2.resize(enhanced_rgb, size, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(out / "enhanced.jpg"), cv2.cvtColor(big, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 90])

    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    overlay = big.copy()
    scaled = [(c * OUTPUT_SCALE).astype(np.int32) for c in contours]
    cv2.drawContours(overlay, scaled, -1, (0, 255, 0), 2, lineType=cv2.LINE_AA)
    cv2.imwrite(str(out / "segmentation.jpg"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 90])

    big_mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out / "mask.png"), big_mask)

    return {"enhanced": "enhanced.jpg", "segmentation": "segmentation.jpg", "mask": "mask.png"}


# ----------------------------------------------------------------------
# Prediksi
# ----------------------------------------------------------------------

def predict_image(image_path, on_stage=None, output_dir=None) -> dict:
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Gambar tidak ditemukan: {image_path}")

    model = load_model()
    meta = load_meta()
    selected = meta["selected_features"]
    class_names = {int(k): v for k, v in meta["class_names"].items()}

    def stage(name, progress):
        if on_stage is not None:
            on_stage(name, progress)

    # ---- Visi komputer ----
    stage("normalisasi", 15)
    _, enhanced_rgb = preprocess_image(str(image_path))

    stage("segmentasi", 45)
    mask, segmented_rgb, edges = segment_image(enhanced_rgb)

    stage("ekstraksi_fitur", 75)
    features = extract_features(segmented_rgb, mask, edges)
    features = {k: float(v) for k, v in features.items()}

    processed = {}
    if output_dir is not None:
        processed = save_processed_images(output_dir, enhanced_rgb, mask)

    missing = [f for f in selected if f not in features]
    if missing:
        raise ValueError("Fitur berikut tidak ditemukan: " + ", ".join(missing))

    X = pd.DataFrame([[features[f] for f in selected]], columns=selected)
    X = X.replace([np.inf, -np.inf], np.nan)

    # ---- Cek apakah citra beras ----
    foreground_ratio = float((mask > 0).mean())
    z = model[:-1].transform(X)
    distance = float(model.named_steps["knn"].kneighbors(z, n_neighbors=1)[0][0][0])
    ood = meta["ood"]
    threshold = float(ood["reference_distance"]) * float(ood["margin"])

    reject_reason = None
    if foreground_ratio < MIN_FOREGROUND_RATIO:
        reject_reason = "Objek tidak terdeteksi pada citra."
    elif distance > threshold:
        reject_reason = ("Citra tidak menyerupai sampel beras pada data pelatihan. "
                         "Pastikan foto hanya berisi butir beras dengan latar polos.")

    base = {
        "image_path": str(image_path.resolve()),
        "is_rice": reject_reason is None,
        "reject_reason": reject_reason,
        "nearest_distance": round(distance, 4),
        "distance_threshold": round(threshold, 4),
        "foreground_ratio": round(foreground_ratio, 4),
        "selected_feature_count": len(selected),
        "features": features,
        "processed_images": processed,
        "model_info": get_model_info(),
    }

    if reject_reason is not None:
        base.update({"label_id": None, "quality": None, "confidence": None,
                     "probabilities": {}, "explanation": None})
        return base

    # ---- Klasifikasi ----
    stage("klasifikasi", 90)
    proba = model.predict_proba(X)[0]
    classes = [int(c) for c in model.classes_]
    probabilities = {class_names[c]: round(float(p) * 100, 2)
                     for c, p in zip(classes, proba)}

    label_id = classes[int(np.argmax(proba))]
    quality = class_names[label_id]
    confidence = probabilities[quality]

    # ---- Rekomendasi (fitur numerik -> aturan + CF) ----
    explanation = load_recommender().explain(features, quality)

    base.update({
        "label_id": label_id,
        "quality": quality,
        "confidence": confidence,
        "probabilities": probabilities,
        "explanation": explanation,
    })
    return base


if __name__ == "__main__":
    import sys
    from pprint import pprint

    if len(sys.argv) < 2:
        print("Pemakaian: python -m src.predict <path-gambar>")
        raise SystemExit(1)
    res = predict_image(sys.argv[1])
    res.pop("features", None)
    pprint(res, sort_dicts=False)
