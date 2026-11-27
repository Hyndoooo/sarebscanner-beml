
import os
import sys
from pathlib import Path
from functools import lru_cache


def get_ml_project_path() -> Path:
    """
    Menentukan lokasi proyek sarebscanner-ml.

    Docker:
        /app/sarebscanner_ml

    Windows:
        TUBES MOBILE2/sarebscanner-ml
    """

    configured_path = os.getenv("ML_PROJECT_PATH")

    if configured_path:
        project_path = Path(configured_path).resolve()
    else:
        # backend/app/services/ml_service.py
        # parents[4] = folder TUBES MOBILE2
        project_path = (
            Path(__file__).resolve().parents[4]
            / "sarebscanner-ml"
        )

    if not project_path.exists():
        raise FileNotFoundError(
            f"Folder proyek ML tidak ditemukan: {project_path}"
        )

    if not (project_path / "src" / "predict.py").exists():
        raise FileNotFoundError(
            f"File src/predict.py tidak ditemukan: {project_path}"
        )

    return project_path


@lru_cache(maxsize=1)
def get_predict_function():
    """
    Memuat fungsi prediksi dari proyek ML.
    """

    ml_path = get_ml_project_path()

    ml_path_string = str(ml_path)

    if ml_path_string not in sys.path:
        sys.path.insert(0, ml_path_string)

    from src.predict import predict_image

    return predict_image


def predict_rice_image(image_path: str) -> dict:
    """
    Menjalankan prediksi kualitas beras menggunakan KNN-PSO.
    """

    predict_image = get_predict_function()

    result = predict_image(image_path)

    if not isinstance(result, dict):
        raise ValueError("Hasil prediksi ML tidak valid.")

    required_keys = [
        "quality",
        "confidence",
        "probabilities",
        "selected_feature_count",
    ]

    for key in required_keys:
        if key not in result:
            raise ValueError(
                f"Hasil prediksi tidak memiliki data: {key}"
            )

    if result["quality"] not in [
        "Bagus",
        "Sedang",
        "Kurang Baik",
    ]:
        raise ValueError("Label kualitas tidak dikenali.")

    return result
