import os
import sys
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path


def get_ml_project_path() -> Path:
    """
    Menentukan lokasi proyek sarebscanner-ml.

    Docker:
        /app/sarebscanner_ml

    Windows:
        <folder induk>/sarebscanner-ml
    """

    configured_path = os.getenv("ML_PROJECT_PATH")

    if configured_path:
        project_path = Path(configured_path).resolve()
    else:
        # backend/app/services/ml_service.py
        # parents[4] = folder yang berisi Back-End-SarebScanner dan sarebscanner-ml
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

    ml_path_string = str(get_ml_project_path())

    if ml_path_string not in sys.path:
        sys.path.insert(0, ml_path_string)

    from src.predict import predict_image

    return predict_image


def get_model_info() -> dict:
    """
    Informasi model aktif (nama, jumlah fitur, akurasi uji, parameter KNN)
    yang dibaca dari models/model_meta_v2.json.
    """

    get_predict_function()  # memastikan sys.path sudah diatur

    from src.predict import get_model_info as _get_model_info

    return _get_model_info()


def predict_rice_image(
    image_path: str,
    on_stage: Callable[[str, int], None] | None = None,
    output_dir: str | None = None,
) -> dict:
    """
    Menjalankan prediksi mutu beras (KNN-PSO v2) dan rekomendasi.

    Jika citra tidak dikenali sebagai beras, hasilnya berisi
    is_rice=False dan reject_reason.
    """

    predict_image = get_predict_function()

    result = predict_image(
        image_path,
        on_stage=on_stage,
        output_dir=output_dir,
    )

    if not isinstance(result, dict):
        raise ValueError("Hasil prediksi ML tidak valid.")

    if "is_rice" not in result:
        raise ValueError("Hasil prediksi tidak memiliki data: is_rice")

    if not result["is_rice"]:
        return result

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
