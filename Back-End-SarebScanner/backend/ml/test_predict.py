
from pathlib import Path

from src.predict import predict_image


# ============================================================
# KONFIGURASI PENGUJIAN
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

TEST_FOLDERS = {
    "Bagus": PROJECT_ROOT / "dataset" / "raw" / "umum" / "bagus",
    "Sedang": PROJECT_ROOT / "dataset" / "raw" / "umum" / "sedang",
    "Kurang Baik": PROJECT_ROOT / "dataset" / "raw" / "umum" / "kurang_baik",
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
}


# ============================================================
# MENCARI GAMBAR PENGUJIAN
# ============================================================

def get_test_image(folder):
    if not folder.exists():
        return None

    images = [
        path
        for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    images.sort()

    if not images:
        return None

    return images[0]


# ============================================================
# PENGUJIAN TIGA KELAS
# ============================================================

def main():

    print("=" * 65)
    print("PENGUJIAN MODEL KNN-PSO - TIGA KELAS")
    print("=" * 65)

    results = []

    for actual_label, folder in TEST_FOLDERS.items():

        print(f"\n{'-' * 65}")
        print(f"KELAS SEBENARNYA: {actual_label}")
        print(f"FOLDER: {folder}")

        image_path = get_test_image(folder)

        if image_path is None:
            print("Gambar tidak ditemukan. Kelas ini dilewati.")
            continue

        print(f"Gambar: {image_path.name}")

        try:
            prediction = predict_image(image_path)

            predicted_label = prediction["quality"]
            confidence = prediction["confidence"]

            is_correct = predicted_label == actual_label

            results.append({
                "actual": actual_label,
                "predicted": predicted_label,
                "confidence": confidence,
                "correct": is_correct,
            })

            print(f"Hasil prediksi : {predicted_label}")
            print(f"Confidence     : {confidence}%")
            print(
                f"Status         : "
                f"{'BENAR' if is_correct else 'SALAH'}"
            )

        except Exception as error:
            print(f"ERROR: {error}")

    # ========================================================
    # RINGKASAN
    # ========================================================

    print("\n")
    print("=" * 65)
    print("RINGKASAN HASIL PENGUJIAN")
    print("=" * 65)

    if not results:
        print("Tidak ada gambar yang berhasil diuji.")
        return

    correct_count = sum(
        result["correct"] for result in results
    )

    total = len(results)
    accuracy = correct_count / total * 100

    print(f"Jumlah gambar diuji : {total}")
    print(f"Prediksi benar      : {correct_count}")
    print(f"Prediksi salah      : {total - correct_count}")
    print(f"Akurasi sampel      : {accuracy:.2f}%")

    print("\nDetail hasil:")

    for result in results:
        print(
            f"Asli: {result['actual']:<12} | "
            f"Prediksi: {result['predicted']:<12} | "
            f"Confidence: {result['confidence']}%"
        )


if __name__ == "__main__":
    main()