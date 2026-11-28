
from pathlib import Path

import pandas as pd

from src.dataset_loader import load_dataset
from src.preprocessing import preprocess_image
from src.segmentation import segment_image
from src.feature_extraction import extract_features


# =========================================================
# KONFIGURASI
# =========================================================

DATASET_ROOT = Path("dataset/raw")
FEATURES_OUTPUT = Path("dataset/processed/features.csv")
LABELS_OUTPUT = Path("dataset/processed/labels.csv")
ERROR_OUTPUT = Path("outputs/evaluation/feature_extraction_errors.csv")


def main():
    print("=" * 55)
    print("SAREBSCANNER - EKSTRAKSI 51 FITUR")
    print("=" * 55)

    FEATURES_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    ERROR_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    # 1. Membaca dataset
    print("\n========== MEMUAT DATASET ==========")

    result = load_dataset(DATASET_ROOT)

    # Menangani hasil load_dataset berbentuk tuple
    if isinstance(result, tuple):
        df = result[0]
    else:
        df = result

    if df.empty:
        print("Dataset kosong. Proses dihentikan.")
        return

    print(f"Total gambar: {len(df)}")

    feature_rows = []
    label_rows = []
    errors = []

    # 2. Ekstraksi fitur setiap gambar
    print("\n========== EKSTRAKSI FITUR ==========")

    for index, row in df.iterrows():
        image_path = Path(row["image_path"])

        try:
            # Preprocessing
            _, enhanced_rgb = preprocess_image(str(image_path))

            # Segmentasi
            mask, segmented_rgb, edges = segment_image(enhanced_rgb)

            # Ekstraksi 51 fitur
            features = extract_features(
                segmented_rgb,
                mask,
                edges,
            )

            # Simpan fitur
            feature_row = {
                "image_path": str(image_path),
                **features,
            }

            feature_rows.append(feature_row)

            # Simpan label dan metadata secara terpisah
            label_rows.append({
                "image_path": str(image_path),
                "label": row["label"],
                "label_id": int(row["label_id"]),
                "variety": row["variety"],
                "distance": row["distance"],
                "source": row["source"],
            })

        except Exception as error:
            errors.append({
                "image_path": str(image_path),
                "error": str(error),
            })

        processed = index + 1

        if processed % 100 == 0 or processed == len(df):
            print(f"Memproses: {processed}/{len(df)}")

    # 3. Menyimpan hasil
    features_df = pd.DataFrame(feature_rows)
    labels_df = pd.DataFrame(label_rows)

    features_df.to_csv(
        FEATURES_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    labels_df.to_csv(
        LABELS_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(errors).to_csv(
        ERROR_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    # 4. Ringkasan hasil
    print("\n========== HASIL EKSTRAKSI ==========")
    print(f"Total dataset       : {len(df)}")
    print(f"Berhasil diekstrak  : {len(feature_rows)}")
    print(f"Gagal diekstrak     : {len(errors)}")
    print(f"Jumlah fitur        : {len(features_df.columns) - 1}")

    print("\nFile hasil:")
    print(f"- {FEATURES_OUTPUT}")
    print(f"- {LABELS_OUTPUT}")
    print(f"- {ERROR_OUTPUT}")

    if not features_df.empty:
        print("\nContoh 5 baris fitur:")
        print(features_df.iloc[:5, :7].to_string(index=False))

    print("\n=====================================")
    print("EKSTRAKSI FITUR SELESAI")
    print("=====================================")


if __name__ == "__main__":
    main()
