from pathlib import Path

from src.dataset_loader import (
    load_dataset,
    save_dataset_index,
    save_dataset_report,
)

from src.preprocessing import preprocess_image
from src.segmentation import segment_image

import cv2


# ==========================================
# KONFIGURASI
# ==========================================

DATASET_ROOT = Path("dataset/raw")

OUTPUT_INDEX = "outputs/dataset/dataset_index.csv"

# Jumlah contoh per kelas yang disimpan untuk pemeriksaan
MAX_PREVIEW_PER_CLASS = 5


# ==========================================
# TAHAP 1: DATASET LOADING
# ==========================================

def run_dataset_loading():

    print("\n========== TAHAP 1: DATASET LOADING ==========")

    df, invalid_images, unknown_labels = load_dataset(
        dataset_root=DATASET_ROOT,
        check_image=True,
    )

    if df.empty:
        raise ValueError("Dataset kosong. Periksa folder dan label gambar.")

    save_dataset_index(df, OUTPUT_INDEX)

    save_dataset_report(
        df,
        invalid_images,
        unknown_labels
    )

    return df


# ==========================================
# TAHAP 2: PREPROCESSING DAN SEGMENTASI
# ==========================================

def run_preprocessing_segmentation(df):

    print("\n========== TAHAP 2: PREPROCESSING ==========")

    preprocessing_dir = Path("outputs/preprocessing")
    segmentation_dir = Path("outputs/segmentation")

    preprocessing_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    segmentation_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    preview_counts = {
        "Bagus": 0,
        "Sedang": 0,
        "Kurang Baik": 0,
    }

    successful = 0
    failed = []

    for index, row in df.iterrows():

        image_path = Path(row["image_path"])
        label = row["label"]

        try:
            # Preprocessing
            original_rgb, enhanced_rgb = preprocess_image(
                image_path
            )

            # Segmentasi
            mask, segmented_rgb, edges = segment_image(
                enhanced_rgb
            )

            successful += 1

            # Simpan hanya beberapa contoh per kelas
            if preview_counts[label] < MAX_PREVIEW_PER_CLASS:

                safe_name = (
                    f"{label.replace(' ', '_')}_{index}"
                )

                # RGB ke BGR sebelum disimpan dengan OpenCV
                enhanced_bgr = cv2.cvtColor(
                    enhanced_rgb,
                    cv2.COLOR_RGB2BGR
                )

                segmented_bgr = cv2.cvtColor(
                    segmented_rgb,
                    cv2.COLOR_RGB2BGR
                )

                cv2.imwrite(
                    str(preprocessing_dir / f"{safe_name}.jpg"),
                    enhanced_bgr
                )

                cv2.imwrite(
                    str(segmentation_dir / f"{safe_name}_mask.png"),
                    mask
                )

                cv2.imwrite(
                    str(segmentation_dir / f"{safe_name}_segmented.jpg"),
                    segmented_bgr
                )

                cv2.imwrite(
                    str(segmentation_dir / f"{safe_name}_edges.png"),
                    edges
                )

                preview_counts[label] += 1

            if (index + 1) % 100 == 0:
                print(
                    f"Memproses: {index + 1}/{len(df)} gambar"
                )

        except Exception as error:
            failed.append({
                "image_path": str(image_path),
                "error": str(error),
            })

    print("\n========== HASIL TAHAP 2 ==========")
    print(f"Total dataset       : {len(df)}")
    print(f"Berhasil diproses   : {successful}")
    print(f"Gagal diproses      : {len(failed)}")
    print(f"Preview preprocessing: {sum(preview_counts.values())}")

    print("\nPreview per kelas:")
    for label, count in preview_counts.items():
        print(f"{label}: {count}")

    if failed:
        print("\nContoh gambar gagal:")
        for item in failed[:5]:
            print(item["image_path"])
            print(item["error"])

    return successful, failed


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 55)
    print("SAREBSCANNER - MACHINE LEARNING PIPELINE")
    print("=" * 55)

    # Tahap 1
    df = run_dataset_loading()

    # Tahap 2
    successful, failed = run_preprocessing_segmentation(df)

    print("\n=========================================")
    print("PIPELINE TAHAP 1 DAN 2 SELESAI")
    print("=========================================")

    print(f"Total gambar dataset : {len(df)}")
    print(f"Berhasil diproses    : {successful}")
    print(f"Gagal diproses       : {len(failed)}")

    print("\nPeriksa hasil gambar di:")
    print("- outputs/preprocessing/")
    print("- outputs/segmentation/")

    print("\nTahap berikutnya:")
    print("Ekstraksi 51 fitur citra beras.")


if __name__ == "__main__":
    main()
