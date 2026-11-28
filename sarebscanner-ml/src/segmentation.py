
import cv2
import numpy as np


def segment_image(image_rgb):
    """
    Segmentasi objek beras dari background.

    Returns:
        mask: mask biner objek beras
        segmented_rgb: citra RGB dengan background hitam
        edges: hasil deteksi tepi Canny
    """

    if image_rgb is None or image_rgb.size == 0:
        raise ValueError("Citra input kosong.")

    # 1. Konversi RGB ke grayscale
    gray = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2GRAY
    )

    # 2. Gaussian Blur untuk mengurangi noise
    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    # 3. Otsu Thresholding
    _, mask_normal = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Buat alternatif mask terbalik
    mask_inverse = cv2.bitwise_not(mask_normal)

    # 4. Pilih mask berdasarkan warna area tepi gambar.
    # Asumsi: background menyentuh sebagian besar tepi gambar.
    border = np.concatenate([
        gray[0, :],
        gray[-1, :],
        gray[:, 0],
        gray[:, -1]
    ])

    if np.median(border) > np.median(gray):
        mask = mask_inverse
    else:
        mask = mask_normal

    # 5. Pembersihan mask dengan operasi morfologi
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    # 6. Ambil kontur eksternal
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Buang objek kecil yang kemungkinan noise
    cleaned_mask = np.zeros_like(mask)

    min_area = image_rgb.shape[0] * image_rgb.shape[1] * 0.0001

    valid_contours = [
        contour
        for contour in contours
        if cv2.contourArea(contour) >= min_area
    ]

    if valid_contours:
        cv2.drawContours(
            cleaned_mask,
            valid_contours,
            -1,
            255,
            thickness=cv2.FILLED
        )

    # 7. Deteksi tepi menggunakan Canny
    edges = cv2.Canny(
        blurred,
        50,
        150
    )

    # Batasi edge hanya pada area objek
    edges = cv2.bitwise_and(
        edges,
        edges,
        mask=cleaned_mask
    )

    # 8. Terapkan mask ke citra RGB
    segmented_rgb = cv2.bitwise_and(
        image_rgb,
        image_rgb,
        mask=cleaned_mask
    )

    return cleaned_mask, segmented_rgb, edges
