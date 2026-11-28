
import cv2
import numpy as np


IMAGE_SIZE = (256, 256)


def preprocess_image(image_path, image_size=IMAGE_SIZE):
    """
    Membaca dan melakukan preprocessing citra beras.

    Returns:
        original_rgb: citra RGB hasil resize
        enhanced_rgb: citra RGB setelah CLAHE
    """

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Gambar tidak dapat dibaca: {image_path}")

    # 1. Resize gambar
    image = cv2.resize(
        image,
        image_size,
        interpolation=cv2.INTER_AREA
    )

    # 2. Konversi BGR ke RGB
    original_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # 3. Konversi RGB ke LAB
    lab = cv2.cvtColor(
        original_rgb,
        cv2.COLOR_RGB2LAB
    )

    # 4. CLAHE pada kanal pencahayaan (L)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(l_channel)

    # 5. Gabungkan kembali kanal LAB
    enhanced_lab = cv2.merge([
        enhanced_l,
        a_channel,
        b_channel
    ])

    # 6. Konversi LAB ke RGB
    enhanced_rgb = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB
    )

    return original_rgb, enhanced_rgb
