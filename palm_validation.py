from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


class InvalidPalmImageError(ValueError):
    """Raised when an upload is not suitable for palm-line inference."""


@dataclass(frozen=True)
class PalmImageQuality:
    width: int
    height: int
    brightness: float
    contrast_range: float
    sharpness: float
    skin_ratio: float
    palm_region_ratio: float
    center_skin_ratio: float

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _reject(message: str) -> None:
    raise InvalidPalmImageError(
        f"{message} Lütfen avuç içinin tamamının net ve aydınlık göründüğü yeni bir fotoğraf yükleyin."
    )


def validate_palm_image(image_rgb: np.ndarray) -> PalmImageQuality:
    """Run palm-presence and basic photo-quality checks before inference."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        _reject("Görsel üç kanallı RGB formatında değil.")

    height, width = image_rgb.shape[:2]
    if min(height, width) < 224:
        _reject("Görsel çözünürlüğü çok düşük.")

    scale = min(1.0, 640.0 / max(height, width))
    sample = cv2.resize(
        image_rgb,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
    brightness = float(gray.mean())
    low, high = np.percentile(gray, (5, 95))
    contrast_range = float(high - low)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if brightness < 35:
        _reject("Fotoğraf çok karanlık.")
    if brightness > 225:
        _reject("Fotoğraf aşırı aydınlık.")
    if contrast_range < 35:
        _reject("Fotoğrafta avucu ayırt etmek için yeterli kontrast yok.")
    if sharpness < 22:
        _reject("Fotoğraf bulanık.")

    # YCrCb chroma ranges are less sensitive to illumination than raw RGB
    # thresholds and cover a broad range of natural skin tones.
    ycrcb = cv2.cvtColor(sample, cv2.COLOR_RGB2YCrCb)
    skin_mask = cv2.inRange(ycrcb, (0, 128, 70), (255, 185, 140))
    kernel_size = max(3, round(min(sample.shape[:2]) / 100) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    image_area = float(sample.shape[0] * sample.shape[1])
    skin_ratio = float(np.count_nonzero(skin_mask) / image_area)
    contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        _reject("Fotoğrafta el veya avuç içi algılanamadı.")

    palm_contour = max(contours, key=cv2.contourArea)
    palm_region_ratio = float(cv2.contourArea(palm_contour) / image_area)
    _, _, region_width, region_height = cv2.boundingRect(palm_contour)
    box_width_ratio = region_width / sample.shape[1]
    box_height_ratio = region_height / sample.shape[0]

    center_y0, center_y1 = sample.shape[0] // 4, sample.shape[0] * 3 // 4
    center_x0, center_x1 = sample.shape[1] // 4, sample.shape[1] * 3 // 4
    center = skin_mask[center_y0:center_y1, center_x0:center_x1]
    center_skin_ratio = float(np.count_nonzero(center) / max(center.size, 1))

    quality = PalmImageQuality(
        width=width,
        height=height,
        brightness=round(brightness, 2),
        contrast_range=round(contrast_range, 2),
        sharpness=round(sharpness, 2),
        skin_ratio=round(skin_ratio, 4),
        palm_region_ratio=round(palm_region_ratio, 4),
        center_skin_ratio=round(center_skin_ratio, 4),
    )

    if skin_ratio < 0.10 or palm_region_ratio < 0.08:
        _reject("Fotoğrafta el veya avuç içi algılanamadı.")
    if box_width_ratio < 0.32 or box_height_ratio < 0.32:
        _reject("Avuç içi fotoğrafta çok küçük veya eksik görünüyor.")
    if center_skin_ratio < 0.10:
        _reject("Avuç içi kadrajın merkezinde ve tam olarak görünmüyor.")

    return quality


def validate_line_evidence(pixel_counts: dict[str, int], image_area: int) -> None:
    """Reject uploads for which the line model finds no useful evidence."""
    line_pixels = sum(count for name, count in pixel_counts.items() if name != "arka_plan")
    represented_lines = sum(
        1
        for name, count in pixel_counts.items()
        if name != "arka_plan" and count >= max(12, image_area // 20000)
    )
    if line_pixels / max(image_area, 1) < 0.00025 or represented_lines < 2:
        _reject("Görüntüde analiz edilebilir bir avuç içi bulunamadı.")
