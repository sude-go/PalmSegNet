from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from skimage.morphology import skeletonize


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = PROJECT_ROOT / "weights" / "model_v9.pth"
IMAGE_SIZE = 640

CLASS_NAMES = {0: "arka_plan", 1: "hayat", 2: "kalp", 3: "akil", 4: "kader"}
MODEL_CLASS_NAMES = ("life", "heart", "head", "fate")
CLASS_COLORS = np.asarray(
    [(0, 0, 0), (255, 50, 50), (50, 220, 80), (50, 120, 255), (255, 210, 40)],
    dtype=np.uint8,
)
DEFAULT_POSTPROCESS_CONFIG = {
    "life": {"low_factor": 0.80, "close_kernel": 3, "min_area_ratio": 0.0003, "max_components": 2},
    "heart": {"low_factor": 0.80, "close_kernel": 3, "min_area_ratio": 0.0003, "max_components": 2},
    "head": {"low_factor": 0.80, "close_kernel": 3, "min_area_ratio": 0.0003, "max_components": 2},
    "fate": {"low_factor": 0.75, "close_kernel": 5, "min_area_ratio": 0.0001, "max_components": 3},
}


class PalmLineV9Model(nn.Module):
    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.segmenter = smp.UnetPlusPlus(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=num_classes,
            activation=None,
        )
        encoder_channels = self.segmenter.encoder.out_channels[-1]
        self.presence_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(encoder_channels, encoder_channels // 4),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(encoder_channels // 4, num_classes),
        )

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.segmenter.encoder(images)
        decoded = self.segmenter.decoder(features)
        return self.segmenter.segmentation_head(decoded), self.presence_head(features[-1])


@dataclass(frozen=True)
class Prediction:
    labels: np.ndarray
    color_mask_rgb: np.ndarray
    overlay_rgb: np.ndarray
    pixel_counts: dict[str, int]
    diagnostics: dict[str, dict[str, object]]
    hand_side: str
    rotation_degrees: int
    crop_fraction: float | None
    hand_side_confidence: float
    hand_side_scores: dict[str, float]


def decode_image(image_bytes: bytes) -> np.ndarray:
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Görsel çözülemedi. Geçerli bir JPEG veya PNG yükleyin.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def encode_png(image: np.ndarray, *, rgb: bool = True) -> bytes:
    encodable = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if rgb else image
    ok, buffer = cv2.imencode(".png", encodable)
    if not ok:
        raise RuntimeError("PNG çıktısı oluşturulamadı.")
    return buffer.tobytes()


def _center_crop_bbox(image_rgb: np.ndarray, fraction: float) -> tuple[int, int, int, int]:
    height, width = image_rgb.shape[:2]
    crop_width = max(1, round(width * fraction))
    crop_height = max(1, round(height * fraction))
    crop_x = (width - crop_width) // 2
    crop_y = (height - crop_height) // 2
    return crop_x, crop_y, crop_x + crop_width, crop_y + crop_height


def _detect_hand_bbox(image_rgb: np.ndarray) -> tuple[int, int, int, int]:
    height, width = image_rgb.shape[:2]
    ycrcb = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2YCrCb)
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    _, cr, cb = cv2.split(ycrcb)
    hue, saturation, value = cv2.split(hsv)
    skin = (
        (cr >= 125)
        & (cr <= 185)
        & (cb >= 65)
        & (cb <= 140)
        & ((hue <= 28) | (hue >= 165))
        & (saturation >= 18)
        & (value >= 35)
    ).astype(np.uint8) * 255
    kernel_size = max(5, round(min(height, width) * 0.015))
    kernel_size += int(kernel_size % 2 == 0)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel, iterations=2)
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(skin, connectivity=8)
    if count <= 1:
        return 0, 0, width, height
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, box_width, box_height, area = stats[component]
    if not 0.06 <= area / float(height * width) <= 0.92:
        return 0, 0, width, height
    # Repeating red/brown backgrounds can satisfy the broad skin thresholds
    # and connect across every image edge. In that failure mode a full-frame
    # letterbox makes a relatively small palm too tiny for the segmentation
    # model. Palm photos are expected to be centered, so use a tighter fallback
    # crop while retaining enough context for the fingers and wrist.
    box_ratio = (box_width * box_height) / float(width * height)
    touched_edges = sum((x == 0, y == 0, x + box_width == width, y + box_height == height))
    if box_ratio >= 0.88 and touched_edges >= 3:
        return _center_crop_bbox(image_rgb, 0.65)
    margin_x, margin_y = round(box_width * 0.08), round(box_height * 0.06)
    return (
        max(0, x - margin_x),
        max(0, y - margin_y),
        min(width, x + box_width + margin_x),
        min(height, y + box_height + margin_y),
    )


def _preprocess(
    image_rgb: np.ndarray,
    flip_left: bool,
    rotation_degrees: Literal[0, 90, 180, 270] = 0,
    center_crop_fraction: float | None = None,
) -> tuple[torch.Tensor, dict[str, object]]:
    rotations = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    canonical_source = (
        cv2.rotate(image_rgb, rotations[rotation_degrees])
        if rotation_degrees
        else image_rgb
    )
    canonical_source = cv2.flip(canonical_source, 1) if flip_left else canonical_source
    x0, y0, x1, y1 = (
        _center_crop_bbox(canonical_source, center_crop_fraction)
        if center_crop_fraction is not None
        else _detect_hand_bbox(canonical_source)
    )
    crop = canonical_source[y0:y1, x0:x1]
    height, width = crop.shape[:2]
    scale = IMAGE_SIZE / max(height, width)
    new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
    resized = cv2.resize(crop, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    top, left = (IMAGE_SIZE - new_height) // 2, (IMAGE_SIZE - new_width) // 2
    bottom, right = IMAGE_SIZE - new_height - top, IMAGE_SIZE - new_width - left
    canonical = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
    normalized = canonical.astype(np.float32) / 255.0
    normalized = (normalized - np.asarray([0.485, 0.456, 0.406], np.float32))
    normalized /= np.asarray([0.229, 0.224, 0.225], np.float32)
    geometry = {
        "original_shape": image_rgb.shape[:2],
        "transformed_shape": canonical_source.shape[:2],
        "crop_box": (x0, y0, x1, y1),
        "flipped": flip_left,
        "rotation_degrees": rotation_degrees,
        "padding": (top, bottom, left, right),
    }
    return torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0).float(), geometry


def _restore_mask(binary_mask: np.ndarray, geometry: dict[str, object]) -> np.ndarray:
    top, bottom, left, right = geometry["padding"]
    unpadded = binary_mask[top:IMAGE_SIZE - bottom, left:IMAGE_SIZE - right]
    x0, y0, x1, y1 = geometry["crop_box"]
    restored_crop = cv2.resize(unpadded.astype(np.uint8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    height, width = geometry["transformed_shape"]
    restored = np.zeros((height, width), dtype=np.uint8)
    restored[y0:y1, x0:x1] = restored_crop
    if geometry["flipped"]:
        restored = cv2.flip(restored, 1)
    inverse_rotations = {
        90: cv2.ROTATE_90_COUNTERCLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_CLOCKWISE,
    }
    rotation_degrees = geometry["rotation_degrees"]
    if rotation_degrees:
        restored = cv2.rotate(restored, inverse_rotations[rotation_degrees])
    return restored


def _clean_mask(probability: np.ndarray, threshold: float, class_name: str, config: dict) -> np.ndarray:
    params = config[class_name]
    strong = probability >= threshold
    weak = probability >= max(0.05, threshold * params["low_factor"])
    _, labels = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    seed_labels = np.unique(labels[strong & weak])
    seed_labels = seed_labels[seed_labels != 0]
    if seed_labels.size == 0:
        return np.zeros_like(labels, dtype=np.uint8)
    binary = np.isin(labels, seed_labels).astype(np.uint8)
    kernel_size = int(params["close_kernel"])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cleaned = np.zeros_like(binary)
    min_area = max(12, round(binary.size * params["min_area_ratio"]))
    if count <= 1:
        return cleaned
    for component in np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][: int(params["max_components"])] + 1:
        if int(stats[component, cv2.CC_STAT_AREA]) >= min_area:
            cleaned[labels == component] = 1
    return cleaned


def _statistics(probability: np.ndarray, candidate: np.ndarray) -> tuple[int, int, float, float]:
    count, _, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), connectivity=8)
    largest_area = int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0
    skeleton_length = int(skeletonize(candidate.astype(bool)).sum())
    selected = probability[candidate > 0]
    return (
        largest_area,
        skeleton_length,
        float(selected.mean()) if selected.size else 0.0,
        float(selected.max()) if selected.size else 0.0,
    )


class PalmLineV9Predictor:
    def __init__(self, checkpoint_path: str | Path = DEFAULT_CHECKPOINT, device: str | None = None) -> None:
        self.checkpoint_path = Path(checkpoint_path).resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"V9 checkpoint bulunamadı: {self.checkpoint_path}")
        digest = hashlib.sha256()
        with self.checkpoint_path.open("rb") as checkpoint_stream:
            for chunk in iter(lambda: checkpoint_stream.read(1024 * 1024), b""):
                digest.update(chunk)
        self.checkpoint_sha256 = digest.hexdigest()
        requested_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA istendi fakat kullanılabilir bir CUDA aygıtı bulunamadı.")
        self.device = torch.device(requested_device)
        self._lock = threading.Lock()
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.thresholds = np.asarray(checkpoint["thresholds"], dtype=np.float32)
        self.presence_thresholds = np.asarray(checkpoint.get("presence_thresholds", [0.5] * 4), dtype=np.float32)
        self.postprocess_config = checkpoint.get("postprocess_config", DEFAULT_POSTPROCESS_CONFIG)
        self.model = PalmLineV9Model().to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.eval()

    def warmup(self) -> None:
        dummy = torch.zeros((1, 3, IMAGE_SIZE, IMAGE_SIZE), device=self.device)
        with self._lock, torch.inference_mode():
            self.model(dummy)

    def _predict_side(
        self,
        image_rgb: np.ndarray,
        side: Literal["left", "right"],
        rotation_degrees: Literal[0, 90, 180, 270] = 0,
        center_crop_fraction: float | None = None,
    ):
        tensor, geometry = _preprocess(
            image_rgb,
            flip_left=side == "left",
            rotation_degrees=rotation_degrees,
            center_crop_fraction=center_crop_fraction,
        )
        logits, presence_logits = self.model(tensor.to(self.device, non_blocking=self.device.type == "cuda"))
        probabilities = torch.sigmoid(logits)[0].cpu().numpy()
        presence = torch.sigmoid(presence_logits)[0].cpu().numpy()
        masks: dict[str, np.ndarray] = {}
        diagnostics: dict[str, dict[str, object]] = {}
        for index, name in enumerate(MODEL_CLASS_NAMES):
            candidate = _clean_mask(probabilities[index], float(self.thresholds[index]), name, self.postprocess_config)
            largest_area, skeleton_length, mean_probability, max_probability = _statistics(probabilities[index], candidate)
            presence_passed = bool(presence[index] >= self.presence_thresholds[index])
            evidence_passed = bool(
                name == "fate"
                and largest_area >= 100
                and skeleton_length >= 20
                and mean_probability >= 0.70
            )
            detected = bool(candidate.any()) and (presence_passed or evidence_passed)
            masks[name] = _restore_mask(candidate if detected else np.zeros_like(candidate), geometry)
            diagnostics[name] = {
                "detected": detected,
                "presence_probability": float(presence[index]),
                "presence_threshold": float(self.presence_thresholds[index]),
                "segmentation_threshold": float(self.thresholds[index]),
                "largest_component_area": largest_area,
                "skeleton_length": skeleton_length,
                "candidate_mean_probability": mean_probability,
                "candidate_max_probability": max_probability,
                "assigned_pixels": int(candidate.sum()),
                "decision_source": (
                    "presence"
                    if detected and presence_passed
                    else "segmentation_override"
                    if detected and evidence_passed
                    else "rejected_no_mask"
                    if presence_passed
                    else "rejected"
                ),
            }
        # V9 was trained after canonicalizing known left/right hands. Running
        # both orientations lets the model itself decide which canonicalization
        # looks more like a valid palm. Fate is optional, so the three main
        # lines carry most of the handedness score.
        score = 0.0
        for name, detail in diagnostics.items():
            weight = 0.35 if name == "fate" else 1.0
            score += weight * (
                (2.0 if detail["detected"] else 0.0)
                + float(detail["presence_probability"])
                + float(detail["candidate_mean_probability"])
                + min(float(detail["skeleton_length"]) / 160.0, 1.0)
            )
        return masks, diagnostics, score

    def predict(
        self,
        image_rgb: np.ndarray,
        *,
        opacity: float = 0.65,
        hand_side: Literal["auto", "left", "right"] = "auto",
    ) -> Prediction:
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("Girdi görseli üç kanallı RGB olmalıdır.")
        if not 0.0 <= opacity <= 1.0:
            raise ValueError("opacity 0 ile 1 arasında olmalıdır.")
        # Production benchmark also evaluates V9 in full precision.
        detected_box = _detect_hand_bbox(image_rgb)
        fallback_used = detected_box == _center_crop_bbox(image_rgb, 0.65)
        crop_fractions = (0.65, 0.75) if fallback_used else (None,)
        with self._lock, torch.inference_mode():
            sides = ("left", "right") if hand_side == "auto" else (hand_side,)
            candidates = [
                (
                    side,
                    rotation,
                    crop_fraction,
                    *self._predict_side(image_rgb, side, rotation, crop_fraction),
                )
                for side in sides
                for rotation in (0, 90, 180, 270)
                for crop_fraction in crop_fractions
            ]
        selected_side, selected_rotation, selected_crop_fraction, masks, diagnostics, selected_score = max(
            candidates,
            key=lambda item: item[5],
        )
        side_scores = {
            side: round(max(float(item[5]) for item in candidates if item[0] == side), 4)
            for side in sides
        }
        if hand_side == "auto":
            other_side = "right" if selected_side == "left" else "left"
            other_score = side_scores[other_side]
            confidence = abs(float(selected_score) - other_score) / max(
                abs(float(selected_score)) + abs(other_score), 1e-6
            )
        else:
            confidence = 1.0

        labels = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
        pixel_counts = {"arka_plan": 0}
        for class_id, model_name in enumerate(MODEL_CLASS_NAMES, start=1):
            active = masks[model_name].astype(bool)
            labels[active] = class_id
            pixel_counts[CLASS_NAMES[class_id]] = int(active.sum())
        pixel_counts["arka_plan"] = int(np.count_nonzero(labels == 0))
        color_mask = CLASS_COLORS[labels]
        overlay = image_rgb.copy()
        foreground = labels > 0
        if foreground.any():
            blended = image_rgb[foreground].astype(np.float32) * (1.0 - opacity)
            blended += color_mask[foreground].astype(np.float32) * opacity
            overlay[foreground] = np.clip(blended, 0, 255).astype(np.uint8)
        return Prediction(
            labels=labels,
            color_mask_rgb=color_mask,
            overlay_rgb=overlay,
            pixel_counts=pixel_counts,
            diagnostics=diagnostics,
            hand_side=selected_side,
            rotation_degrees=selected_rotation,
            crop_fraction=selected_crop_fraction,
            hand_side_confidence=round(float(confidence), 4),
            hand_side_scores=side_scores,
        )
