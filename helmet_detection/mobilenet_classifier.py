"""
MobileNetV2-based helmet classifier with transfer learning architecture.
Classifies rider head regions as Helmet or No Helmet.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

from utils.config import Config
from utils.logger import setup_logger

logger = setup_logger("traffic_safety.mobilenet")


@dataclass
class HelmetPrediction:
    """Helmet classification result for a single rider crop."""

    has_helmet: bool
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]


class HelmetClassifierNet(nn.Module):
    """MobileNetV2 backbone with binary classification head."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class MobileNetHelmetClassifier:
    """
    Helmet / No Helmet classifier using MobileNetV2 transfer learning.
    Uses heuristic analysis when custom fine-tuned weights are unavailable.
    """

    CLASS_LABELS = ["Helmet", "No Helmet"]

    def __init__(self, weights_path: str | None = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.weights_path = weights_path or str(Config.HELMET_WEIGHTS_PATH)
        self.model = HelmetClassifierNet(num_classes=2).to(self.device)
        self.model.eval()
        self._has_custom_weights = False
        self._load_weights()

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def _load_weights(self) -> None:
        """Load fine-tuned weights if available."""
        import os

        if os.path.exists(self.weights_path):
            try:
                state_dict = torch.load(self.weights_path, map_location=self.device, weights_only=True)
                self.model.load_state_dict(state_dict)
                self._has_custom_weights = True
                logger.info("Loaded custom helmet weights from %s", self.weights_path)
            except Exception as exc:
                logger.warning("Could not load helmet weights: %s. Using heuristics.", exc)
        else:
            logger.info("No custom helmet weights found. Using heuristic + feature analysis.")

    def extract_rider_crop(
        self, frame: np.ndarray, bbox: tuple[int, int, int, int]
    ) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        """
        Extract upper portion of motorcycle bbox as rider head region.

        Args:
            frame: Full BGR frame.
            bbox: Motorcycle bounding box (x1, y1, x2, y2).

        Returns:
            Tuple of cropped image and head region bbox coordinates.
        """
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        box_h = y2 - y1
        box_w = x2 - x1

        head_y1 = max(0, y1 - int(box_h * 0.35))
        head_y2 = max(y1 + 10, y1 + int(box_h * 0.45))
        head_x1 = max(0, x1 + int(box_w * 0.15))
        head_x2 = min(w, x2 - int(box_w * 0.15))

        if head_x2 <= head_x1 or head_y2 <= head_y1:
            head_x1, head_y1, head_x2, head_y2 = x1, y1, x2, y2

        crop = frame[head_y1:head_y2, head_x1:head_x2]
        return crop, (head_x1, head_y1, head_x2, head_y2)

    def _heuristic_classify(self, crop: np.ndarray) -> tuple[bool, float]:
        """
        Heuristic helmet detection using color and shape analysis.
        Used as fallback when custom weights are not available.
        """
        if crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 5:
            return False, 0.5

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # Helmet colors: dark/black, white, red, yellow, blue
        dark_mask = cv2.inRange(hsv, (0, 0, 0), (180, 255, 80))
        bright_mask = cv2.inRange(hsv, (0, 0, 180), (180, 60, 255))
        color_mask = cv2.inRange(hsv, (0, 80, 80), (180, 255, 255))

        color_ratio = (np.count_nonzero(dark_mask) + np.count_nonzero(bright_mask) +
                       np.count_nonzero(color_mask)) / crop.size

        circles = cv2.HoughCircles(
            gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=20,
            param1=50, param2=25, minRadius=5, maxRadius=min(crop.shape[:2]) // 2,
        )
        has_round_shape = circles is not None

        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.count_nonzero(edges) / edges.size

        score = 0.0
        if color_ratio > 0.15:
            score += 0.35
        if has_round_shape:
            score += 0.35
        if edge_density > 0.08:
            score += 0.2
        if crop.shape[0] / max(crop.shape[1], 1) < 1.2:
            score += 0.1

        has_helmet = score >= 0.45
        confidence = min(0.95, score + 0.3) if has_helmet else min(0.85, 1.0 - score)
        return has_helmet, confidence

    def _model_classify(self, crop: np.ndarray) -> tuple[bool, float]:
        """Run MobileNetV2 inference on rider crop."""
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(tensor)
            probs = torch.softmax(outputs, dim=1)[0]
            pred_idx = int(torch.argmax(probs))
            confidence = float(probs[pred_idx])

        has_helmet = pred_idx == 0
        return has_helmet, confidence

    def classify_rider(
        self, frame: np.ndarray, motorcycle_bbox: tuple[int, int, int, int]
    ) -> HelmetPrediction:
        """
        Classify helmet status for a motorcycle rider.

        Args:
            frame: Full BGR image.
            motorcycle_bbox: Motorcycle detection bounding box.

        Returns:
            HelmetPrediction with label and confidence.
        """
        crop, head_bbox = self.extract_rider_crop(frame, motorcycle_bbox)

        if crop.size == 0:
            return HelmetPrediction(
                has_helmet=False,
                label="No Helmet Detected",
                confidence=0.5,
                bbox=head_bbox,
            )

        if self._has_custom_weights:
            has_helmet, confidence = self._model_classify(crop)
        else:
            has_helmet, confidence = self._heuristic_classify(crop)

        label = "Helmet Detected" if has_helmet else "No Helmet Detected"
        return HelmetPrediction(
            has_helmet=has_helmet,
            label=label,
            confidence=confidence,
            bbox=head_bbox,
        )

    def classify_all_riders(
        self, frame: np.ndarray, motorcycle_bboxes: list[tuple[int, int, int, int]]
    ) -> list[HelmetPrediction]:
        """Classify helmet status for all detected motorcycles."""
        predictions = []
        for bbox in motorcycle_bboxes:
            pred = self.classify_rider(frame, bbox)
            predictions.append(pred)
        return predictions
