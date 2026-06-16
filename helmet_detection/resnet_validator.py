"""
ResNet50-based secondary validator for helmet classification.
Provides ensemble confirmation on uncertain MobileNetV2 predictions.
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

from utils.logger import setup_logger

logger = setup_logger("traffic_safety.resnet")


class ResNetHelmetNet(nn.Module):
    """ResNet50 backbone with binary helmet classification head."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class ResNetHelmetValidator:
    """
    Secondary ResNet50 validator for helmet detection ensemble.
    Uses ImageNet feature extraction with heuristic validation fallback.
    """

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ResNetHelmetNet(num_classes=2).to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        logger.info("ResNet50 helmet validator initialized on %s", self.device)

    def _extract_features(self, crop: np.ndarray) -> np.ndarray:
        """Extract ResNet50 penultimate layer features for similarity analysis."""
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)

        feature_extractor = nn.Sequential(*list(self.model.backbone.children())[:-1])
        feature_extractor.eval()

        with torch.no_grad():
            features = feature_extractor(tensor)
            features = features.squeeze().cpu().numpy()

        return features

    def validate(
        self,
        crop: np.ndarray,
        mobilenet_prediction: bool,
        mobilenet_confidence: float,
    ) -> tuple[bool, float]:
        """
        Validate MobileNetV2 prediction using ResNet50 features and heuristics.

        Args:
            crop: Rider head region BGR image.
            mobilenet_prediction: Primary classifier result.
            mobilenet_confidence: Primary classifier confidence.

        Returns:
            Tuple of (final_has_helmet, ensemble_confidence).
        """
        if crop.size == 0:
            return mobilenet_prediction, mobilenet_confidence

        try:
            features = self._extract_features(crop)
            feature_magnitude = float(np.linalg.norm(features))
            feature_variance = float(np.var(features))

            # Structured objects (helmets) tend to have moderate feature variance
            resnet_score = 0.0
            if 50 < feature_magnitude < 500:
                resnet_score += 0.3
            if feature_variance > 0.001:
                resnet_score += 0.2

            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            saturation_mean = float(np.mean(hsv[:, :, 1]))
            if saturation_mean > 30:
                resnet_score += 0.2

            resnet_suggests_helmet = resnet_score >= 0.4

            if mobilenet_prediction == resnet_suggests_helmet:
                ensemble_conf = min(0.98, mobilenet_confidence + 0.1)
                return mobilenet_prediction, ensemble_conf

            if mobilenet_confidence >= 0.75:
                return mobilenet_prediction, mobilenet_confidence * 0.95

            return resnet_suggests_helmet, max(mobilenet_confidence, resnet_score)

        except Exception as exc:
            logger.warning("ResNet validation failed: %s", exc)
            return mobilenet_prediction, mobilenet_confidence
