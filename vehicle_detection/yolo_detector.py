"""
YOLOv8-based vehicle detection module.
Detects cars, motorcycles, buses, and trucks with bounding boxes.
"""

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from utils.config import Config
from utils.logger import setup_logger

logger = setup_logger("traffic_safety.yolo")


@dataclass
class Detection:
    """Single object detection result."""

    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2


@dataclass
class VehicleDetectionResult:
    """Aggregated vehicle detection output."""

    detections: list[Detection] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    avg_confidence: float = 0.0
    annotated_frame: np.ndarray | None = None


class YOLOVehicleDetector:
    """
    YOLOv8 vehicle detector using Ultralytics.
    Filters COCO classes for traffic-relevant vehicles.
    """

    # BGR colors for visualization
    COLORS = {
        "car": (59, 130, 246),
        "motorcycle": (139, 92, 246),
        "bus": (16, 185, 129),
        "truck": (245, 158, 11),
    }

    VIOLATION_COLOR = (68, 68, 239)  # Red in BGR

    def __init__(self, model_path: str | None = None, confidence: float | None = None):
        self.confidence = confidence or Config.YOLO_CONFIDENCE
        self.model_path = model_path or Config.YOLO_MODEL
        self.model = None
        self._load_model()

    def _load_model(self) -> None:
        """Lazy-load YOLOv8 model."""
        try:
            from ultralytics import YOLO

            self.model = YOLO(self.model_path)
            logger.info("YOLOv8 model loaded: %s", self.model_path)
        except Exception as exc:
            logger.error("Failed to load YOLOv8 model: %s", exc)
            raise

    def detect(self, frame: np.ndarray, draw: bool = True) -> VehicleDetectionResult:
        """
        Run vehicle detection on a single frame.

        Args:
            frame: BGR image array from OpenCV.
            draw: Whether to draw bounding boxes on output frame.

        Returns:
            VehicleDetectionResult with detections and counts.
        """
        if self.model is None:
            raise RuntimeError("YOLO model not initialized")

        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            iou=Config.YOLO_IOU,
            verbose=False,
        )

        detections: list[Detection] = []
        counts = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
        confidences: list[float] = []

        annotated = frame.copy() if draw else None

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                class_id = int(box.cls[0])
                if class_id not in Config.COCO_VEHICLE_MAP:
                    continue

                class_name = Config.COCO_VEHICLE_MAP[class_id]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                detections.append(
                    Detection(
                        class_id=class_id,
                        class_name=class_name,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                    )
                )
                counts[class_name] += 1
                confidences.append(conf)

                if draw and annotated is not None:
                    self._draw_box(annotated, x1, y1, x2, y2, class_name, conf)

        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

        if draw and annotated is not None:
            self._draw_summary(annotated, counts, len(detections))

        return VehicleDetectionResult(
            detections=detections,
            counts=counts,
            avg_confidence=avg_conf,
            annotated_frame=annotated,
        )

    def _draw_box(
        self,
        frame: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        class_name: str,
        confidence: float,
        color: tuple[int, int, int] | None = None,
        label_prefix: str = "",
    ) -> None:
        """Draw a labeled bounding box on the frame."""
        box_color = color or self.COLORS.get(class_name, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

        label = f"{label_prefix}{class_name}: {confidence:.2f}"
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - text_h - 8), (x1 + text_w + 4, y1), box_color, -1)
        cv2.putText(
            frame, label, (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
        )

    def draw_violation_box(
        self,
        frame: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        label: str,
        confidence: float,
    ) -> None:
        """Draw red violation bounding box for helmet violations."""
        self._draw_box(
            frame, x1, y1, x2, y2, "violation", confidence,
            color=self.VIOLATION_COLOR, label_prefix=f"{label} ",
        )

    def _draw_summary(
        self, frame: np.ndarray, counts: dict[str, int], total: int
    ) -> None:
        """Draw vehicle count summary overlay."""
        summary = (
            f"Vehicles: {total} | Cars: {counts['car']} | "
            f"Bikes: {counts['motorcycle']} | Bus: {counts['bus']} | Truck: {counts['truck']}"
        )
        cv2.rectangle(frame, (10, 10), (10 + len(summary) * 9, 40), (17, 24, 39), -1)
        cv2.putText(
            frame, summary, (15, 32),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (249, 250, 251), 1, cv2.LINE_AA,
        )

    def get_motorcycle_detections(self, result: VehicleDetectionResult) -> list[Detection]:
        """Filter motorcycle detections for helmet analysis."""
        return [d for d in result.detections if d.class_name == "motorcycle"]
