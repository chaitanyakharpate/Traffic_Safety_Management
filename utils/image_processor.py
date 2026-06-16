"""
Image processing pipeline orchestrator.
Coordinates YOLOv8 detection, helmet analysis, and result generation.
"""

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from helmet_detection.mobilenet_classifier import MobileNetHelmetClassifier
from helmet_detection.resnet_validator import ResNetHelmetValidator
from utils.config import Config
from utils.logger import setup_logger
from utils.ocr_engine import OCREngine
from utils.recommendation_engine import RecommendationEngine
from utils.traffic_analyzer import TrafficAnalyzer
from vehicle_detection.yolo_detector import YOLOVehicleDetector

logger = setup_logger("traffic_safety.image")


@dataclass
class ProcessingResult:
    """Complete image processing output."""

    result_path: str
    original_path: str
    vehicle_counts: dict[str, int] = field(default_factory=dict)
    total_vehicles: int = 0
    cars: int = 0
    bikes: int = 0
    buses: int = 0
    trucks: int = 0
    helmet_violations: int = 0
    helmet_count: int = 0
    riders_detected: int = 0
    compliance_rate: float = 100.0
    traffic_density: str = "Low"
    avg_confidence: float = 0.0
    recommendations: list[dict[str, str]] = field(default_factory=list)
    ocr_texts: list[dict] = field(default_factory=list)


class ImageProcessor:
    """
    End-to-end image processing pipeline.
    YOLOv8 → Helmet Detection → Counting → Density → Recommendations
    """

    def __init__(self):
        self.vehicle_detector = YOLOVehicleDetector()
        self.helmet_classifier = MobileNetHelmetClassifier()
        self.resnet_validator = ResNetHelmetValidator()
        self.traffic_analyzer = TrafficAnalyzer()
        self.recommendation_engine = RecommendationEngine()
        self.ocr_engine = OCREngine()

    def process(self, image_path: str) -> ProcessingResult:
        """
        Process a single traffic image through the full detection pipeline.

        Args:
            image_path: Path to input image file.

        Returns:
            ProcessingResult with all detection statistics and output path.
        """
        logger.info("Processing image: %s", image_path)

        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"Could not read image: {image_path}")

        vehicle_result = self.vehicle_detector.detect(frame, draw=True)
        annotated = vehicle_result.annotated_frame

        motorcycles = self.vehicle_detector.get_motorcycle_detections(vehicle_result)
        helmet_count = 0
        no_helmet_count = 0

        for moto in motorcycles:
            crop, head_bbox = self.helmet_classifier.extract_rider_crop(frame, moto.bbox)
            prediction = self.helmet_classifier.classify_rider(frame, moto.bbox)

            has_helmet, confidence = self.resnet_validator.validate(
                crop, prediction.has_helmet, prediction.confidence
            )

            hx1, hy1, hx2, hy2 = head_bbox
            if has_helmet:
                helmet_count += 1
                if annotated is not None:
                    cv2.rectangle(annotated, (hx1, hy1), (hx2, hy2), (16, 185, 129), 2)
                    cv2.putText(
                        annotated, f"Helmet: {confidence:.2f}",
                        (hx1, hy1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (16, 185, 129), 1,
                    )
            else:
                no_helmet_count += 1
                if annotated is not None:
                    self.vehicle_detector.draw_violation_box(
                        annotated, hx1, hy1, hx2, hy2,
                        "No Helmet Detected", confidence,
                    )

        traffic = self.traffic_analyzer.analyze(vehicle_result.counts)
        compliance = self.traffic_analyzer.compute_compliance_rate(helmet_count, no_helmet_count)

        recommendations = self.recommendation_engine.generate(
            no_helmet_count=no_helmet_count,
            riders_detected=len(motorcycles),
            traffic_density=traffic.traffic_density,
            total_vehicles=traffic.total_vehicles,
            compliance_rate=compliance,
        )

        ocr_texts = self.ocr_engine.extract_text(frame)

        result_filename = f"result_{uuid.uuid4().hex[:8]}.jpg"
        result_path = Config.RESULT_FOLDER / result_filename
        cv2.imwrite(str(result_path), annotated)

        logger.info(
            "Image processed: vehicles=%d, violations=%d, density=%s",
            traffic.total_vehicles, no_helmet_count, traffic.traffic_density,
        )

        return ProcessingResult(
            result_path=str(result_path),
            original_path=image_path,
            vehicle_counts=vehicle_result.counts,
            total_vehicles=traffic.total_vehicles,
            cars=traffic.cars,
            bikes=traffic.bikes,
            buses=traffic.buses,
            trucks=traffic.trucks,
            helmet_violations=no_helmet_count,
            helmet_count=helmet_count,
            riders_detected=len(motorcycles),
            compliance_rate=compliance,
            traffic_density=traffic.traffic_density,
            avg_confidence=round(vehicle_result.avg_confidence * 100, 1),
            recommendations=recommendations,
            ocr_texts=ocr_texts,
        )
