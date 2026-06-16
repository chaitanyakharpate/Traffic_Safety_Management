"""
Video processing pipeline with frame extraction, tracking, and aggregation.
"""

import uuid
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from helmet_detection.mobilenet_classifier import MobileNetHelmetClassifier
from helmet_detection.resnet_validator import ResNetHelmetValidator
from utils.config import Config
from utils.logger import setup_logger
from utils.recommendation_engine import RecommendationEngine
from utils.traffic_analyzer import TrafficAnalyzer
from vehicle_detection.yolo_detector import YOLOVehicleDetector

logger = setup_logger("traffic_safety.video")


@dataclass
class VideoProcessingResult:
    """Complete video processing output."""

    result_path: str
    original_path: str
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
    frames_processed: int = 0
    recommendations: list[dict[str, str]] = field(default_factory=list)
    frame_analytics: list[dict[str, int]] = field(default_factory=list)


class SimpleTracker:
    """IoU-based tracker for associating detections across video frames."""

    def __init__(self, iou_threshold: float = 0.3):
        self.iou_threshold = iou_threshold
        self.tracks: dict[int, dict] = {}
        self.next_id = 0

    @staticmethod
    def _iou(box1: tuple, box2: tuple) -> float:
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter
        return inter / union if union > 0 else 0

    def update(self, detections: list) -> dict[int, dict]:
        """Update tracks with new frame detections."""
        matched = set()

        for det in detections:
            best_iou = 0
            best_track_id = None

            for track_id, track in self.tracks.items():
                if track_id in matched:
                    continue
                iou = self._iou(det.bbox, track["bbox"])
                if iou > self.iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_track_id = track_id

            if best_track_id is not None:
                self.tracks[best_track_id]["bbox"] = det.bbox
                self.tracks[best_track_id]["class_name"] = det.class_name
                matched.add(best_track_id)
            else:
                self.tracks[self.next_id] = {
                    "bbox": det.bbox,
                    "class_name": det.class_name,
                    "counted": False,
                }
                self.next_id += 1

        return self.tracks


class VideoProcessor:
    """
    Video processing pipeline with frame sampling, tracking, and aggregation.
    """

    def __init__(self):
        self.vehicle_detector = YOLOVehicleDetector()
        self.helmet_classifier = MobileNetHelmetClassifier()
        self.resnet_validator = ResNetHelmetValidator()
        self.traffic_analyzer = TrafficAnalyzer()
        self.recommendation_engine = RecommendationEngine()

    def process(self, video_path: str) -> VideoProcessingResult:
        """
        Process a traffic video through the detection pipeline.

        Args:
            video_path: Path to input video file.

        Returns:
            VideoProcessingResult with aggregated statistics.
        """
        logger.info("Processing video: %s", video_path)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        result_filename = f"result_{uuid.uuid4().hex[:8]}.mp4"
        result_path = Config.RESULT_FOLDER / result_filename
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(result_path), fourcc, fps, (width, height))

        tracker = SimpleTracker()
        frame_counts_list: list[dict[str, int]] = []
        frame_analytics: list[dict[str, int]] = []
        total_helmet = 0
        total_no_helmet = 0
        total_riders = 0
        confidences: list[float] = []
        frame_idx = 0
        processed = 0
        best_frame_counts = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}

        while cap.isOpened() and processed < Config.VIDEO_MAX_FRAMES:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % Config.VIDEO_FRAME_SKIP != 0:
                frame_idx += 1
                continue

            vehicle_result = self.vehicle_detector.detect(frame, draw=True)
            annotated = vehicle_result.annotated_frame or frame

            tracker.update(vehicle_result.detections)
            frame_violations = 0

            motorcycles = self.vehicle_detector.get_motorcycle_detections(vehicle_result)
            for moto in motorcycles:
                crop, head_bbox = self.helmet_classifier.extract_rider_crop(frame, moto.bbox)
                prediction = self.helmet_classifier.classify_rider(frame, moto.bbox)
                has_helmet, confidence = self.resnet_validator.validate(
                    crop, prediction.has_helmet, prediction.confidence
                )

                hx1, hy1, hx2, hy2 = head_bbox
                if has_helmet:
                    total_helmet += 1
                    cv2.rectangle(annotated, (hx1, hy1), (hx2, hy2), (16, 185, 129), 2)
                else:
                    total_no_helmet += 1
                    frame_violations += 1
                    self.vehicle_detector.draw_violation_box(
                        annotated, hx1, hy1, hx2, hy2,
                        "No Helmet Detected", confidence,
                    )

            total_riders = max(total_riders, len(motorcycles))
            frame_counts_list.append(vehicle_result.counts)
            confidences.append(vehicle_result.avg_confidence)

            for key in best_frame_counts:
                best_frame_counts[key] = max(best_frame_counts[key], vehicle_result.counts.get(key, 0))

            frame_analytics.append({
                "frame_number": frame_idx,
                "vehicle_count": sum(vehicle_result.counts.values()),
                "violation_count": frame_violations,
            })

            writer.write(annotated)
            processed += 1
            frame_idx += 1

        cap.release()
        writer.release()

        aggregated = self.traffic_analyzer.aggregate_frame_counts(frame_counts_list)
        traffic = self.traffic_analyzer.analyze(aggregated)
        compliance = self.traffic_analyzer.compute_compliance_rate(total_helmet, total_no_helmet)
        avg_conf = (sum(confidences) / len(confidences) * 100) if confidences else 0.0

        recommendations = self.recommendation_engine.generate(
            no_helmet_count=total_no_helmet,
            riders_detected=total_riders,
            traffic_density=traffic.traffic_density,
            total_vehicles=traffic.total_vehicles,
            compliance_rate=compliance,
        )

        logger.info(
            "Video processed: frames=%d, vehicles=%d, violations=%d",
            processed, traffic.total_vehicles, total_no_helmet,
        )

        return VideoProcessingResult(
            result_path=str(result_path),
            original_path=video_path,
            total_vehicles=traffic.total_vehicles,
            cars=traffic.cars,
            bikes=traffic.bikes,
            buses=traffic.buses,
            trucks=traffic.trucks,
            helmet_violations=total_no_helmet,
            helmet_count=total_helmet,
            riders_detected=total_riders,
            compliance_rate=compliance,
            traffic_density=traffic.traffic_density,
            avg_confidence=round(avg_conf, 1),
            frames_processed=processed,
            recommendations=recommendations,
            frame_analytics=frame_analytics,
        )
