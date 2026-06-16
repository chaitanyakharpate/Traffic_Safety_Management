"""
Application configuration for Smart Traffic Safety System.
Centralizes paths, thresholds, and model settings.
"""

import os
from pathlib import Path


class Config:
    """Flask and ML pipeline configuration."""

    BASE_DIR = Path(__file__).resolve().parent.parent
    STATIC_DIR = BASE_DIR / "static"
    UPLOAD_FOLDER = STATIC_DIR / "uploads"
    RESULT_FOLDER = STATIC_DIR / "results"
    MODELS_DIR = BASE_DIR / "models"
    DATABASE_PATH = BASE_DIR / "database" / "traffic_safety.db"
    SCHEMA_PATH = BASE_DIR / "database" / "schema.sql"

    SECRET_KEY = os.environ.get("SECRET_KEY", "smart-traffic-safety-secret-key-2024")
    MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500 MB max upload

    ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png"}
    ALLOWED_VIDEO_EXTENSIONS = {"mp4", "avi", "mov"}
    ALLOWED_EXTENSIONS = ALLOWED_IMAGE_EXTENSIONS | ALLOWED_VIDEO_EXTENSIONS

    # YOLOv8 settings
    YOLO_MODEL = "yolov8n.pt"
    YOLO_CONFIDENCE = 0.35
    YOLO_IOU = 0.45

    # COCO class IDs for vehicles
    COCO_VEHICLE_MAP = {
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck",
    }

    # Traffic density thresholds (vehicles per frame/image)
    DENSITY_LOW_MAX = 10
    DENSITY_MEDIUM_MAX = 25

    # Video processing
    VIDEO_FRAME_SKIP = 5
    VIDEO_MAX_FRAMES = 120

    # Helmet classification
    HELMET_CONFIDENCE_THRESHOLD = 0.55
    HELMET_WEIGHTS_PATH = MODELS_DIR / "helmet_mobilenet.pth"

    # OCR
    OCR_ENABLED = True
    OCR_LANGUAGES = ["en"]

    @classmethod
    def init_directories(cls) -> None:
        """Create required runtime directories."""
        cls.UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
        cls.RESULT_FOLDER.mkdir(parents=True, exist_ok=True)
        cls.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        cls.DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
