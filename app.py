"""
Smart Traffic Safety and Helmet Violation Detection System
Flask Application Entry Point

Run: python app.py
"""

import os
import sys
import traceback
from pathlib import Path

from flask import Flask, flash, jsonify, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

# Ensure project root is on Python path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from database.db_manager import DatabaseManager
from utils.config import Config
from utils.image_processor import ImageProcessor
from utils.logger import setup_logger
from utils.recommendation_engine import RecommendationEngine
from utils.video_processor import VideoProcessor

logger = setup_logger("traffic_safety.app", log_file=str(Config.BASE_DIR / "app.log"))

# Lazy-loaded ML processors (heavy models loaded on first request)
_image_processor: ImageProcessor | None = None
_video_processor: VideoProcessor | None = None
_db: DatabaseManager | None = None
_recommendation_engine = RecommendationEngine()


def create_app() -> Flask:
    """Application factory for Flask app configuration."""
    Config.init_directories()

    app = Flask(__name__)
    app.config["SECRET_KEY"] = Config.SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = Config.MAX_CONTENT_LENGTH
    app.config["UPLOAD_FOLDER"] = str(Config.UPLOAD_FOLDER)

    return app


app = create_app()


def get_db() -> DatabaseManager:
    """Get or create database manager singleton."""
    global _db
    if _db is None:
        _db = DatabaseManager()
    return _db


def get_image_processor() -> ImageProcessor:
    """Lazy-load image processor with ML models."""
    global _image_processor
    if _image_processor is None:
        logger.info("Initializing ImageProcessor (loading ML models)...")
        _image_processor = ImageProcessor()
    return _image_processor


def get_video_processor() -> VideoProcessor:
    """Lazy-load video processor with ML models."""
    global _video_processor
    if _video_processor is None:
        logger.info("Initializing VideoProcessor (loading ML models)...")
        _video_processor = VideoProcessor()
    return _video_processor


def allowed_file(filename: str) -> bool:
    """Check if uploaded file has an allowed extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def get_file_type(filename: str) -> str:
    """Determine if file is image or video."""
    ext = filename.rsplit(".", 1)[1].lower()
    if ext in Config.ALLOWED_IMAGE_EXTENSIONS:
        return "image"
    if ext in Config.ALLOWED_VIDEO_EXTENSIONS:
        return "video"
    return "unknown"


def to_static_url(filepath: str) -> str:
    """Convert absolute file path to Flask static URL."""
    filepath = str(filepath).replace("\\", "/")
    static_root = str(Config.STATIC_DIR).replace("\\", "/")
    if static_root in filepath:
        relative = filepath.split("static/")[-1]
        return url_for("static", filename=relative)
    return filepath


@app.route("/")
def index():
    """Home page with upload forms and live statistics."""
    stats = get_db().get_dashboard_stats()
    return render_template("index.html", stats=stats)


@app.route("/upload", methods=["POST"])
def upload():
    """Handle image and video uploads for detection processing."""
    if "file" not in request.files:
        flash("No file selected. Please choose an image or video.", "error")
        return redirect(url_for("index"))

    file = request.files["file"]
    if file.filename == "" or file.filename is None:
        flash("No file selected. Please choose an image or video.", "error")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("Invalid file type. Allowed: JPG, PNG, MP4, AVI, MOV.", "error")
        return redirect(url_for("index"))

    try:
        filename = secure_filename(file.filename)
        upload_path = Config.UPLOAD_FOLDER / filename

        base, ext = os.path.splitext(filename)
        counter = 1
        while upload_path.exists():
            filename = f"{base}_{counter}{ext}"
            upload_path = Config.UPLOAD_FOLDER / filename
            counter += 1

        file.save(str(upload_path))
        file_type = get_file_type(filename)
        db = get_db()

        if file_type == "image":
            result = get_image_processor().process(str(upload_path))
            session_id = db.create_session(
                filename=filename,
                original_path=str(upload_path),
                file_type="image",
                result_path=result.result_path,
                avg_confidence=result.avg_confidence,
                traffic_density=result.traffic_density,
            )
            db.save_vehicle_counts(
                session_id, result.total_vehicles,
                result.cars, result.bikes, result.buses, result.trucks,
            )
            db.save_helmet_stats(
                session_id, result.riders_detected,
                result.helmet_count, result.helmet_violations, result.compliance_rate,
            )
            db.save_recommendations(session_id, result.recommendations)

        elif file_type == "video":
            result = get_video_processor().process(str(upload_path))
            session_id = db.create_session(
                filename=filename,
                original_path=str(upload_path),
                file_type="video",
                result_path=result.result_path,
                avg_confidence=result.avg_confidence,
                traffic_density=result.traffic_density,
            )
            db.save_vehicle_counts(
                session_id, result.total_vehicles,
                result.cars, result.bikes, result.buses, result.trucks,
            )
            db.save_helmet_stats(
                session_id, result.riders_detected,
                result.helmet_count, result.helmet_violations, result.compliance_rate,
            )
            db.save_recommendations(session_id, result.recommendations)
            db.save_frame_analytics(session_id, result.frame_analytics)
        else:
            flash("Unsupported file type.", "error")
            return redirect(url_for("index"))

        flash("Analysis completed successfully!", "success")
        return redirect(url_for("result", session_id=session_id))

    except Exception as exc:
        logger.error("Upload processing failed: %s\n%s", exc, traceback.format_exc())
        flash(f"Processing error: {str(exc)}", "error")
        return redirect(url_for("index"))


@app.route("/result/<int:session_id>")
def result(session_id: int):
    """Detection results page for a processed session."""
    data = get_db().get_session(session_id)
    if not data:
        flash("Session not found.", "error")
        return redirect(url_for("index"))

    session = data["session"]
    session["original_url"] = to_static_url(session["original_path"])
    session["result_url"] = to_static_url(session["result_path"]) if session.get("result_path") else None

    return render_template(
        "result.html",
        session=session,
        vehicles=data["vehicles"],
        helmets=data["helmets"],
        recommendations=data["recommendations"],
    )


@app.route("/analytics")
def analytics():
    """Analytics page with Chart.js visualizations."""
    analytics_data = get_db().get_analytics_data()
    return render_template("analytics.html", analytics=analytics_data)


@app.route("/recommendations/<int:session_id>")
def recommendations(session_id: int):
    """AI recommendations page for a specific session."""
    data = get_db().get_session(session_id)
    if not data:
        flash("Session not found.", "error")
        return redirect(url_for("index"))

    vehicles = data["vehicles"]
    helmets = data["helmets"]
    problems = _recommendation_engine.get_problems_summary(
        no_helmet_count=helmets.get("no_helmet_count", 0),
        traffic_density=data["session"].get("traffic_density", "Low"),
        total_vehicles=vehicles.get("total_vehicles", 0),
        compliance_rate=helmets.get("compliance_rate", 100.0),
    )

    return render_template(
        "recommendations.html",
        session=data["session"],
        vehicles=vehicles,
        helmets=helmets,
        recommendations=data["recommendations"],
        problems=problems,
    )


@app.route("/api/stats")
def api_stats():
    """JSON API endpoint for live dashboard statistics."""
    return jsonify(get_db().get_dashboard_stats())


@app.route("/api/analytics")
def api_analytics():
    """JSON API endpoint for analytics chart data."""
    return jsonify(get_db().get_analytics_data())


@app.errorhandler(413)
def too_large(_error):
    """Handle file too large upload error."""
    flash("File too large. Maximum size is 500MB.", "error")
    return redirect(url_for("index"))


@app.errorhandler(404)
def not_found(_error):
    """Handle 404 errors."""
    return render_template("index.html", stats=get_db().get_dashboard_stats()), 404


@app.errorhandler(500)
def server_error(_error):
    """Handle internal server errors."""
    logger.error("Internal server error: %s", traceback.format_exc())
    flash("An internal error occurred. Please try again.", "error")
    return redirect(url_for("index"))


if __name__ == "__main__":
    logger.info("Starting Smart Traffic Safety System...")
    logger.info("Open http://127.0.0.1:5000 in your browser")
    app.run(debug=True, host="0.0.0.0", port=5000)
