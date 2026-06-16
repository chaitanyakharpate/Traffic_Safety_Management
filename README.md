# Smart Traffic Safety and Helmet Violation Detection System

An AI-powered traffic monitoring web application that detects vehicles, helmet violations, traffic density, and generates preventive safety recommendations from uploaded images and videos.

## Features

- **Vehicle Detection** — YOLOv8 detects cars, motorcycles, buses, and trucks with bounding boxes and confidence scores
- **Helmet Detection** — MobileNetV2 + ResNet50 ensemble classifies riders (Helmet / No Helmet) with red violation highlights
- **Traffic Analysis** — Vehicle counting, density classification (Low / Medium / High)
- **AI Recommendations** — Dynamic preventive safety measures based on detected conditions
- **Analytics Dashboard** — Interactive Chart.js visualizations
- **OCR Support** — EasyOCR for optional text extraction from traffic scenes
- **SQLite Database** — Persistent storage of all analysis sessions

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Flask (Python) |
| Frontend | HTML, CSS, JavaScript |
| Computer Vision | OpenCV |
| Deep Learning | YOLOv8, MobileNetV2, ResNet50 |
| OCR | EasyOCR |
| Database | SQLite |
| Charts | Chart.js |

## Project Structure

```
traffic_safety_system/
├── app.py                    # Flask entry point
├── requirements.txt
├── README.md
├── docs/ARCHITECTURE.md      # Full architecture documentation
├── models/                   # Custom model weights (optional)
├── database/
│   ├── db_manager.py
│   └── schema.sql
├── vehicle_detection/
│   └── yolo_detector.py
├── helmet_detection/
│   ├── mobilenet_classifier.py
│   └── resnet_validator.py
├── utils/
│   ├── config.py
│   ├── image_processor.py
│   ├── video_processor.py
│   ├── traffic_analyzer.py
│   ├── recommendation_engine.py
│   └── ocr_engine.py
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   ├── js/charts.js
│   ├── uploads/
│   └── results/
└── templates/
    ├── base.html
    ├── index.html
    ├── result.html
    ├── analytics.html
    └── recommendations.html
```

## Installation

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Setup

```bash
cd traffic_safety_system

# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

> **Note:** First run will automatically download YOLOv8n weights (~6MB) and PyTorch model weights.

## Usage

```bash
python app.py
```

Open your browser at: **http://127.0.0.1:5000**

### Supported Formats

| Type | Formats |
|------|---------|
| Images | JPG, JPEG, PNG |
| Videos | MP4, AVI, MOV |

### Processing Flow

**Image:** Input → YOLOv8 → Helmet Detection → Counting → Density → Recommendations → Dashboard

**Video:** Input → Frame Extraction → YOLOv8 → Tracking → Helmet Detection → Statistics → Recommendations

## Pages

| Page | Route | Description |
|------|-------|-------------|
| Home | `/` | Upload forms, live statistics, feature overview |
| Results | `/result/<id>` | Detection output with metrics and media comparison |
| Analytics | `/analytics` | Chart.js dashboards for vehicle and compliance data |
| Recommendations | `/recommendations/<id>` | AI-generated preventive safety measures |

## Sample Output

```
Vehicle Count: 25
Cars: 15
Bikes: 7
Bus: 2
Truck: 1
Helmet Violations: 3
Traffic Density: Medium

Recommendations:
- Wear ISI-certified helmets.
- Increase helmet awareness campaigns.
- Optimize traffic signal timing.
```

## Custom Helmet Model

Place fine-tuned MobileNetV2 weights at:

```
models/helmet_mobilenet.pth
```

The system uses heuristic + feature analysis fallback when custom weights are not available.

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/stats` | GET | Live dashboard statistics (JSON) |
| `/api/analytics` | GET | Analytics chart data (JSON) |

## Configuration

Edit `utils/config.py` to adjust:

- YOLO confidence threshold
- Traffic density thresholds
- Video frame sampling rate
- Maximum upload size

## License

MIT License — Free for educational and research use.
