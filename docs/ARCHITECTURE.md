# Smart Traffic Safety and Helmet Violation Detection System

## 1. System Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         PRESENTATION LAYER                              │
│  index.html │ result.html │ analytics.html │ recommendations.html       │
│  static/css/style.css │ static/js/main.js │ static/js/charts.js         │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ HTTP (Flask Routes)
┌───────────────────────────────────▼─────────────────────────────────────┐
│                         APPLICATION LAYER (app.py)                      │
│  Upload Handler │ Session Manager │ Route Controller │ Error Handler   │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
        ┌───────────────────────────┼───────────────────────────┐
        ▼                           ▼                           ▼
┌───────────────┐         ┌─────────────────┐         ┌─────────────────┐
│ ImageProcessor│         │ VideoProcessor  │         │ Recommendation  │
│ (utils/)      │         │ (utils/)        │         │ Engine (utils/) │
└───────┬───────┘         └────────┬────────┘         └────────┬────────┘
        │                          │                           │
        └──────────────────────────┼───────────────────────────┘
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      COMPUTER VISION / ML LAYER                         │
│  YOLOv8 VehicleDetector │ HelmetDetector (MobileNetV2 + ResNet50)      │
│  TrafficAnalyzer │ EasyOCR (optional plate text)                        │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         DATA LAYER (SQLite)                             │
│  detection_sessions │ vehicle_counts │ helmet_stats │ recommendations  │
└─────────────────────────────────────────────────────────────────────────┘
```

### Processing Pipelines

**Image Flow:**
Input → YOLOv8 Vehicle Detection → Helmet Detection on rider crops →
Vehicle Counting → Traffic Density → AI Recommendations → DB + Dashboard

**Video Flow:**
Input → Frame Extraction (sampled) → YOLOv8 per frame → Simple IoU Tracking →
Helmet Detection → Aggregate Statistics → Violation Analysis → DB + Dashboard

---

## 2. Folder Structure

```
traffic_safety_system/
├── app.py                          # Flask entry point
├── requirements.txt
├── README.md
├── docs/
│   └── ARCHITECTURE.md
├── models/                         # Downloaded YOLO / classifier weights
│   └── .gitkeep
├── database/
│   ├── __init__.py
│   ├── db_manager.py               # SQLite OOP manager
│   └── schema.sql
├── vehicle_detection/
│   ├── __init__.py
│   └── yolo_detector.py            # YOLOv8 vehicle detection
├── helmet_detection/
│   ├── __init__.py
│   ├── mobilenet_classifier.py     # MobileNetV2 helmet classifier
│   └── resnet_validator.py         # ResNet50 secondary validation
├── utils/
│   ├── __init__.py
│   ├── config.py                   # App configuration
│   ├── logger.py                   # Logging setup
│   ├── image_processor.py          # Image pipeline orchestrator
│   ├── video_processor.py          # Video pipeline orchestrator
│   ├── traffic_analyzer.py         # Density & counting logic
│   ├── recommendation_engine.py    # AI preventive measures
│   └── ocr_engine.py               # EasyOCR wrapper
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   ├── js/charts.js
│   ├── uploads/                    # User uploads
│   └── results/                    # Processed outputs
└── templates/
    ├── base.html
    ├── index.html
    ├── result.html
    ├── analytics.html
    └── recommendations.html
```

---

## 3. Model Selection Rationale

| Task | Model | Rationale |
|------|-------|-----------|
| Vehicle Detection | **YOLOv8n** (Ultralytics) | State-of-the-art real-time object detection; COCO pretrained weights include car, motorcycle, bus, truck; fast inference suitable for video frames |
| Helmet Classification | **MobileNetV2** (ImageNet) | Lightweight, mobile-friendly transfer learning backbone; ideal for classifying cropped rider head regions (Helmet / No Helmet) with low latency |
| Helmet Validation | **ResNet50** (ImageNet) | Deeper features for secondary confirmation on uncertain MobileNetV2 predictions; reduces false positives on helmet violations |
| OCR (optional) | **EasyOCR** | License plate / signage text extraction for extended traffic monitoring scenarios |
| Tracking | **OpenCV + IoU** | Simple, dependency-free multi-frame association for video without heavy SORT/DeepSORT overhead |

**Design Decision:** YOLOv8 handles spatial localization; MobileNetV2 + ResNet50 ensemble handles fine-grained helmet classification on motorcycle bounding-box upper crops. Heuristic color/shape analysis provides robust fallback when custom fine-tuned weights are unavailable.

---

## 4. Database Schema

```sql
-- Core session record for each upload/analysis
CREATE TABLE detection_sessions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    filename        TEXT NOT NULL,
    original_path   TEXT NOT NULL,
    result_path     TEXT,
    file_type       TEXT NOT NULL CHECK(file_type IN ('image', 'video')),
    processed_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    avg_confidence  REAL DEFAULT 0.0,
    traffic_density TEXT CHECK(traffic_density IN ('Low', 'Medium', 'High')),
    status          TEXT DEFAULT 'completed'
);

-- Vehicle count breakdown per session
CREATE TABLE vehicle_counts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      INTEGER NOT NULL,
    total_vehicles  INTEGER DEFAULT 0,
    cars            INTEGER DEFAULT 0,
    bikes           INTEGER DEFAULT 0,
    buses           INTEGER DEFAULT 0,
    trucks          INTEGER DEFAULT 0,
    FOREIGN KEY (session_id) REFERENCES detection_sessions(id)
);

-- Helmet compliance statistics
CREATE TABLE helmet_stats (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id          INTEGER NOT NULL,
    riders_detected     INTEGER DEFAULT 0,
    helmet_count        INTEGER DEFAULT 0,
    no_helmet_count     INTEGER DEFAULT 0,
    compliance_rate     REAL DEFAULT 0.0,
    FOREIGN KEY (session_id) REFERENCES detection_sessions(id)
);

-- AI-generated recommendations
CREATE TABLE recommendations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      INTEGER NOT NULL,
    problem         TEXT NOT NULL,
    measure         TEXT NOT NULL,
    priority        TEXT DEFAULT 'medium',
    FOREIGN KEY (session_id) REFERENCES detection_sessions(id)
);

-- Frame-level analytics for video sessions
CREATE TABLE frame_analytics (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      INTEGER NOT NULL,
    frame_number    INTEGER NOT NULL,
    vehicle_count   INTEGER DEFAULT 0,
    violation_count INTEGER DEFAULT 0,
    FOREIGN KEY (session_id) REFERENCES detection_sessions(id)
);
```

---

## 5. UI Wireframe

### Home Page (`/`)
```
┌──────────────────────────────────────────────────────────────┐
│  [Logo] Smart Traffic Safety System          [Nav Links]     │
├──────────────────────────────────────────────────────────────┤
│  HERO: AI-Powered Traffic Monitoring & Helmet Detection      │
│  [Upload Image]  [Upload Video]  drag-and-drop zones         │
├──────────────────────────────────────────────────────────────┤
│  LIVE STATS CARDS (from DB aggregates)                       │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐            │
│  │ Total   │ │ Helmet  │ │ Sessions│ │ Density │            │
│  │ Vehicles│ │ Violations│ │ Count │ │ Avg     │            │
│  └─────────┘ └─────────┘ └─────────┘ └─────────┘            │
├──────────────────────────────────────────────────────────────┤
│  FEATURES GRID: Detection │ Analytics │ Recommendations     │
└──────────────────────────────────────────────────────────────┘
```

### Results Page (`/result/<id>`)
```
┌──────────────────────────────────────────────────────────────┐
│  Original Image          │  Processed Image (bbox overlay)   │
├──────────────────────────────────────────────────────────────┤
│  Vehicle Count: 25  │ Cars: 15 │ Bikes: 7 │ Bus: 2 │ Truck:1│
│  Helmet Violations: 3 │ Traffic Density: Medium │ Conf: 87%  │
├──────────────────────────────────────────────────────────────┤
│  [View Analytics]  [View Recommendations]  [Upload New]      │
└──────────────────────────────────────────────────────────────┘
```

### Analytics Page (`/analytics`)
```
┌──────────────────────────────────────────────────────────────┐
│  Chart.js: Vehicle Distribution (Doughnut)                   │
│  Chart.js: Helmet Compliance Rate (Bar)                      │
│  Chart.js: Traffic Density Over Sessions (Line)              │
└──────────────────────────────────────────────────────────────┘
```

### Recommendations Page (`/recommendations/<id>`)
```
┌──────────────────────────────────────────────────────────────┐
│  Detected Problems (cards with severity badges)              │
│  AI Preventive Measures (bullet list, categorized)           │
│  Traffic Safety Suggestions                                  │
└──────────────────────────────────────────────────────────────┘
```

---

## 6. Implementation Roadmap

| Phase | Tasks | Deliverables |
|-------|-------|--------------|
| **Phase 1** | Project scaffold, config, logging, DB schema | Folder structure, `db_manager.py`, `schema.sql` |
| **Phase 2** | ML modules | `yolo_detector.py`, `mobilenet_classifier.py`, `resnet_validator.py` |
| **Phase 3** | Processing pipelines | `image_processor.py`, `video_processor.py`, `traffic_analyzer.py` |
| **Phase 4** | Recommendation engine | `recommendation_engine.py`, OCR wrapper |
| **Phase 5** | Flask routes & API | `app.py` with upload, result, analytics endpoints |
| **Phase 6** | Frontend | Templates, dark theme CSS, Chart.js integration |
| **Phase 7** | Documentation & testing | README, requirements, smoke test |

---

*Proceed to code generation following this architecture.*
