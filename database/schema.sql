-- Smart Traffic Safety System - SQLite Schema

CREATE TABLE IF NOT EXISTS detection_sessions (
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

CREATE TABLE IF NOT EXISTS vehicle_counts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      INTEGER NOT NULL,
    total_vehicles  INTEGER DEFAULT 0,
    cars            INTEGER DEFAULT 0,
    bikes           INTEGER DEFAULT 0,
    buses           INTEGER DEFAULT 0,
    trucks          INTEGER DEFAULT 0,
    FOREIGN KEY (session_id) REFERENCES detection_sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS helmet_stats (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id          INTEGER NOT NULL,
    riders_detected     INTEGER DEFAULT 0,
    helmet_count        INTEGER DEFAULT 0,
    no_helmet_count     INTEGER DEFAULT 0,
    compliance_rate     REAL DEFAULT 0.0,
    FOREIGN KEY (session_id) REFERENCES detection_sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS recommendations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      INTEGER NOT NULL,
    problem         TEXT NOT NULL,
    measure         TEXT NOT NULL,
    priority        TEXT DEFAULT 'medium',
    FOREIGN KEY (session_id) REFERENCES detection_sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS frame_analytics (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      INTEGER NOT NULL,
    frame_number    INTEGER NOT NULL,
    vehicle_count   INTEGER DEFAULT 0,
    violation_count INTEGER DEFAULT 0,
    FOREIGN KEY (session_id) REFERENCES detection_sessions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_sessions_processed ON detection_sessions(processed_at);
CREATE INDEX IF NOT EXISTS idx_vehicle_counts_session ON vehicle_counts(session_id);
CREATE INDEX IF NOT EXISTS idx_helmet_stats_session ON helmet_stats(session_id);
