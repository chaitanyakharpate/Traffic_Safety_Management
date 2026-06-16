"""
SQLite database manager with OOP design.
Handles schema initialization, CRUD, and analytics queries.
"""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from utils.config import Config
from utils.logger import setup_logger

logger = setup_logger("traffic_safety.db")


class DatabaseManager:
    """Manages all SQLite operations for detection sessions and analytics."""

    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or Config.DATABASE_PATH
        self._initialize_schema()

    @contextmanager
    def _get_connection(self):
        """Context manager for database connections."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception as exc:
            conn.rollback()
            logger.error("Database error: %s", exc)
            raise
        finally:
            conn.close()

    def _initialize_schema(self) -> None:
        """Load and execute SQL schema on first run."""
        schema_path = Config.SCHEMA_PATH
        if not schema_path.exists():
            logger.warning("Schema file not found: %s", schema_path)
            return

        with self._get_connection() as conn:
            schema_sql = schema_path.read_text(encoding="utf-8")
            conn.executescript(schema_sql)
        logger.info("Database schema initialized at %s", self.db_path)

    def create_session(
        self,
        filename: str,
        original_path: str,
        file_type: str,
        result_path: str | None = None,
        avg_confidence: float = 0.0,
        traffic_density: str = "Low",
        status: str = "completed",
    ) -> int:
        """Insert a new detection session and return its ID."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO detection_sessions
                (filename, original_path, result_path, file_type, avg_confidence, traffic_density, status)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (filename, original_path, result_path, file_type, avg_confidence, traffic_density, status),
            )
            session_id = cursor.lastrowid
        logger.info("Created detection session ID=%s for %s", session_id, filename)
        return session_id

    def save_vehicle_counts(
        self,
        session_id: int,
        total: int,
        cars: int,
        bikes: int,
        buses: int,
        trucks: int,
    ) -> None:
        """Persist vehicle count breakdown for a session."""
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO vehicle_counts
                (session_id, total_vehicles, cars, bikes, buses, trucks)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, total, cars, bikes, buses, trucks),
            )

    def save_helmet_stats(
        self,
        session_id: int,
        riders: int,
        helmet_count: int,
        no_helmet_count: int,
        compliance_rate: float,
    ) -> None:
        """Persist helmet compliance statistics."""
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO helmet_stats
                (session_id, riders_detected, helmet_count, no_helmet_count, compliance_rate)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, riders, helmet_count, no_helmet_count, compliance_rate),
            )

    def save_recommendations(self, session_id: int, recommendations: list[dict[str, str]]) -> None:
        """Bulk insert AI-generated recommendations."""
        with self._get_connection() as conn:
            conn.executemany(
                """
                INSERT INTO recommendations (session_id, problem, measure, priority)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (session_id, rec["problem"], rec["measure"], rec.get("priority", "medium"))
                    for rec in recommendations
                ],
            )

    def save_frame_analytics(
        self, session_id: int, frame_data: list[dict[str, int]]
    ) -> None:
        """Save per-frame analytics for video sessions."""
        with self._get_connection() as conn:
            conn.executemany(
                """
                INSERT INTO frame_analytics (session_id, frame_number, vehicle_count, violation_count)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (session_id, f["frame_number"], f["vehicle_count"], f["violation_count"])
                    for f in frame_data
                ],
            )

    def get_session(self, session_id: int) -> dict[str, Any] | None:
        """Retrieve full session details with related data."""
        with self._get_connection() as conn:
            session = conn.execute(
                "SELECT * FROM detection_sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if not session:
                return None

            vehicles = conn.execute(
                "SELECT * FROM vehicle_counts WHERE session_id = ?", (session_id,)
            ).fetchone()
            helmets = conn.execute(
                "SELECT * FROM helmet_stats WHERE session_id = ?", (session_id,)
            ).fetchone()
            recommendations = conn.execute(
                "SELECT * FROM recommendations WHERE session_id = ?", (session_id,)
            ).fetchall()

            return {
                "session": dict(session),
                "vehicles": dict(vehicles) if vehicles else {},
                "helmets": dict(helmets) if helmets else {},
                "recommendations": [dict(r) for r in recommendations],
            }

    def get_dashboard_stats(self) -> dict[str, Any]:
        """Aggregate statistics for home page live cards."""
        with self._get_connection() as conn:
            total_sessions = conn.execute(
                "SELECT COUNT(*) AS cnt FROM detection_sessions"
            ).fetchone()["cnt"]

            vehicle_totals = conn.execute(
                """
                SELECT
                    COALESCE(SUM(total_vehicles), 0) AS total_vehicles,
                    COALESCE(SUM(cars), 0) AS cars,
                    COALESCE(SUM(bikes), 0) AS bikes,
                    COALESCE(SUM(buses), 0) AS buses,
                    COALESCE(SUM(trucks), 0) AS trucks
                FROM vehicle_counts
                """
            ).fetchone()

            helmet_totals = conn.execute(
                """
                SELECT
                    COALESCE(SUM(no_helmet_count), 0) AS violations,
                    COALESCE(AVG(compliance_rate), 0) AS avg_compliance
                FROM helmet_stats
                """
            ).fetchone()

            density_counts = conn.execute(
                """
                SELECT traffic_density, COUNT(*) AS cnt
                FROM detection_sessions
                WHERE traffic_density IS NOT NULL
                GROUP BY traffic_density
                """
            ).fetchall()

        density_map = {row["traffic_density"]: row["cnt"] for row in density_counts}
        dominant_density = max(density_map, key=density_map.get) if density_map else "Low"

        return {
            "total_sessions": total_sessions,
            "total_vehicles": vehicle_totals["total_vehicles"],
            "cars": vehicle_totals["cars"],
            "bikes": vehicle_totals["bikes"],
            "buses": vehicle_totals["buses"],
            "trucks": vehicle_totals["trucks"],
            "helmet_violations": helmet_totals["violations"],
            "avg_compliance": round(helmet_totals["avg_compliance"], 1),
            "dominant_density": dominant_density,
        }

    def get_analytics_data(self) -> dict[str, Any]:
        """Retrieve data for Chart.js analytics page."""
        with self._get_connection() as conn:
            vehicle_distribution = conn.execute(
                """
                SELECT
                    COALESCE(SUM(cars), 0) AS cars,
                    COALESCE(SUM(bikes), 0) AS bikes,
                    COALESCE(SUM(buses), 0) AS buses,
                    COALESCE(SUM(trucks), 0) AS trucks
                FROM vehicle_counts
                """
            ).fetchone()

            helmet_compliance = conn.execute(
                """
                SELECT
                    COALESCE(SUM(helmet_count), 0) AS with_helmet,
                    COALESCE(SUM(no_helmet_count), 0) AS without_helmet
                FROM helmet_stats
                """
            ).fetchone()

            density_sessions = conn.execute(
                """
                SELECT traffic_density, COUNT(*) AS count
                FROM detection_sessions
                GROUP BY traffic_density
                """
            ).fetchall()

            recent_sessions = conn.execute(
                """
                SELECT ds.id, ds.filename, ds.processed_at, ds.traffic_density,
                       vc.total_vehicles, hs.compliance_rate
                FROM detection_sessions ds
                LEFT JOIN vehicle_counts vc ON ds.id = vc.session_id
                LEFT JOIN helmet_stats hs ON ds.id = hs.session_id
                ORDER BY ds.processed_at DESC
                LIMIT 10
                """
            ).fetchall()

        return {
            "vehicle_distribution": dict(vehicle_distribution),
            "helmet_compliance": dict(helmet_compliance),
            "density_sessions": [dict(d) for d in density_sessions],
            "recent_sessions": [dict(s) for s in recent_sessions],
        }

    def get_all_sessions(self) -> list[dict[str, Any]]:
        """List all detection sessions for navigation."""
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT ds.*, vc.total_vehicles, hs.no_helmet_count
                FROM detection_sessions ds
                LEFT JOIN vehicle_counts vc ON ds.id = vc.session_id
                LEFT JOIN helmet_stats hs ON ds.id = hs.session_id
                ORDER BY ds.processed_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]
