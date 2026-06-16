"""
Traffic density analysis and vehicle counting utilities.
"""

from dataclasses import dataclass

from utils.config import Config
from utils.logger import setup_logger

logger = setup_logger("traffic_safety.analyzer")


@dataclass
class TrafficAnalysis:
    """Complete traffic analysis result."""

    total_vehicles: int
    cars: int
    bikes: int
    buses: int
    trucks: int
    traffic_density: str
    density_score: float


class TrafficAnalyzer:
    """Calculates vehicle counts and traffic density levels."""

    DENSITY_LEVELS = ("Low", "Medium", "High")

    def analyze(self, counts: dict[str, int]) -> TrafficAnalysis:
        """
        Compute traffic statistics from vehicle count dictionary.

        Args:
            counts: Dict with keys car, motorcycle, bus, truck.

        Returns:
            TrafficAnalysis with density classification.
        """
        cars = counts.get("car", 0)
        bikes = counts.get("motorcycle", 0)
        buses = counts.get("bus", 0)
        trucks = counts.get("truck", 0)
        total = cars + bikes + buses + trucks

        density, score = self._calculate_density(total)

        logger.info(
            "Traffic analysis: total=%d, density=%s (cars=%d, bikes=%d, bus=%d, truck=%d)",
            total, density, cars, bikes, buses, trucks,
        )

        return TrafficAnalysis(
            total_vehicles=total,
            cars=cars,
            bikes=bikes,
            buses=buses,
            trucks=trucks,
            traffic_density=density,
            density_score=score,
        )

    def _calculate_density(self, total: int) -> tuple[str, float]:
        """Map vehicle count to density level."""
        if total <= Config.DENSITY_LOW_MAX:
            return "Low", total / Config.DENSITY_LOW_MAX
        if total <= Config.DENSITY_MEDIUM_MAX:
            return "Medium", total / Config.DENSITY_MEDIUM_MAX
        return "High", min(1.0, total / (Config.DENSITY_MEDIUM_MAX * 2))

    def aggregate_frame_counts(self, frame_counts: list[dict[str, int]]) -> dict[str, int]:
        """
        Aggregate vehicle counts across video frames using max per category.
        Prevents double-counting while capturing peak traffic.
        """
        aggregated = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
        for counts in frame_counts:
            for key in aggregated:
                aggregated[key] = max(aggregated[key], counts.get(key, 0))
        return aggregated

    def compute_compliance_rate(self, helmet_count: int, no_helmet_count: int) -> float:
        """Calculate helmet compliance percentage."""
        total = helmet_count + no_helmet_count
        if total == 0:
            return 100.0
        return round((helmet_count / total) * 100, 1)
