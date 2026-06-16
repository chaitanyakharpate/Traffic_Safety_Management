"""
AI-powered preventive safety recommendation engine.
Generates dynamic traffic safety measures based on detection results.
"""

from dataclasses import dataclass

from utils.logger import setup_logger

logger = setup_logger("traffic_safety.recommendations")


@dataclass
class Recommendation:
    """Single preventive measure recommendation."""

    problem: str
    measure: str
    priority: str = "medium"


class RecommendationEngine:
    """
    Rule-based AI recommendation engine.
    Generates contextual preventive safety measures from analysis data.
    """

    HELMET_MEASURES = [
        "Wear ISI-certified helmets at all times while riding.",
        "Increase helmet awareness campaigns in high-violation zones.",
        "Conduct traffic safety workshops for two-wheeler riders.",
        "Install smart traffic monitoring cameras at key intersections.",
        "Enforce strict helmet compliance with automated violation detection.",
    ]

    DENSITY_MEASURES = [
        "Use alternate routes to avoid congested areas.",
        "Optimize traffic signal timing based on real-time density data.",
        "Deploy traffic officers at peak congestion points.",
        "Implement smart traffic management with adaptive signals.",
        "Enable real-time traffic updates via mobile applications.",
    ]

    VEHICLE_COUNT_MEASURES = [
        "Encourage public transport to reduce private vehicle usage.",
        "Introduce congestion control measures during peak hours.",
        "Monitor peak-hour traffic flow with automated analytics.",
        "Implement carpooling incentives and HOV lanes.",
        "Expand metro and bus services in high-traffic corridors.",
    ]

    GENERAL_MEASURES = [
        "Maintain safe following distance between vehicles.",
        "Follow speed limits and traffic signal rules.",
        "Regular vehicle maintenance ensures road safety.",
        "Report traffic violations through official channels.",
    ]

    def generate(
        self,
        no_helmet_count: int,
        riders_detected: int,
        traffic_density: str,
        total_vehicles: int,
        compliance_rate: float,
    ) -> list[dict[str, str]]:
        """
        Generate dynamic recommendations based on detection analysis.

        Args:
            no_helmet_count: Number of helmet violations detected.
            riders_detected: Total riders/motorcycles analyzed.
            traffic_density: Low, Medium, or High.
            total_vehicles: Total vehicle count.
            compliance_rate: Helmet compliance percentage.

        Returns:
            List of recommendation dictionaries for database storage.
        """
        recommendations: list[Recommendation] = []
        problems: list[str] = []

        violation_ratio = no_helmet_count / max(riders_detected, 1)

        if no_helmet_count > 0:
            problems.append(
                f"{no_helmet_count} rider(s) detected without helmets "
                f"({100 - compliance_rate:.0f}% non-compliance)"
            )
            priority = "high" if violation_ratio > 0.5 else "medium"
            for measure in self.HELMET_MEASURES[:3 if violation_ratio <= 0.5 else 5]:
                recommendations.append(Recommendation(
                    problem="Helmet Violations Detected",
                    measure=measure,
                    priority=priority,
                ))

        if traffic_density == "High":
            problems.append("High traffic density detected in monitored area")
            for measure in self.DENSITY_MEASURES:
                recommendations.append(Recommendation(
                    problem="High Traffic Density",
                    measure=measure,
                    priority="high",
                ))
        elif traffic_density == "Medium":
            problems.append("Moderate traffic density observed")
            for measure in self.DENSITY_MEASURES[:3]:
                recommendations.append(Recommendation(
                    problem="Moderate Traffic Density",
                    measure=measure,
                    priority="medium",
                ))

        if total_vehicles > 25:
            problems.append(f"Excessive vehicle count ({total_vehicles} vehicles detected)")
            for measure in self.VEHICLE_COUNT_MEASURES[:4]:
                recommendations.append(Recommendation(
                    problem="Excessive Vehicle Volume",
                    measure=measure,
                    priority="high" if total_vehicles > 40 else "medium",
                ))

        if not recommendations:
            problems.append("No critical violations detected")
            for measure in self.GENERAL_MEASURES[:3]:
                recommendations.append(Recommendation(
                    problem="General Traffic Safety",
                    measure=measure,
                    priority="low",
                ))

        logger.info("Generated %d recommendations for %d problems", len(recommendations), len(problems))

        return [
            {"problem": r.problem, "measure": r.measure, "priority": r.priority}
            for r in recommendations
        ]

    def get_problems_summary(
        self,
        no_helmet_count: int,
        traffic_density: str,
        total_vehicles: int,
        compliance_rate: float,
    ) -> list[dict[str, str]]:
        """Return detected problems list for recommendations page display."""
        problems = []

        if no_helmet_count > 0:
            problems.append({
                "title": "Helmet Violations",
                "description": f"{no_helmet_count} riders without helmets detected.",
                "severity": "danger" if no_helmet_count >= 3 else "warning",
            })

        if traffic_density == "High":
            problems.append({
                "title": "High Traffic Density",
                "description": "Traffic congestion levels are critically high.",
                "severity": "danger",
            })
        elif traffic_density == "Medium":
            problems.append({
                "title": "Moderate Traffic Density",
                "description": "Traffic flow is manageable but requires monitoring.",
                "severity": "warning",
            })

        if total_vehicles > 25:
            problems.append({
                "title": "High Vehicle Volume",
                "description": f"{total_vehicles} vehicles detected exceeding normal thresholds.",
                "severity": "warning",
            })

        if compliance_rate < 70 and no_helmet_count > 0:
            problems.append({
                "title": "Low Helmet Compliance",
                "description": f"Compliance rate at {compliance_rate:.1f}% — below safety standards.",
                "severity": "danger",
            })

        if not problems:
            problems.append({
                "title": "Traffic Conditions Normal",
                "description": "No critical safety issues detected in this session.",
                "severity": "success",
            })

        return problems
