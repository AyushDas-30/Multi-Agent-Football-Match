"""Match analytics layer consuming authoritative simulation events and states (§5, §15)."""

from analytics.reports.match_analytics import (
    MatchAnalyticsReport,
    ShotMapPoint,
    build_match_analytics_report,
)

__all__ = [
    "MatchAnalyticsReport",
    "ShotMapPoint",
    "build_match_analytics_report",
]
