"""Support level detector plugins."""
from .base import BaseSupportDetector, combine_detections
from .ma_support import MASupport
from .bollinger import BollingerSupport
from .prior_low import PriorLowSupport
from .box_range import BoxRangeSupport
from .trend_line import TrendLineSupport
from .volume_cluster import VolumeClusterSupport
from .round_number import RoundNumberSupport

__all__ = [
    "BaseSupportDetector", "combine_detections",
    "MASupport", "BollingerSupport", "PriorLowSupport",
    "BoxRangeSupport", "TrendLineSupport", "VolumeClusterSupport",
    "RoundNumberSupport",
]
