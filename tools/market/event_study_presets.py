"""Compatibility re-export of pure Event Study presets from core.event_study.presets."""
from core.event_study.presets import (
    APPLE_IPHONE_PRESET,
    FED_FOMC_PRESET,
    NVIDIA_GTC_PRESET,
    PRESET_REGISTRY,
    TESLA_EVENTS_PRESET,
    EventPresetCatalog,
    EventPresetItem,
    get_preset_catalog,
    list_event_presets,
)

__all__ = [
    "EventPresetItem",
    "EventPresetCatalog",
    "APPLE_IPHONE_PRESET",
    "NVIDIA_GTC_PRESET",
    "TESLA_EVENTS_PRESET",
    "FED_FOMC_PRESET",
    "PRESET_REGISTRY",
    "list_event_presets",
    "get_preset_catalog",
]
