import pandas as pd

INPUT_COLUMNS = [
    "concurrent_sessions", "uplink_utilization", "available_capacity",
    "packet_loss", "background_traffic", "access_point_load",
    "redundancy_available", "exam_session"
]

def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Same deterministic feature transformation for training and inference."""
    x = frame[INPUT_COLUMNS].copy()
    capacity = x["available_capacity"].clip(lower=1)
    x["sessions_per_100mbps"] = x["concurrent_sessions"] / capacity * 100
    x["background_capacity_ratio"] = x["background_traffic"] / capacity
    x["combined_network_pressure"] = (
        (x["uplink_utilization"] / 100.0) *
        (x["background_traffic"] / capacity)
    )
    return x
