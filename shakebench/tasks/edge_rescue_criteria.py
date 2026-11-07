"""Versioned EdgeRescue outcomes, independent of vibration and physical state assets."""

MIN_SAFE_PROJECTION_FRACTION = 2 / 3
COLLECTION_SAFE_PROJECTION_FRACTION = 0.75
HOLD_DURATION_S = 0.75
SUCCESS_PROTOCOL_VERSION = "shakebench.edge_rescue.success.1"


def edge_rescue_success_criteria(state, *, purpose="evaluation"):
    """Resolve a fresh outcome contract; legacy footprint goals remain unchanged."""
    if purpose not in ("evaluation", "collection"):
        raise ValueError("EdgeRescue success purpose must be evaluation or collection")
    version = state["task"]["version"]
    rule = "whole_footprint"
    if version >= 3:
        rule = "projected_area_fraction"
    elif version >= 2 and state["variant"] == "thermos_side":
        rule = "object_center"
    return {
        "protocol_version": SUCCESS_PROTOCOL_VERSION,
        "purpose": purpose,
        "safe_zone_rule": rule,
        "safe_projection_min_fraction": (
            (COLLECTION_SAFE_PROJECTION_FRACTION if purpose == "collection" else MIN_SAFE_PROJECTION_FRACTION)
            if rule == "projected_area_fraction"
            else None
        ),
        "hold_rule": "continuous",
        "hold_duration_s": HOLD_DURATION_S,
    }
