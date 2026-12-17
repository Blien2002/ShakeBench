"""Rounded visual rings with the existing hollow-cylinder collision geometry."""

# Imports
import numpy as np
from robosuite.utils.mjcf_utils import array_to_string

from shakebench.models.objects.mjcf import FixedMJCFObject


# Public API
def make_ring(name, *, outer_radius, inner_radius, half_height, segments, rgba):
    """Load one of the task's two fixed ring shapes, preserving its object name."""
    shapes = {"large": (0.055, 0.030), "small": (0.045, 0.024)}
    for variant, radii in shapes.items():
        if np.allclose([outer_radius, inner_radius, half_height, segments], [*radii, 0.0135, 16], rtol=0, atol=1e-12):
            ring = FixedMJCFObject(f"rings/{variant}.xml", name=name)
            ring.asset.find(f"material[@name='{name}_satin']").set("rgba", array_to_string(rgba))
            return ring
    raise ValueError("only the registered large/small ring MJCF shapes are supported")
