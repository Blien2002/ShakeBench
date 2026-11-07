"""A compact solid wooden base for the ring-stacking peg."""

import xml.etree.ElementTree as ET

import numpy as np
from robosuite.utils.mjcf_utils import array_to_string, xml_path_completion

BOARD_RADIUS_M = 0.062
BOARD_HEIGHT_M = 0.012


def add_ring_board(asset, body, contact_attributes, *, mass_kg=0.0):
    """Attach a flat-faced support mesh and round visual with their tops at z=0."""
    # A polygonal face gives MJWarp multiple support points instead of one cylinder rim contact.
    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    vertices = [
        [BOARD_RADIUS_M * np.cos(angle), BOARD_RADIUS_M * np.sin(angle), z]
        for z in (-BOARD_HEIGHT_M / 2, BOARD_HEIGHT_M / 2)
        for angle in angles
    ]
    ET.SubElement(
        asset,
        "mesh",
        name="ring_board_support_mesh",
        vertex=array_to_string(np.asarray(vertices).ravel()),
    )
    ET.SubElement(
        asset,
        "texture",
        name="ring_wood_texture",
        type="2d",
        file=xml_path_completion("textures/light-wood.png"),
    )
    ET.SubElement(
        asset,
        "material",
        name="ring_wood",
        texture="ring_wood_texture",
        texrepeat="1 1",
        specular="0.12",
        shininess="0.15",
    )
    names = ["ring_board_floor_collision"]
    floor_height = BOARD_HEIGHT_M
    for visual in (False, True):
        shape = (
            {"type": "cylinder", "size": f"{BOARD_RADIUS_M} {floor_height / 2}"}
            if visual
            else {"type": "mesh", "mesh": "ring_board_support_mesh"}
        )
        ET.SubElement(
            body,
            "geom",
            name="ring_board_floor_visual" if visual else names[0],
            **shape,
            pos=f"0 0 {-floor_height / 2}",
            material="ring_wood",
            mass=str(0.0 if visual else mass_kg),
            group=str(int(visual)),
            contype="0" if visual else "1",
            conaffinity="0" if visual else "1",
            **({} if visual else contact_attributes),
        )
    return names
