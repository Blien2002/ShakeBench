"""The shared Ring wooden pedestal, unchanged geometry and free-body design masses."""

import xml.etree.ElementTree as ET

import numpy as np
from robosuite.utils.mjcf_utils import array_to_string

from shakebench.models import xml_path_completion
from shakebench.models.objects.ring_board import add_ring_board

PEG_RADIUS_M = 0.018
PEG_TOP_RADIUS_M = 0.009
PEG_HEIGHT_M = 0.120
PEG_HEAD_RADIUS_M = 0.0125
PEG_MASS_KG = 0.135


def add_ring_peg(asset, peg, contact, *, free=True):
    """Attach the original base, taper and cap; return base and shaft contact names."""
    board_contact_names = add_ring_board(asset, peg, contact, mass_kg=0.09 if free else 0.0)
    shaft_height = PEG_HEIGHT_M - PEG_HEAD_RADIUS_M
    # A convex frustum uses the same mesh for collision and appearance.
    # Duplicate the seam positions so the two edges have independent texture coordinates.
    angles = 2 * np.pi * (np.arange(65) % 64) / 64 + np.pi
    vertices = [
        [radius * np.cos(a), radius * np.sin(a), z]
        for radius, z in ((PEG_RADIUS_M, 0), (PEG_TOP_RADIUS_M, shaft_height))
        for a in angles
    ]
    faces = []
    for i in range(64):
        j = i + 1
        faces.extend([[i, j, j + 65], [i, j + 65, i + 65]])
    for i in range(1, 63):
        faces.extend([[0, i + 1, i], [65, 65 + i, 66 + i]])
    # Develop the frustum into an annular sector: equal physical texture scale
    # along and around the taper, rather than stretching a rectangular UV strip.
    slant = np.hypot(shaft_height, PEG_RADIUS_M - PEG_TOP_RADIUS_M)
    sector = np.linspace(-np.pi, np.pi, 65) * (PEG_RADIUS_M - PEG_TOP_RADIUS_M) / slant
    radii = np.array([PEG_RADIUS_M, PEG_TOP_RADIUS_M]) * slant / (PEG_RADIUS_M - PEG_TOP_RADIUS_M)
    # The source is 1024x512: a 160x80 mm patch keeps its texels square.
    uv = [[(r * np.cos(a) - radii.mean()) / 0.16 + 0.5, r * np.sin(a) / 0.08 + 0.5] for r in radii for a in sector]
    ET.SubElement(
        asset,
        "mesh",
        name="ring_peg_frustum",
        vertex=array_to_string(np.asarray(vertices).ravel()),
        face=array_to_string(np.asarray(faces).ravel()),
        texcoord=array_to_string(np.asarray(uv).ravel()),
    )
    ET.SubElement(
        asset,
        "texture",
        name="peg_fine_wood_texture",
        type="2d",
        file=xml_path_completion("textures/ambientcg_wood095_color_1k.png"),
    )
    ET.SubElement(
        asset,
        "material",
        name="peg_fine_wood",
        texture="peg_fine_wood_texture",
        texrepeat="1 1",
        rgba="0.94 0.98 1 1",
        emission="0.26",
        specular="0.08",
        shininess="0.12",
    )
    shapes = (
        ("shaft", {"type": "mesh", "mesh": "ring_peg_frustum"}),
        ("cap", {"type": "sphere", "size": str(PEG_HEAD_RADIUS_M), "pos": f"0 0 {shaft_height}"}),
    )
    peg_contact_names = []
    peg_masses = {"shaft": 0.04, "cap": 0.005}
    for name, attributes in shapes:
        peg_contact_names.append(f"ring_peg_{name}_collision")
        for visual in (False, True):
            ET.SubElement(
                peg,
                "geom",
                name=f"ring_peg_{name}_{'visual' if visual else 'collision'}",
                **attributes,
                group=str(int(visual)),
                contype="0" if visual else "1",
                conaffinity="0" if visual else "1",
                mass=str(peg_masses[name] if free and not visual else 0),
                material="peg_fine_wood",
            )
    return board_contact_names, peg_contact_names
