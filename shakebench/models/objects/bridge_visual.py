"""Bridge mounting hardware and a Push-T-style visual target decal."""

import xml.etree.ElementTree as ET

import numpy as np

from shakebench.tasks import bridge as b


def _beveled_tab_mesh(asset):
    """40 x 18 x 6 mm machined tab, inside its unchanged box collider."""
    vertices = []
    # The 0.8 mm bevel catches light without adding a raised support surface.
    for z, inset in ((-0.003, 0.0008), (-0.0022, 0), (0.0022, 0), (0.003, 0.0008)):
        x, y, chamfer = 0.020 - inset, 0.009 - inset, 0.0025
        ring = [
            (-x + chamfer, -y),
            (x - chamfer, -y),
            (x, -y + chamfer),
            (x, y - chamfer),
            (x - chamfer, y),
            (-x + chamfer, y),
            (-x, y - chamfer),
            (-x, -y + chamfer),
        ]
        vertices.extend([[u, v, z] for u, v in ring])
    faces = []
    for ring in range(3):
        for j in range(8):
            a, c = ring * 8 + j, ring * 8 + (j + 1) % 8
            faces.extend([[a, c, c + 8], [a, c + 8, a + 8]])
    for j in range(1, 7):
        faces.extend([[0, j + 1, j], [24, 24 + j, 25 + j]])
    ET.SubElement(
        asset,
        "mesh",
        name="bridge_mount_tab_mesh",
        vertex=b._fmt(np.asarray(vertices).ravel()),
        face=b._fmt(np.asarray(faces).ravel()),
    )


def add_legacy_mount_assets(asset):
    _beveled_tab_mesh(asset)
    ET.SubElement(asset, "material", name="bridge_mount_steel", rgba=".42 .45 .47 1", specular=".48", shininess=".28")
    ET.SubElement(asset, "material", name="bridge_mount_fastener", rgba=".58 .61 .63 1", specular=".62", shininess=".4")


def _visual(parent, name, **attrs):
    return ET.SubElement(parent, "geom", name=name, group="1", contype="0", conaffinity="0", mass="0", **attrs)


def add_legacy_mount_visual(fixed, side):
    """Two visible fasteners on each chamfered, deck-flush mounting ear."""
    prefix = f"bridge_fixed_ear_{side}"
    _visual(
        fixed,
        f"{prefix}_visual",
        type="mesh",
        mesh="bridge_mount_tab_mesh",
        pos=b._fmt([0, side * 0.033, -0.022]),
        material="bridge_mount_steel",
    )
    for index, x in enumerate((-0.010, 0.010)):
        _visual(
            fixed,
            f"{prefix}_washer_{index}",
            type="cylinder",
            size=".0044 .0004",
            pos=b._fmt([x, side * 0.033, -0.0186]),
            rgba=".25 .28 .30 1",
        )
        _visual(
            fixed,
            f"{prefix}_bolt_{index}",
            type="cylinder",
            size=".0028 .0013",
            pos=b._fmt([x, side * 0.033, -0.0169]),
            material="bridge_mount_fastener",
        )
        # A shallow cross recess remains visible at the acceptance camera scale.
        for axis in range(2):
            size = [0.0019, 0.00035, 0.00003]
            if axis:
                size[:2] = size[1::-1]
            _visual(
                fixed,
                f"{prefix}_recess_{index}_{axis}",
                type="box",
                size=b._fmt(size),
                pos=b._fmt([x, side * 0.033, -0.01557]),
                rgba=".08 .09 .10 1",
            )


def _socket_collar_mesh(asset):
    """Low socket with bevels, a fine machining groove and continuous brushed UVs."""
    profile = [
        (-0.006, 0.0252),
        (-0.0052, 0.0256),
        (0.0015, 0.0256),
        (0.00175, 0.0254),
        (0.00205, 0.0254),
        (0.0023, 0.0256),
        (0.0050, 0.0256),
        (0.006, 0.0250),
        (0.006, 0.0244),
        (-0.006, 0.0244),
    ]
    vertices, texcoords, faces = [], [], []
    for z, half in profile:
        cut = 0.001
        ring = [
            (-half + cut, -half),
            (half - cut, -half),
            (half, -half + cut),
            (half, half - cut),
            (half - cut, half),
            (-half + cut, half),
            (-half, half - cut),
            (-half, -half + cut),
        ]
        for j, (x, y) in enumerate(ring + ring[:1]):
            vertices.append([x, y, z])
            texcoords.append([j / 8, (z + 0.006) / 0.012])
    for ring in range(len(profile)):
        following = (ring + 1) % len(profile)
        for j in range(8):
            a, c, d, e = ring * 9 + j, ring * 9 + j + 1, following * 9 + j + 1, following * 9 + j
            faces.extend([[a, c, d], [a, d, e]])
    ET.SubElement(
        asset,
        "mesh",
        name="bridge_mount_collar_mesh",
        vertex=b._fmt(np.asarray(vertices).ravel()),
        face=b._fmt(np.asarray(faces).ravel()),
        texcoord=b._fmt(np.asarray(texcoords).ravel()),
    )


def add_mount_assets(asset):
    _socket_collar_mesh(asset)
    ET.SubElement(
        asset,
        "texture",
        name="bridge_mount_brushed",
        type="2d",
        builtin="flat",
        width="4",
        height="64",
        rgb1=".61 .63 .66",
        mark="random",
        markrgb=".585 .605 .635",
        random=".16",
    )
    ET.SubElement(
        asset,
        "material",
        name="bridge_mount_steel",
        texture="bridge_mount_brushed",
        texrepeat="2 1",
        texuniform="false",
        rgba="1 1 1 1",
        specular=".38",
        shininess=".18",
    )


def add_mount_visual(fixed):
    """Only a satin metal socket: no feet, bolts or added support surface."""
    _visual(
        fixed,
        "bridge_fixed_socket_collar",
        type="mesh",
        mesh="bridge_mount_collar_mesh",
        pos=b._fmt([0, 0, -0.0188]),
        material="bridge_mount_steel",
    )


def add_target_decal(asset, table, local_top, target, yaw):
    """Copy Push-T's native speckled matte material onto the 63 mm reference square.

    Four coplanar tiles preserve the existing decal-geom inventory while filling
    the complete reference region. The 6.5 mm border remains visible around a
    centred 50 mm block; no outline implies a smaller COM acceptance region.
    """
    # Kept in sync with environments/push_t.py's real decal asset parameters.
    ET.SubElement(
        asset,
        "texture",
        name="bridge_decal_grain",
        type="2d",
        builtin="flat",
        width="128",
        height="128",
        rgb1="0.24 0.25 0.26",
        mark="random",
        markrgb="0.31 0.32 0.33",
        random="0.2",
    )
    ET.SubElement(
        asset,
        "material",
        name="bridge_decal",
        texture="bridge_decal_grain",
        texrepeat="8 8",
        texuniform="true",
        rgba="1 1 1 1",
        emission="0",
        specular="0.04",
        shininess="0.08",
    )
    sticker = ET.SubElement(
        table,
        "body",
        name="bridge_target_sticker",
        pos=b._fmt(local_top + [*target, 0.00025]),
        quat=b._fmt([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]),
    )
    half = b.REFERENCE_HALF_M / 2
    for row, x in enumerate((-half, half)):
        for side, y in zip((-1, 1), (-half, half)):
            _visual(
                sticker,
                f"bridge_sticker_{row}_{side}",
                type="box",
                pos=b._fmt([x, y, 0]),
                size=b._fmt([half, half, 0.00005]),
                material="bridge_decal",
            )
    return sticker
