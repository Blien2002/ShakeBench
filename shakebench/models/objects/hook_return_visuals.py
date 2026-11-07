"""Render-only finish for the U hook; every added geom is massless and non-colliding."""

import xml.etree.ElementTree as ET

import numpy as np
from robosuite.utils.mjcf_utils import array_to_string

from shakebench.models import xml_path_completion
from shakebench.models.objects.rail_return_train import _mesh, _rounded_box


def _bent_rod_mesh(asset, length, bend_radius, wire_radius):
    """Smooth continuous rod with hemispherical ends and analytic surface normals."""
    sides = 24
    angles = np.linspace(0, 2 * np.pi, sides + 1)
    up = np.array([0.0, 0.0, 1.0])
    start = np.array([-length, -bend_radius, 0.0])
    end = np.array([0.0, bend_radius, 0.0])
    vertices, normals, rings = [], [], []

    def ring(center, outward, radius_scale=1.0, cap_axis=None, cap_angle=0.0):
        ids = []
        for angle in angles:
            normal = np.cos(angle) * outward + np.sin(angle) * up
            point = center + wire_radius * radius_scale * normal
            if cap_axis is not None:
                normal = np.cos(cap_angle) * normal + np.sin(cap_angle) * cap_axis
            ids.append(len(vertices))
            vertices.append(point)
            normals.append(normal)
        rings.append(ids)

    vertices.append(start - [wire_radius, 0, 0])
    normals.append([-1.0, 0.0, 0.0])
    for angle in np.linspace(np.pi / 2, 0, 7)[1:]:
        ring(
            start - [wire_radius * np.sin(angle), 0, 0],
            np.array([0.0, -1.0, 0.0]),
            np.cos(angle),
            np.array([-1.0, 0.0, 0.0]),
            angle,
        )
    for x in np.linspace(-length, 0, 20)[1:]:
        ring(np.array([x, -bend_radius, 0]), np.array([0.0, -1.0, 0.0]))
    for angle in np.linspace(-np.pi / 2, np.pi / 2, 97)[1:]:
        outward = np.array([np.cos(angle), np.sin(angle), 0.0])
        ring(bend_radius * outward, outward)
    for angle in np.linspace(0, np.pi / 2, 7)[1:-1]:
        ring(
            end - [wire_radius * np.sin(angle), 0, 0],
            np.array([0.0, 1.0, 0.0]),
            np.cos(angle),
            np.array([-1.0, 0.0, 0.0]),
            angle,
        )
    tip = len(vertices)
    vertices.append(end - [wire_radius, 0, 0])
    normals.append([-1.0, 0.0, 0.0])
    faces = []
    for j in range(sides):
        next_j = j + 1
        faces.append((0, rings[0][next_j], rings[0][j]))
        for a, b in zip(rings, rings[1:]):
            faces.extend(((a[j], b[j], b[next_j]), (a[j], b[next_j], a[next_j])))
        faces.append((rings[-1][j], rings[-1][next_j], tip))
    # Seam vertices are duplicated so the circumferential UV wrap never crosses a face.
    uv = [[0.0, 0.5]]
    for index in range(len(rings)):
        uv.extend((index / (len(rings) - 1), j / sides) for j in range(sides + 1))
    uv.append([1.0, 0.5])
    return _mesh(asset, "hook_return_steel_render_mesh", vertices, faces, normals, uv)


def _ergonomic_grip_mesh(asset, half_size):
    """Rounded palm swell and gentle end waists, retaining the central grasp flats.

    The visual surface stays within the original collision box. A 20 mm long
    central band retains its width and height; only the shoulders taper inward.
    """
    name = _rounded_box(
        asset,
        "hook_return_grip_render_mesh",
        half_size,
        0.005,
        edge_steps=7,
        panel_size=0.0015,
        max_cells=40,
        pillow=0.0,
    )
    mesh = asset.find(f"mesh[@name='{name}']")
    vertices = np.fromstring(mesh.get("vertex"), sep=" ").reshape(-1, 3)
    normals = np.fromstring(mesh.get("normal"), sep=" ").reshape(-1, 3)
    x = vertices[:, 0]
    # Smooth waist between the palm swell and rounded end lips. Zero derivative
    # at both ends preserves the tangent continuity of the rounded-box surface.
    t = np.clip((np.abs(x) - 0.010) / 0.017, 0, 1)
    scale = 1 - 0.14 * np.sin(np.pi * t) ** 2
    derivative = -0.14 * np.pi * np.sin(2 * np.pi * t) / 0.017 * np.sign(x)
    derivative[(np.abs(x) <= 0.010) | (np.abs(x) >= 0.027)] = 0
    normals[:, 0] -= derivative * (vertices[:, 1] * normals[:, 1] + vertices[:, 2] * normals[:, 2]) / scale
    normals[:, 1:] /= scale[:, None]
    vertices[:, 1:] *= scale[:, None]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    mesh.set("vertex", array_to_string(vertices.ravel()))
    mesh.set("normal", array_to_string(normals.ravel()))
    return name


def add_hook_visuals(asset, body, *, length, bend_radius, wire_radius, grasp, grip_half_size):
    """Brushed steel and a one-piece black rubber ergonomic grip, render-only."""
    for name, rgba, specular, shininess in (
        ("steel", "0.65 0.70 0.76 1", "0.95", "0.38"),
        ("rubber", "0.070 0.070 0.070 1", "0.28", "0.18"),
    ):
        ET.SubElement(
            asset, "material", name=f"hook_return_{name}_material", rgba=rgba, specular=specular, shininess=shininess
        )
    ET.SubElement(
        asset,
        "texture",
        name="hook_return_brushed_texture",
        type="2d",
        file=xml_path_completion("textures/hook_return_brushed_steel.png"),
    )
    steel = asset.find("material[@name='hook_return_steel_material']")
    steel.set("texture", "hook_return_brushed_texture")
    steel.set("texuniform", "false")
    steel.set("texrepeat", "1 1")

    def visual(name, material, **shape):
        return ET.SubElement(
            body,
            "geom",
            name=name,
            material=f"hook_return_{material}_material",
            group="1",
            mass="0",
            contype="0",
            conaffinity="0",
            **shape,
        )

    visual(
        "hook_return_0_visual",
        "steel",
        type="mesh",
        mesh=_bent_rod_mesh(asset, -(grasp[0] + grip_half_size[0]), bend_radius, wire_radius),
    )
    visual(
        "hook_return_1_visual",
        "rubber",
        type="mesh",
        mesh=_ergonomic_grip_mesh(asset, grip_half_size),
        pos=array_to_string(grasp),
    )
    # The silver render rod ends at the front grip entrance. The shortened
    # physical rear capsule finishes inside the sealed rubber grip.
    visual(
        "hook_return_neck_visual",
        "rubber",
        type="cylinder",
        pos=array_to_string([grasp[0] + grip_half_size[0], -bend_radius, 0]),
        quat="0.7071067812 0 0.7071067812 0",
        size=array_to_string([wire_radius, 0.0018]),
    )
