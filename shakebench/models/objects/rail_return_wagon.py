"""Passive wooden wagon and a contact-based hook-and-eye railway coupler."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from shakebench.models.objects.rail_return_train import (
    DECAL_PAINT_MATERIAL,
    METAL_MATERIAL,
    MODEL_SCALE,
    NATURAL_WOOD_MATERIAL,
    PAINT_MATERIAL,
    SOOT_MATERIAL,
    WHEEL_RENDER_MESHES,
    WHEEL_RGBA,
    _extruded_profile,
    _fmt,
    _roof_profile,
    _rounded_box,
)

WAGON_HALF_LENGTH_M = 0.045 * MODEL_SCALE
WAGON_MASS_RATIO = 0.6
COUPLER_CENTER_SPAN_M = (0.070 + 0.054) * MODEL_SCALE
COUPLER_RADIUS_M = 0.005 * MODEL_SCALE
COUPLER_TUBE_RADIUS_M = 0.0015 * MODEL_SCALE
COUPLER_PUSH_SEPARATION_M = COUPLER_CENTER_SPAN_M + 2 * COUPLER_TUBE_RADIUS_M
COUPLER_PULL_SEPARATION_M = COUPLER_CENTER_SPAN_M + 2 * (COUPLER_RADIUS_M - COUPLER_TUBE_RADIUS_M)
MIN_COUPLER_SEPARATION_M = COUPLER_PUSH_SEPARATION_M - 0.001
MAX_COUPLER_SEPARATION_M = COUPLER_PULL_SEPARATION_M + 0.002
INITIAL_SEPARATION_M = (COUPLER_PUSH_SEPARATION_M + COUPLER_PULL_SEPARATION_M) / 2
WAGON_WHEEL_NAMES = tuple(f"rail_return_wagon_wheel_{i}" for i in range(4))


def add_rail_return_wagon(asset, wagon, mass_kg):
    """Build a closed wooden passenger coach with an arched roof and recessed-looking windows."""
    ET.SubElement(
        wagon,
        "inertial",
        pos="0 0 0",
        mass=str(mass_kg),
        diaginertia=_fmt([mass_kg * x for x in (0.0010, 0.0005, 0.0009)]),
    )
    names = []

    def shell(name, pos, half_size, rgba, key, grain_axis, radius):
        mesh = _rounded_box(asset, name + "_mesh", half_size, radius)
        render_mesh = _rounded_box(
            asset,
            name + "_render_mesh",
            half_size,
            radius,
            edge_steps=6,
            panel_size=0.004,
            max_cells=10,
            grain=(grain_axis, key),
        )
        geom = ET.SubElement(wagon, "geom", name=name, type="mesh", mesh=mesh, pos=_fmt(pos), group="0", mass="0")
        names.append(name)
        ET.SubElement(
            wagon,
            "geom",
            **{
                **geom.attrib,
                "name": name + "_visual",
                "mesh": render_mesh,
                "group": "1",
                "contype": "0",
                "conaffinity": "0",
                "rgba": _fmt(rgba),
                "material": PAINT_MATERIAL,
            },
        )

    blue = (0.18, 0.34, 0.78, 1)
    roof_blue = (0.23, 0.36, 0.84, 1)
    shell("rail_return_wagon_floor", (0, 0, -0.009), (0.025, 0.045, 0.005), blue, 901, 1, 0.0015)
    shell("rail_return_wagon_cabin", (0, 0, 0.018), (0.0235, 0.041, 0.025), blue, 902, 2, 0.003)
    roof_name = "rail_return_wagon_roof"
    roof_mesh = _extruded_profile(
        asset, roof_name + "_mesh", _roof_profile(half_width=0.028, height=0.017), 0.045, 0.0012
    )
    roof_render = _extruded_profile(
        asset,
        roof_name + "_render_mesh",
        _roof_profile(half_width=0.028, height=0.017, steps=56, corner_steps=4),
        0.045,
        0.0012,
        length_steps=8,
        grain_key=903,
    )
    ET.SubElement(wagon, "geom", name=roof_name, type="mesh", mesh=roof_mesh, pos="0 0 0.042", group="0", mass="0")
    names.append(roof_name)
    ET.SubElement(
        wagon,
        "geom",
        name=roof_name + "_visual",
        type="mesh",
        mesh=roof_render,
        pos="0 0 0.042",
        group="1",
        mass="0",
        contype="0",
        conaffinity="0",
        rgba=_fmt(roof_blue),
        material=PAINT_MATERIAL,
    )

    def detail(name, size, pos, rgba, material):
        ET.SubElement(
            wagon,
            "geom",
            name=name + "_visual",
            type="box",
            size=_fmt(size),
            pos=_fmt(pos),
            rgba=_fmt(rgba),
            material=material,
            group="1",
            mass="0",
            contype="0",
            conaffinity="0",
        )

    # Dark panes and a narrow painted rim mimic routed wooden openings, like the locomotive's windows.
    for axis, half_span, offsets in ((0, 0.0235, (-0.019, 0.019)), (1, 0.041, (0.0,))):
        along_axis = 1 - axis
        for side in (-1, 1):
            for index, offset in enumerate(offsets):
                name = f"rail_return_wagon_window_{axis}_{side}_{index}"
                centre = [0.0, 0.0, 0.0315]
                centre[axis], centre[along_axis] = side * (half_span + 0.00006), offset
                half_size = [0.006, 0.006, 0.0075]
                half_size[axis] = 0.00006
                detail(name, half_size, centre, (0.035, 0.045, 0.065, 1), SOOT_MATERIAL)
                shade_pos, shade_size = centre.copy(), half_size.copy()
                shade_pos[axis], shade_pos[2] = side * (half_span + 0.00012), 0.0384
                shade_size[axis], shade_size[2] = 0.00006, 0.0006
                detail(name + "_shade", shade_size, shade_pos, (0.008, 0.012, 0.022, 1), SOOT_MATERIAL)
                for edge, (horizontal, vertical, width, height) in enumerate(
                    (
                        (-0.0065, 0, 0.0005, 0.008),
                        (0.0065, 0, 0.0005, 0.008),
                        (0, -0.008, 0.007, 0.0005),
                        (0, 0.008, 0.007, 0.0005),
                    )
                ):
                    frame_pos, frame_size = centre.copy(), half_size.copy()
                    frame_pos[axis] = side * (half_span + 0.00015)
                    frame_pos[along_axis] += horizontal
                    frame_pos[2] += vertical
                    frame_size[axis], frame_size[along_axis], frame_size[2] = 0.00015, width, height
                    detail(name + f"_frame_{edge}", frame_size, frame_pos, (0.26, 0.43, 0.88, 1), DECAL_PAINT_MATERIAL)
    for i, (x, y) in enumerate((x, y) for x in (-0.026, 0.026) for y in (-0.027, 0.027)):
        name = WAGON_WHEEL_NAMES[i]
        ET.SubElement(
            wagon,
            "geom",
            name=name,
            type="cylinder",
            pos=_fmt((x, y, -0.016)),
            size="0.014 0.006",
            quat="0.7071067811865476 0 0.7071067811865476 0",
            mass="0",
            group="0",
        )
        names.append(name)
        ET.SubElement(
            wagon,
            "geom",
            name=name + "_visual",
            type="mesh",
            mesh=WHEEL_RENDER_MESHES[i],
            pos=_fmt((x, y, -0.016)),
            quat="0.7071067811865476 0 0.7071067811865476 0",
            mass="0",
            group="1",
            contype="0",
            conaffinity="0",
            material=PAINT_MATERIAL,
            rgba=_fmt(WHEEL_RGBA),
        )
        for suffix, ratio, proud, rgba in (
            ("_hub", 0.36, 0.00025, (0.80, 0.82, 0.85, 1)),
            ("_hub_ring", 0.26, 0.00040, (0.62, 0.64, 0.67, 1)),
            ("_axle", 0.13, 0.00055, (0.93, 0.94, 0.95, 1)),
        ):
            ET.SubElement(
                wagon,
                "geom",
                name=name + suffix + "_visual",
                type="cylinder",
                pos=_fmt((x + (1 if x > 0 else -1) * (0.006 + proud / 2), y, -0.016)),
                size=_fmt((ratio * 0.014, proud / 2)),
                quat="0.7071067811865476 0 0.7071067811865476 0",
                mass="0",
                group="1",
                contype="0",
                conaffinity="0",
                material=METAL_MATERIAL,
                rgba=_fmt(rgba),
            )
    # Keep the station alignment cue small and below the windows.
    for side in (-1, 1):
        ET.SubElement(
            wagon,
            "geom",
            name=f"rail_return_wagon_centre_{side}_visual",
            type="box",
            pos=_fmt((side * 0.0236, 0, 0.002)),
            size="0.0001 0.0012 0.004",
            contype="0",
            conaffinity="0",
            group="1",
            mass="0",
            material=NATURAL_WOOD_MATERIAL,
            rgba="0.95 0.86 0.63 1",
        )
    return names


def add_hook_coupler(train, wagon):
    """Interlock a horizontal C-hook with a vertical closed eye, using capsule contacts.

    The authored dimensions are scaled once by the environment. There is no tendon,
    equality, joint limit or hidden force between the two independently moving cars.
    """
    names = [[], []]

    def segment(body, part, start, stop):
        start, stop = np.asarray(start), np.asarray(stop)
        delta = stop - start
        quat = np.empty(4)
        mujoco.mju_quatZ2Vec(quat, delta)
        name = f"rail_return_{('hook', 'eye')[part]}_{len(names[part])}"
        attributes = dict(
            name=name,
            type="capsule",
            pos=_fmt((start + stop) / 2),
            quat=_fmt(quat),
            size=_fmt((COUPLER_TUBE_RADIUS_M / MODEL_SCALE, np.linalg.norm(delta) / 2)),
            mass="0",
            group="0",
            contype=str(2 if part == 0 else 4),
            conaffinity=str(4 if part == 0 else 2),
            condim="3",
            friction="0.05 0.005 0.0001",
            solref="0.004 1",
            solimp="0.95 0.99 0.0005",
        )
        ET.SubElement(body, "geom", **attributes)
        ET.SubElement(
            body,
            "geom",
            **{
                **attributes,
                "name": name + "_visual",
                "group": "1",
                "contype": "0",
                "conaffinity": "0",
                "material": METAL_MATERIAL,
                "rgba": "0.65 0.68 0.72 1",
            },
        )
        names[part].append(name)

    segment(train, 0, (0, -0.060, -0.008), (0, -0.065, -0.008))
    angles = np.deg2rad(np.linspace(40, 320, 29))
    hook = np.column_stack((0.005 * np.cos(angles), -0.070 + 0.005 * np.sin(angles), np.full(len(angles), -0.008)))
    for start, stop in zip(hook[:-1], hook[1:]):
        segment(train, 0, start, stop)
    segment(wagon, 1, (0, 0.045, -0.008), (0, 0.049, -0.008))
    angles = np.linspace(0, 2 * np.pi, 17)
    eye = np.column_stack((np.zeros(len(angles)), 0.054 + 0.005 * np.cos(angles), -0.008 + 0.005 * np.sin(angles)))
    for start, stop in zip(eye[:-1], eye[1:]):
        segment(wagon, 1, start, stop)
    return tuple(names[0]), tuple(names[1])
