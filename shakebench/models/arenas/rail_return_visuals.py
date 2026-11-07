"""Track finish and sub-millimetre decals for the red RailReturn locomotive.

The locomotive's silhouette is built as real contact geometry in
``rail_return_train``. Here its ``*_visual`` twins are re-pointed at the finer, textured
render meshes of the same shapes (matte paint over wood grain; the wheel twins become
turned wheels with sanded edges up to 1 mm inside the collision cylinders), and every
train decal stands at most 0.6 mm proud of a collision surface: recessed-looking cab
windows, stepped grey-silver hubs and axle caps, and the dark bore on top of the chimney
lip. +y is the boiler/chimney front; -y is the high rear cab. The track keeps its physical
box contact rails, hidden behind brushed-steel webs, rounded heads and raised feet, on sanded bare-wood sleepers
(using several windows of the wood board) with tie plates and slotted screws, all on the deck itself: there is
no base mat. The blue station marker has Push-T's matte micro-speckled finish.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence

from shakebench.models.arenas.scene_visuals import _visual_geom
from shakebench.models.objects.rail_return_train import (
    BODY_RGBA,
    CAB_HALF_SIZE_M,
    CHIMNEY_AXIS_XY_M,
    CHIMNEY_BORE_RADIUS_M,
    CHIMNEY_TOP_Z_M,
    DECAL_PAINT_MATERIAL,
    GLASS_MATERIAL,
    METAL_MATERIAL,
    RAIL_RUNNING_MATERIAL,
    RAIL_STEEL_MATERIAL,
    SOOT_MATERIAL,
    STATION_DECAL_MATERIAL,
    TIE_HALF_SPAN_M,
    TIE_HALF_WIDTH_M,
    TIE_HEIGHT_M,
    TIE_RENDER_MESHES,
    TIE_WOOD_BOX_MATERIAL,
    TIE_WOOD_MATERIAL,
    TRAIN_GEOM_FINISH,
    TRAIN_GEOM_NAMES,
    TRAIN_RENDER_MESHES,
    WHEEL_GEOM_NAMES,
)

# Collision names from the environment / train builder. This module never renames them.
TRACK_BODY_NAME = "rail_return_track"
TRAIN_BODY_NAME = "rail_return_train"
CHASSIS_GEOM_NAME = "rail_return_chassis"
RAIL_GEOM_NAMES = ("rail_return_rail_-1", "rail_return_rail_1")
STATION_GEOM_NAME = "rail_return_station"
VISUAL_SUFFIX = "_visual"
PHYSICAL_GEOM_NAMES = frozenset((*RAIL_GEOM_NAMES, *TRAIN_GEOM_NAMES))

# Names created here. Every one ends in "_visual".
TIE_GEOM_PREFIX = "rail_return_tie_"
TIE_PLATE_GEOM_PREFIX = "rail_return_tie_plate_"
WINDOW_GEOM_PREFIX = "rail_return_train_window_"
HUB_GEOM_SUFFIX = "_hub_visual"
HUB_RING_GEOM_SUFFIX = "_hub_ring_visual"
AXLE_CAP_GEOM_SUFFIX = "_axle_visual"
CHIMNEY_BORE_GEOM_NAME = "rail_return_chimney_bore_visual"

TRAIN_BODY_RGBA = BODY_RGBA
STATION_BLUE_RGBA = (0.16, 0.45, 0.90, 1.0)
WINDOW_RGBA = (0.045, 0.035, 0.035, 1.0)
WINDOW_SHADE_RGBA = (0.012, 0.010, 0.010, 1.0)  # shadow under the frame's top bar
WINDOW_FRAME_RGBA = (0.97, 0.17, 0.11, 1.0)  # frame bevel, a touch lighter than the grained body
WINDOW_SILL_RGBA = (1.0, 0.22, 0.14, 1.0)  # lit sill
HUB_RGBA = (0.80, 0.82, 0.85, 1.0)
HUB_RING_RGBA = (0.62, 0.64, 0.67, 1.0)  # darker stepped ring between hub plate and cap
AXLE_CAP_RGBA = (0.93, 0.94, 0.95, 1.0)  # brightest, top layer
CHIMNEY_BORE_RGBA = (0.16, 0.09, 0.05, 1.0)  # warm shadow inside the wooden chimney
RAIL_RGBA = (0.43, 0.45, 0.48, 1.0)
RAIL_HEAD_RGBA = (0.70, 0.72, 0.75, 1.0)
RAIL_CROWN_RGBA = (0.80, 0.82, 0.85, 1.0)  # wheel-worn running band
RAIL_FOOT_RGBA = (0.48, 0.50, 0.53, 1.0)
TIE_RGBA = (0.64, 0.49, 0.33, 1.0)  # light natural wood, multiplied by the bare-wood grain
TIE_TONES = (1.0, 0.86, 1.10, 0.93, 1.05, 0.89)  # per-sleeper wood variation, cycled
TIE_PLATE_RGBA = (0.32, 0.33, 0.35, 1.0)

# Geometry of the finish, metres. Deck-side heights are measured from the table top (z=0).
DECAL_PROUD_M = 0.0003  # chimney bore decal thickness; train decals stay within 0.6 mm
STATION_THICKNESS_M = 0.0004
STATION_HALF_SPAN_M = 0.085
TIE_PITCH_M = 0.03  # sleeper size (TIE_HALF_SPAN_M, TIE_HALF_WIDTH_M, TIE_HEIGHT_M) comes from rail_return_train
TIE_PLATE_THICKNESS_M = 0.0006
TIE_PLATE_OVERHANG_M = 0.0055  # room for the fastening screws on both sides of the foot
TIE_PLATE_INSET_M = 0.0009  # inside each sleeper edge
RAIL_HEAD_DEPTH_M = 0.0032
RAIL_HEAD_LIP_M = 0.00045
RAIL_CROWN_WIDTH_RATIO = 0.62
RAIL_CROWN_PROUD_M = 0.00005  # wheels rest on the box top; the band is 0.05 mm above it
RAIL_FOOT_HEIGHT_M = 0.0012
RAIL_FOOT_OVERHANG_M = 0.0016
RAIL_EDGE_RADIUS_M = 0.0005
SCREW_RADIUS_M = 0.0011
WASHER_RADIUS_M = 0.0015
TABLE_EDGE_MARGIN_M = 0.005
HUB_RADIUS_RATIO = 0.36
HUB_RING_RADIUS_RATIO = 0.26
AXLE_CAP_RADIUS_RATIO = 0.13
HUB_PROUD_M = (0.00025, 0.0004, 0.00055)  # hub plate, ring, axle cap: stepped, all < 0.6 mm


def build_rail_return_visuals(
    track: ET.Element,
    train: ET.Element,
    *,
    rail_half_length_m: float,
    station_half_width_m: float,
    rail_center_x_m: float,
    table_half_size_m: Sequence[float] | None = None,
) -> tuple[str, ...]:
    """Add the RailReturn finish to ``track``/``train`` and return the created geom names.

    Must be called after RailReturn._load_model has built the physical rails, station
    marker, train, joints and the ``*_visual`` copy loop, so that loop never sees (or
    copies) anything added here. The materials referenced here are registered on
    ``<asset>`` by ``rail_return_train.add_rail_return_train``.

    Args:
        track: the ``rail_return_track`` body element (frame origin on the table top).
        train: the ``rail_return_train`` body element.
        rail_half_length_m: ``RAIL_HALF_LENGTH_M``.
        station_half_width_m: ``TARGET_HALF_WIDTH_M``; the station band's y half-size.
        rail_center_x_m: ``RAIL_X_M`` (track x offset in the worktable frame).
        table_half_size_m: worktable half size; when given, deck-side parts are kept on it.
    """
    _require_body(track, TRACK_BODY_NAME)
    _require_body(train, TRAIN_BODY_NAME)
    problems = _preconditions(track, train, station_half_width_m)
    if problems:
        raise ValueError("RailReturn visuals cannot be applied: " + "; ".join(problems))

    created: list[str] = []

    def add(parent: ET.Element, element: ET.Element) -> None:
        parent.append(element)
        created.append(element.get("name"))

    # --- Restyle what already exists (render attributes only). -----------------------
    for name in RAIL_GEOM_NAMES:
        rail = _direct_geom(track, name)
        # Preserve the original zero inertial contribution when hiding the contact shell in group 0.
        rail.attrib.update(group="0", mass="0")
    for name in TRAIN_GEOM_NAMES:
        rgba, material = TRAIN_GEOM_FINISH[name]
        twin = _direct_geom(train, name + VISUAL_SUFFIX)
        twin.set("rgba", _fmt(rgba))
        twin.set("material", material)
        render_mesh = TRAIN_RENDER_MESHES.get(name)
        if render_mesh is not None:  # same shape, finer mesh; the wheels get sanded edges
            twin.attrib.pop("size", None)
            twin.set("type", "mesh")
            twin.set("mesh", render_mesh)

    # The rails and sleepers sit directly on the deck; there is no base mat.
    rails = [_box(_direct_geom(track, name)) for name in RAIL_GEOM_NAMES]
    rail_outer_x = max(abs(pos[0]) + size[0] for pos, size in rails)
    station_half_x = STATION_HALF_SPAN_M
    if table_half_size_m is not None:
        station_half_x = min(
            station_half_x, float(table_half_size_m[0]) - abs(float(rail_center_x_m)) - TABLE_EDGE_MARGIN_M
        )
    if station_half_x < rail_outer_x + TABLE_EDGE_MARGIN_M:
        raise ValueError("RailReturn visuals: the worktable is too small for the station marker")

    station = _direct_geom(track, STATION_GEOM_NAME)
    station_y = _floats(station.get("pos"), (0.0, 0.0, 0.0))[1]
    station.set("pos", _fmt((0.0, station_y, STATION_THICKNESS_M / 2)))
    station.set("size", _fmt((station_half_x, float(station_half_width_m), STATION_THICKNESS_M / 2)))
    station.set("rgba", _fmt(STATION_BLUE_RGBA))
    station.set("material", STATION_DECAL_MATERIAL)

    # The running surface stays on the contact box; the narrower web exposes the sleepers.
    for name, (pos, size) in zip(RAIL_GEOM_NAMES, rails):
        top = pos[2] + size[2]
        foot_low = TIE_HEIGHT_M + TIE_PLATE_THICKNESS_M
        foot_high = foot_low + RAIL_FOOT_HEIGHT_M
        head_low, head_high = top - RAIL_HEAD_DEPTH_M, top - RAIL_CROWN_PROUD_M
        for suffix, half_size, centre_z, rgba, material in (
            (
                "_web",
                (size[0] * 0.28, (head_low - foot_high) / 2),
                (head_low + foot_high) / 2,
                RAIL_RGBA,
                RAIL_STEEL_MATERIAL,
            ),
            (
                "_foot",
                (size[0] + RAIL_FOOT_OVERHANG_M, RAIL_FOOT_HEIGHT_M / 2),
                (foot_low + foot_high) / 2,
                RAIL_FOOT_RGBA,
                RAIL_STEEL_MATERIAL,
            ),
            (
                "_head",
                (size[0] + RAIL_HEAD_LIP_M - RAIL_EDGE_RADIUS_M, (head_high - head_low) / 2),
                (head_high + head_low) / 2,
                RAIL_HEAD_RGBA,
                RAIL_STEEL_MATERIAL,
            ),
            (
                "_head_shoulder",
                (size[0] + RAIL_HEAD_LIP_M, (head_high - head_low - RAIL_EDGE_RADIUS_M) / 2),
                (head_high + head_low - RAIL_EDGE_RADIUS_M) / 2,
                RAIL_HEAD_RGBA,
                RAIL_STEEL_MATERIAL,
            ),
            (
                "_crown",
                (size[0] * RAIL_CROWN_WIDTH_RATIO, RAIL_CROWN_PROUD_M / 2),
                top + RAIL_CROWN_PROUD_M / 2,
                RAIL_CROWN_RGBA,
                RAIL_RUNNING_MATERIAL,
            ),
        ):
            add(
                track,
                _render_only(
                    name + suffix + VISUAL_SUFFIX,
                    "box",
                    (half_size[0], size[1], half_size[1]),
                    (pos[0], pos[1], centre_z),
                    rgba,
                    material=material,
                ),
            )
        for side in (-1, 1):
            add(
                track,
                _render_only(
                    f"{name}_head_edge_{side}{VISUAL_SUFFIX}",
                    "capsule",
                    (RAIL_EDGE_RADIUS_M, size[1] - RAIL_EDGE_RADIUS_M),
                    (
                        pos[0] + side * (size[0] + RAIL_HEAD_LIP_M - RAIL_EDGE_RADIUS_M),
                        pos[1],
                        head_high - RAIL_EDGE_RADIUS_M,
                    ),
                    RAIL_HEAD_RGBA,
                    quat=(2**-0.5, 2**-0.5, 0, 0),
                    material=RAIL_RUNNING_MATERIAL,
                ),
            )

    tie_half_x = min(TIE_HALF_SPAN_M, station_half_x)
    sanded_ties = tie_half_x == TIE_HALF_SPAN_M  # the prepared sleeper meshes have the standard span
    tie_ys: list[float] = [0.0]
    step = 1
    while step * TIE_PITCH_M + TIE_HALF_WIDTH_M <= rail_half_length_m:
        tie_ys.extend((-step * TIE_PITCH_M, step * TIE_PITCH_M))
        step += 1
    for index, tie_y in enumerate(sorted(tie_ys)):
        tone = TIE_TONES[index % len(TIE_TONES)]
        tie = _render_only(
            f"{TIE_GEOM_PREFIX}{index}{VISUAL_SUFFIX}",
            "box",
            (tie_half_x, TIE_HALF_WIDTH_M, TIE_HEIGHT_M / 2),
            (0.0, tie_y, TIE_HEIGHT_M / 2),
            (*(min(1.0, channel * tone) for channel in TIE_RGBA[:3]), 1.0),
            material=TIE_WOOD_MATERIAL if sanded_ties else TIE_WOOD_BOX_MATERIAL,
        )
        if sanded_ties:  # same box with sanded edges, reading its own window of the wood board
            tie.attrib.pop("size", None)
            tie.set("type", "mesh")
            tie.set("mesh", TIE_RENDER_MESHES[(3 * index) % len(TIE_RENDER_MESHES)])
        add(track, tie)
        for rail_index, (pos, size) in enumerate(rails):
            add(
                track,
                _render_only(
                    f"{TIE_PLATE_GEOM_PREFIX}{index}_{rail_index}{VISUAL_SUFFIX}",
                    "box",
                    (
                        min(size[0] + TIE_PLATE_OVERHANG_M, tie_half_x - abs(pos[0]) - 0.001),
                        TIE_HALF_WIDTH_M - TIE_PLATE_INSET_M,
                        TIE_PLATE_THICKNESS_M / 2,
                    ),
                    (pos[0], tie_y, TIE_HEIGHT_M + TIE_PLATE_THICKNESS_M / 2),
                    TIE_PLATE_RGBA,
                    material=RAIL_STEEL_MATERIAL,
                ),
            )
            for side in (-1, 1):
                screw_x = pos[0] + side * (size[0] + RAIL_FOOT_OVERHANG_M + WASHER_RADIUS_M)
                plate_top = TIE_HEIGHT_M + TIE_PLATE_THICKNESS_M
                for suffix, radius, half_height, centre_z, rgba in (
                    ("washer", WASHER_RADIUS_M, 0.00012, plate_top + 0.00012, RAIL_HEAD_RGBA),
                    ("screw", SCREW_RADIUS_M, 0.00035, plate_top + 0.00059, TIE_PLATE_RGBA),
                ):
                    add(
                        track,
                        _render_only(
                            f"rail_return_{suffix}_{index}_{rail_index}_{side}{VISUAL_SUFFIX}",
                            "cylinder",
                            (radius, half_height),
                            (screw_x, tie_y, centre_z),
                            rgba,
                            material=RAIL_STEEL_MATERIAL,
                        ),
                    )
                add(
                    track,
                    _render_only(
                        f"rail_return_screw_slot_{index}_{rail_index}_{side}{VISUAL_SUFFIX}",
                        "box",
                        (0.0008, 0.00013, 0.000025),
                        (screw_x, tie_y, plate_top + 0.000965),
                        (0.10, 0.11, 0.12, 1.0),
                        material=SOOT_MATERIAL,
                    ),
                )

    # Cab windows: dark glass pane, matte shadow under the top bar, a slightly lighter
    # bevelled frame and a lit sill, so the opening reads as recessed (all <= 0.6 mm proud).
    cab_pos = _floats(_direct_geom(train, "rail_return_cab").get("pos"), ())
    face_x = CAB_HALF_SIZE_M[0]
    for index, side in enumerate((-1.0, 1.0)):
        window_pos = (side * (face_x + 0.00005), cab_pos[1], cab_pos[2] + 0.006)
        add(
            train,
            _render_only(
                f"{WINDOW_GEOM_PREFIX}{index}{VISUAL_SUFFIX}",
                "box",
                (0.00005, 0.0055, 0.010),
                window_pos,
                WINDOW_RGBA,
                material=GLASS_MATERIAL,
            ),
        )
        add(
            train,
            _render_only(
                f"rail_return_window_shade_{index}{VISUAL_SUFFIX}",
                "box",
                (0.000075, 0.0055, 0.0011),
                (side * (face_x + 0.000075), cab_pos[1], window_pos[2] + 0.010 - 0.0011),
                WINDOW_SHADE_RGBA,
                material=SOOT_MATERIAL,
            ),
        )
        for edge, (dy, dz, half_y, half_z, proud, rgba) in enumerate(
            (
                (-0.0062, 0, 0.0007, 0.0114, 0.00045, WINDOW_FRAME_RGBA),
                (0.0062, 0, 0.0007, 0.0114, 0.00045, WINDOW_FRAME_RGBA),
                (0, -0.0107, 0.0062, 0.0007, 0.0006, WINDOW_SILL_RGBA),
                (0, 0.0107, 0.0062, 0.0007, 0.00045, WINDOW_FRAME_RGBA),
            )
        ):
            add(
                train,
                _render_only(
                    f"rail_return_window_frame_{index}_{edge}{VISUAL_SUFFIX}",
                    "box",
                    (proud / 2, half_y, half_z),
                    (side * (face_x + proud / 2), window_pos[1] + dy, window_pos[2] + dz),
                    rgba,
                    material=DECAL_PAINT_MATERIAL,
                ),
            )

    # Stepped grey-silver hub on each wheel's flat outer face (the drawn wheel's sanded edge
    # starts 2.4 mm inside the rim): hub plate, darker ring, bright axle cap.
    wheels = [_wheel(_direct_geom(train, name)) for name in WHEEL_GEOM_NAMES]
    for name, (pos, radius, half_width, quat) in zip(WHEEL_GEOM_NAMES, wheels):
        outward = 1.0 if pos[0] >= 0.0 else -1.0
        for suffix, ratio, proud, rgba, material in (
            (HUB_GEOM_SUFFIX, HUB_RADIUS_RATIO, HUB_PROUD_M[0], HUB_RGBA, METAL_MATERIAL),
            (HUB_RING_GEOM_SUFFIX, HUB_RING_RADIUS_RATIO, HUB_PROUD_M[1], HUB_RING_RGBA, METAL_MATERIAL),
            (AXLE_CAP_GEOM_SUFFIX, AXLE_CAP_RADIUS_RATIO, HUB_PROUD_M[2], AXLE_CAP_RGBA, METAL_MATERIAL),
        ):
            add(
                train,
                _render_only(
                    name + suffix,
                    "cylinder",
                    (ratio * radius, proud / 2),
                    (pos[0] + outward * (half_width + proud / 2), pos[1], pos[2]),
                    rgba,
                    quat=quat,
                    material=material,
                ),
            )

    # Dark bore inside the chimney lip, 0.3 mm proud of the lip's flat top.
    add(
        train,
        _render_only(
            CHIMNEY_BORE_GEOM_NAME,
            "cylinder",
            (CHIMNEY_BORE_RADIUS_M, DECAL_PROUD_M / 2),
            (*CHIMNEY_AXIS_XY_M, CHIMNEY_TOP_Z_M + DECAL_PROUD_M / 2),
            CHIMNEY_BORE_RGBA,
            material=SOOT_MATERIAL,
        ),
    )

    problems = audit_rail_return_visual_xml(track, train)
    if problems:
        raise ValueError("RailReturn visuals failed self-audit: " + "; ".join(problems))
    return tuple(created)


def audit_rail_return_visual_xml(track: ET.Element, train: ET.Element) -> list[str]:
    """Return problems found in the uncompiled MJCF of the track and train bodies.

    Checks that every ``*_visual`` geom and the station marker is render-only (group 1,
    contype 0, conaffinity 0, zero mass), that the physical geoms are present, that the
    physical contact geoms are hidden in group 0 and that geom names are unique, including wheel bodies.
    """
    problems: list[str] = []
    seen: set[str] = set()
    for body, geoms in ((track, track.findall("geom")), (train, train.iter("geom"))):
        for geom in geoms:
            name = geom.get("name")
            if not name:
                problems.append(f"unnamed geom under body {body.get('name')!r}")
                continue
            if name in seen:
                problems.append(f"duplicate geom name {name!r}")
            seen.add(name)
            if name.endswith(VISUAL_SUFFIX) or name == STATION_GEOM_NAME:
                problems.extend(_render_only_problems(geom))
    for name in PHYSICAL_GEOM_NAMES:
        if name not in seen:
            problems.append(f"physical geom {name!r} missing")
    for name in (*RAIL_GEOM_NAMES, *TRAIN_GEOM_NAMES):
        geom = (track if name in RAIL_GEOM_NAMES else train).find(f".//geom[@name='{name}']")
        if geom is not None and geom.get("group") != "0":
            problems.append(f"physical geom {name!r} is not in render group 0")
    return problems


# --- internals -----------------------------------------------------------------------------


def _render_only(
    name: str,
    geom_type: str,
    size: Iterable[float],
    pos: Iterable[float],
    rgba: Iterable[float],
    *,
    quat: Iterable[float] | None = None,
    material: str | None = None,
) -> ET.Element:
    geom = _visual_geom(
        name,
        geom_type,
        tuple(float(value) for value in size),
        tuple(float(value) for value in pos),
        rgba=rgba,
        quat=quat,
    )
    geom.set("mass", "0")
    if material is not None:
        geom.set("material", material)
    return geom


def _render_only_problems(geom: ET.Element) -> list[str]:
    name = geom.get("name")
    problems = []
    if geom.get("contype") != "0" or geom.get("conaffinity") != "0":
        problems.append(f"{name}: contype/conaffinity must both be 0")
    if geom.get("group") != "1":
        problems.append(f"{name}: render group must be 1")
    mass = geom.get("mass")
    density = geom.get("density")
    massless = (mass is not None and float(mass) == 0.0) or (
        mass is None and density is not None and float(density) == 0.0
    )
    if not massless:
        problems.append(f"{name}: must have zero mass")
    return problems


def _preconditions(track: ET.Element, train: ET.Element, station_half_width_m: float) -> list[str]:
    problems = []
    for name in RAIL_GEOM_NAMES:
        geom = _find_direct_geom(track, name)
        if geom is None or geom.get("type") != "box":
            problems.append(f"physical box rail {name!r} not found under {TRACK_BODY_NAME!r}")
    station = _find_direct_geom(track, STATION_GEOM_NAME)
    if station is None:
        problems.append(f"station marker {STATION_GEOM_NAME!r} not found")
    else:
        problems.extend(_render_only_problems(station))
        station_size = _floats(station.get("size"), (0.0, 0.0, 0.0))
        if station_size[1] != float(station_half_width_m):
            problems.append("station marker y half-size differs from the success half width")
    for name in TRAIN_GEOM_NAMES:
        physical = _find_direct_geom(train, name)
        copy = _find_direct_geom(train, name + VISUAL_SUFFIX)
        if physical is None:
            problems.append(f"physical train geom {name!r} not found")
        elif physical.get("group") != "0":
            problems.append(f"{name!r} not yet hidden in group 0: call after the *_visual copy loop")
        if copy is None:
            problems.append(f"visual copy {name + VISUAL_SUFFIX!r} not found: call after the copy loop")
        else:
            problems.extend(_render_only_problems(copy))
    if _find_direct_geom(train, WINDOW_GEOM_PREFIX + "0" + VISUAL_SUFFIX) is not None:
        problems.append("finish already applied to this track")
    return problems


def _require_body(body: ET.Element, name: str) -> None:
    if body.tag != "body" or body.get("name") != name:
        raise ValueError(f"RailReturn visuals: expected body {name!r}, got <{body.tag} name={body.get('name')!r}>")


def _find_direct_geom(body: ET.Element, name: str) -> ET.Element | None:
    for geom in body.findall("geom"):
        if geom.get("name") == name:
            return geom
    return None


def _direct_geom(body: ET.Element, name: str) -> ET.Element:
    geom = _find_direct_geom(body, name)
    if geom is None:
        raise ValueError(f"RailReturn visuals: geom {name!r} not found under {body.get('name')!r}")
    return geom


def _floats(text: str | None, default: Sequence[float]) -> tuple[float, ...]:
    if text is None:
        return tuple(float(value) for value in default)
    return tuple(float(value) for value in text.split())


def _box(geom: ET.Element) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if geom.get("quat") is not None or geom.get("euler") is not None:
        raise ValueError(f"RailReturn visuals: box {geom.get('name')!r} is expected axis-aligned")
    return _floats(geom.get("pos"), (0.0, 0.0, 0.0)), _floats(geom.get("size"), ())


def _wheel(geom: ET.Element) -> tuple[tuple[float, ...], float, float, tuple[float, ...]]:
    pos = _floats(geom.get("pos"), (0.0, 0.0, 0.0))
    radius, half_width = _floats(geom.get("size"), ())[:2]
    quat = _floats(geom.get("quat"), (1.0, 0.0, 0.0, 0.0))
    w, x, y, z = quat
    norm = (w * w + x * x + y * y + z * z) ** 0.5
    axis_x = 2.0 * (x * z + w * y) / (norm * norm)
    if geom.get("type") != "cylinder" or abs(abs(axis_x) - 1.0) > 1e-6:
        raise ValueError(f"RailReturn visuals: wheel {geom.get('name')!r} must be a cylinder with its axis on x")
    return pos, radius, half_width, quat


def _fmt(values: Iterable[float]) -> str:
    return " ".join(f"{float(value)}" for value in values)
