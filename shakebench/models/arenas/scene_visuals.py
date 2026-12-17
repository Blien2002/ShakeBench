"""Load fixed world/platform MJCF visuals and fit their existing table frames."""

import json
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from robosuite.models.base import MujocoXML

from shakebench import models
from shakebench.utils.simulation.scene import (
    DECK_VISUAL_BODY_NAME,
    SceneConfigError,
    SceneVisualConfig,
    _add_camera,
    _append_unique_geom,
    _configure_materials,
    _fmt,
    _geom_name_set,
    _rgba,
    _stewart_points,
    _table_support_geometry,
)

WORLD_VISUALS_FILENAME = "arenas/shakebench_world_additions.xml"
PLATFORM_VISUALS_FILENAME = "arenas/shakebench_platform_visuals.xml"


def _load_world_visuals(arena: Any) -> None:
    """Expand the fixed world MJCF include for Python-side inventory setup."""

    if getattr(arena, "_shakebench_world_visuals_loaded", False):
        return
    for include in tuple(arena.root.findall("./include[@file='shakebench_world_additions.xml']")):
        arena.root.remove(include)
    source = Path(models.assets_root) / WORLD_VISUALS_FILENAME
    try:
        root = ET.parse(source).getroot()
    except (OSError, ET.ParseError) as exc:
        raise SceneConfigError(f"cannot load fixed world visuals: {exc}") from exc
    source_asset = root.find("asset")
    for element in () if source_asset is None else source_asset:
        if arena.asset.find(f"./{element.tag}[@name='{element.get('name')}']") is None:
            arena.asset.append(deepcopy(element))
    source_worldbody = root.find("worldbody")
    for body in () if source_worldbody is None else source_worldbody:
        if arena.worldbody.find(f"./body[@name='{body.get('name')}']") is None:
            arena.worldbody.append(deepcopy(body))
    arena._shakebench_world_visuals_loaded = True


def build_scene_visuals(arena: Any, config: SceneVisualConfig):
    """Load the authored platform; preserve configurable materials, cameras and table pose."""
    _load_world_visuals(arena)
    _configure_materials(arena, config)
    source = MujocoXML(str(Path(models.assets_root) / PLATFORM_VISUALS_FILENAME))
    geometry = {key: config.to_dict()[key] for key in ("platen", "table_support", "stewart")}
    geometry["platen"].pop("rgba", None)
    expected = json.loads(source.root.find("./custom/text[@name='geometry_config']").get("data"))
    if geometry != expected:
        raise SceneConfigError(
            "platform geometry is defined by shakebench_platform_visuals.xml; update its matching configuration"
        )
    envelope = _table_support_geometry(arena, config)
    platen = config.section("platen")
    table = config.section("table_support")
    platen_z = float(platen["nominal_top_z_m"]) - float(platen["size_m"][-1]) / 2.0
    base, top = _stewart_points(config, platen_z)
    lengths = np.linalg.norm(top - base, axis=1)
    stewart = config.section("stewart")
    if np.any(lengths < float(stewart["leg_min_m"])) or np.any(lengths > float(stewart["leg_max_m"])):
        raise SceneConfigError(f"nominal Stewart lengths are outside configured limits: {lengths.tolist()}")
    for name in config.section("frame_ownership")["world"]["bodies"]:
        if arena.worldbody.find(f"body[@name='{name}']") is None:
            raise SceneConfigError(f"prebuilt world visual body is missing: {name}")

    baseline = np.fromstring(source.root.find("./custom/numeric[@name='table_center']").get("data"), sep=" ")
    delta = np.asarray(arena.center_pos) - baseline
    deck = source.worldbody.find(f"body[@name='{DECK_VISUAL_BODY_NAME}']")
    deck.set("pos", _fmt((0.0, 0.0, platen_z)))
    for geom in deck.findall("geom"):
        name = geom.get("name")
        if name.startswith("shakebench_table_lower_mount_"):
            position = np.fromstring(geom.get("pos"), sep=" ")
            position[:2] += delta[:2]
            geom.set("pos", _fmt(position))
        if name in ("shakebench_platen_surface", "shakebench_platen_edge"):
            geom.set("rgba", _fmt(platen["rgba"]))
        if name.startswith("shakebench_platen_bolt_"):
            geom.set("rgba", _fmt(_rgba("materials.bolt_rgba", (*config.section("materials")["bolt_rgb"], 1.0))))

    crossbrace_z = max(
        float(table["crossbrace_z_local_m"]),
        envelope["foot_center_world_z"]
        + float(table["foot_plate_size_m"][2]) / 2
        + 2 * float(table["crossbrace_half_thickness_m"])
        - envelope["table_world_z"],
    )
    table_geoms = list(source.worldbody.find("body[@name='worktable']"))
    for geom in table_geoms:
        name = geom.get("name")
        position = np.fromstring(geom.get("pos"), sep=" ")
        if name.startswith("shakebench_table_upper_leg_"):
            position[2] = envelope["leg_center_world_z"] - envelope["table_world_z"]
            size = np.fromstring(geom.get("size"), sep=" ")
            size[2] = envelope["leg_half_height"]
            geom.set("size", _fmt(size))
        elif name.startswith("shakebench_table_upper_crossbrace_"):
            position[2] = crossbrace_z
        elif name.startswith(
            ("shakebench_table_upper_foot_", "shakebench_table_upper_sleeve_", "shakebench_table_upper_cap_bolt_")
        ):
            position[2] -= delta[2]
        geom.set("pos", _fmt(position))

    names = _geom_name_set(arena.root)
    existing_deck = arena.worldbody.find(f"body[@name='{DECK_VISUAL_BODY_NAME}']")
    if existing_deck is None:
        children = list(deck)
        deck[:] = []
        arena.worldbody.append(deck)
    else:
        children = list(deck)
        deck = existing_deck
        deck.set("pos", _fmt((0.0, 0.0, platen_z)))
    for geom in children:
        _append_unique_geom(deck, geom, names)
    for geom in table_geoms:
        _append_unique_geom(arena.table_body, geom, names)
    physical_floor = arena.worldbody.find("./geom[@name='floor']")
    if physical_floor is not None:
        physical_floor.set("rgba", "1 1 1 0")
        physical_floor.set("group", "0")
    for camera in config.section("cameras").values():
        _add_camera(arena.worldbody, camera)
    for camera in config.section("render").get("detail_cameras", {}).values():
        _add_camera(arena.worldbody, camera)
    inventory = json.loads(source.root.find("./custom/text[@name='inventory']").get("data"))
    frames = inventory["frames"]
    frames.pop("worktable", None)
    return frames, tuple(inventory["geoms"]), tuple(inventory["bodies"])
