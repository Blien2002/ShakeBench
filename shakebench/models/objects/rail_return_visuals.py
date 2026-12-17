"""Audit the authored railway's render-only decorations and collision inventory."""

import xml.etree.ElementTree as ET

from shakebench.models.objects.rail_return_train import TRAIN_GEOM_NAMES

RAIL_GEOM_NAMES = ("rail_return_rail_-1", "rail_return_rail_1")
STATION_GEOM_NAME = "rail_return_station"
VISUAL_SUFFIX = "_visual"
PHYSICAL_GEOM_NAMES = frozenset((*RAIL_GEOM_NAMES, *TRAIN_GEOM_NAMES))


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
