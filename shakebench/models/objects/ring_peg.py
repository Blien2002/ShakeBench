"""The shared Ring wooden pedestal, unchanged geometry and free-body design masses."""

# Imports
from shakebench.models.objects.mjcf import load_task_mjcf

# Model parameters
PEG_RADIUS_M = 0.018
PEG_TOP_RADIUS_M = 0.009
PEG_HEIGHT_M = 0.120
PEG_HEAD_RADIUS_M = 0.0125
PEG_MASS_KG = 0.135


# Public API
def add_ring_peg(asset, peg, contact, *, free=True):
    """Attach the authored pedestal geometry with the original free/fixed masses."""
    source = load_task_mjcf("ring_pedestal/model.xml")
    asset.extend(source.asset)
    for child in source.worldbody.find("body"):
        if child.tag == "freejoint":
            continue
        if child.tag == "geom" and child.get("group") == "0":
            if not free:
                child.set("mass", "0")
            if child.get("name") == "ring_board_floor_collision":
                child.attrib.pop("friction", None)
                child.attrib.pop("priority", None)
                child.attrib.update(contact)
        peg.append(child)
    return ["ring_board_floor_collision"], ["ring_peg_shaft_collision", "ring_peg_cap_collision"]
