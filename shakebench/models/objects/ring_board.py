"""A compact solid wooden base for the ring-stacking peg."""

# Imports
from shakebench.models.objects.mjcf import load_task_mjcf

# Model parameters
BOARD_RADIUS_M = 0.062
BOARD_HEIGHT_M = 0.012


# Public API
def add_ring_board(asset, body, contact_attributes, *, mass_kg=0.0):
    """Attach the authored board and apply its physical contact/mass settings."""
    source = load_task_mjcf("ring_pedestal/board.xml")
    asset.extend(source.asset)
    board = source.worldbody.find("body")
    collision = board.find("geom[@name='ring_board_floor_collision']")
    collision.attrib.pop("friction", None)
    collision.attrib.update(contact_attributes)
    collision.set("mass", str(mass_kg))
    body.extend(board)
    return ["ring_board_floor_collision"]
