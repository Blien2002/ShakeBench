"""Dimensions, names and finish metadata of the authored RailReturn MJCF."""

# Imports
from pathlib import Path

from shakebench.models import xml_path_completion

# Model parameters
# Design geometry below is authored at full size, then scaled once at scene assembly.
MODEL_SCALE = 0.8
TRAIN_HALF_LENGTH_M = 0.060

# Paint colours of the wood itself: brighter, warm hues (the grain texture averages ~0.92).
BODY_RGBA = (0.94, 0.14, 0.09, 1.0)
ROOF_RGBA = (0.86, 0.115, 0.075, 1.0)
WHEEL_RGBA = (0.95, 0.43, 0.065, 1.0)
BLACK_RGBA = (0.11, 0.105, 0.10, 1.0)
CHIMNEY_RGBA = (0.80, 0.50, 0.25, 1.0)  # natural amber wood under a matte clear finish
WHEEL_GEOM_NAMES = tuple(f"rail_return_wheel_{index}" for index in range(4))

TRAIN_GEOM_NAMES = (
    "rail_return_chassis",
    *WHEEL_GEOM_NAMES,
    "rail_return_cab",
    "rail_return_roof",
    "rail_return_boiler",
    "rail_return_front_plate",
    "rail_return_chimney_stem",
    "rail_return_chimney_flare",
    "rail_return_chimney_rim",
    "rail_return_small_dome",
    "rail_return_boiler_cap",
)

# Body-frame facts that rail_return_visuals places its decals against (metres).
WHEEL_RADIUS_M = 0.014
WHEEL_HALF_WIDTH_M = 0.006
WHEEL_MASS_FRACTION = 0.025  # Per wheel; the remaining 90% stays in the vehicle body.
WHEEL_AXLE_DAMPING = 0.00003  # N m s / rad for the 200 g locomotive, scaled with vehicle mass.
WHEEL_AXLE_FRICTION_NM = 0.0001
CAB_POS_M = (0.0, -0.038, 0.019)
CAB_HALF_SIZE_M = (0.025, 0.022, 0.026)
CHIMNEY_AXIS_XY_M = (0.0, 0.039)
CHIMNEY_TOP_Z_M = 0.0635
CHIMNEY_BORE_RADIUS_M = 0.0105

# Render-only materials. Colour comes from each geom's rgba, which MuJoCo lets override the
# material colour; a material's texture multiplies it. Everything painted is matte.
PAINT_MATERIAL = "rail_return_lacquer_mat"  # matte paint over wood grain (render meshes with UVs)
BLACK_PAINT_MATERIAL = "rail_return_black_lacquer_mat"
DECAL_PAINT_MATERIAL = "rail_return_decal_paint_mat"  # untextured matte paint for small decals
GLASS_MATERIAL = "rail_return_glass_mat"
METAL_MATERIAL = "rail_return_bright_metal_mat"
SOOT_MATERIAL = "rail_return_soot_mat"
NATURAL_WOOD_MATERIAL = "rail_return_natural_wood_mat"
RAIL_STEEL_MATERIAL = "rail_return_rail_steel_mat"
RAIL_RUNNING_MATERIAL = "rail_return_rail_running_mat"
TIE_WOOD_MATERIAL = "rail_return_tie_wood_mat"  # sleeper render meshes with UVs
TIE_WOOD_BOX_MATERIAL = "rail_return_tie_wood_box_mat"  # plain box sleepers (fallback)

FINISH_MATERIALS = {
    # (specular, shininess): low and broad everywhere, so nothing reads as plastic or chrome.
    PAINT_MATERIAL: (0.06, 0.10),
    BLACK_PAINT_MATERIAL: (0.10, 0.12),
    DECAL_PAINT_MATERIAL: (0.06, 0.10),
    GLASS_MATERIAL: (0.35, 0.55),
    METAL_MATERIAL: (0.30, 0.40),
    SOOT_MATERIAL: (0.03, 0.10),
    NATURAL_WOOD_MATERIAL: (0.05, 0.12),
    RAIL_STEEL_MATERIAL: (0.24, 0.28),
    RAIL_RUNNING_MATERIAL: (0.45, 0.50),
    TIE_WOOD_MATERIAL: (0.04, 0.10),
    TIE_WOOD_BOX_MATERIAL: (0.04, 0.10),
}

# Checked-in wood textures under models/assets/textures/: two flat-sawn boards
# (grain along texture u) that do not tile. Texture coordinates are true scale, one board =
# WOOD_BOARD_SIZE_M, and every render-mesh part / face / wheel / sleeper gets its own window
# inside a board (texrepeat 1: MuJoCo >= 3.12 multiplies mesh UVs by texrepeat, older ones ignore it).
TEXTURE_DIR = Path(xml_path_completion("textures"))
PAINT_GRAIN_TEXTURE = "rail_return_wood_paint_tex"
BARE_WOOD_TEXTURE = "rail_return_wood_bare_tex"
RAIL_GRAIN_TEXTURE = "rail_return_brushed_steel_tex"

WOOD_TEXTURE_FILES = {
    PAINT_GRAIN_TEXTURE: "rail_return_wood_paint_board.png",
    BARE_WOOD_TEXTURE: "rail_return_wood_bare_board.png",
}

WOOD_BOARD_SIZE_M = (0.40, 0.20)  # along, across the grain in the checked-in textures
UV_MARGIN = 0.01

MATERIAL_TEXTURES = {
    # material: (texture, texrepeat, texuniform)
    RAIL_STEEL_MATERIAL: (RAIL_GRAIN_TEXTURE, (128.0, 4.0), True),
    RAIL_RUNNING_MATERIAL: (RAIL_GRAIN_TEXTURE, (128.0, 4.0), True),
    PAINT_MATERIAL: (PAINT_GRAIN_TEXTURE, (1.0, 1.0), False),
    BLACK_PAINT_MATERIAL: (PAINT_GRAIN_TEXTURE, (1.0, 1.0), False),
    TIE_WOOD_MATERIAL: (BARE_WOOD_TEXTURE, (1.0, 1.0), False),
    NATURAL_WOOD_MATERIAL: (BARE_WOOD_TEXTURE, (1.0, 1.0), False),
    # Fallback for plain box sleepers: MuJoCo projects along z, one board per 2 / texrepeat metres.
    TIE_WOOD_BOX_MATERIAL: (BARE_WOOD_TEXTURE, (2 / WOOD_BOARD_SIZE_M[0], 2 / WOOD_BOARD_SIZE_M[1]), True),
}

TRAIN_GEOM_FINISH = {
    "rail_return_chassis": (BODY_RGBA, PAINT_MATERIAL),
    **{name: (WHEEL_RGBA, PAINT_MATERIAL) for name in WHEEL_GEOM_NAMES},
    "rail_return_cab": (BODY_RGBA, PAINT_MATERIAL),
    "rail_return_roof": (ROOF_RGBA, PAINT_MATERIAL),
    "rail_return_boiler": (BODY_RGBA, PAINT_MATERIAL),
    "rail_return_front_plate": (BODY_RGBA, PAINT_MATERIAL),
    "rail_return_chimney_stem": (CHIMNEY_RGBA, NATURAL_WOOD_MATERIAL),
    "rail_return_chimney_flare": (CHIMNEY_RGBA, NATURAL_WOOD_MATERIAL),
    "rail_return_chimney_rim": (CHIMNEY_RGBA, NATURAL_WOOD_MATERIAL),
    "rail_return_small_dome": (CHIMNEY_RGBA, NATURAL_WOOD_MATERIAL),
    "rail_return_boiler_cap": (BODY_RGBA, PAINT_MATERIAL),
}

# Render meshes for the *_visual twins: same shapes as the collision geoms, finer tessellation
# and texture coordinates. Each wheel has its own rounded-edge mesh, so its grain differs.
WHEEL_RENDER_MESHES = tuple(f"rail_return_wheel_render_mesh_{index}" for index in range(len(WHEEL_GEOM_NAMES)))
WHEEL_RENDER_MESH = WHEEL_RENDER_MESHES[0]

TRAIN_RENDER_MESHES = {
    "rail_return_chassis": "rail_return_chassis_render_mesh",
    **dict(zip(WHEEL_GEOM_NAMES, WHEEL_RENDER_MESHES)),
    "rail_return_cab": "rail_return_cab_render_mesh",
    "rail_return_roof": "rail_return_roof_render_mesh",
    "rail_return_boiler": "rail_return_boiler_render_mesh",
    "rail_return_front_plate": "rail_return_front_plate_render_mesh",
    "rail_return_chimney_stem": "rail_return_chimney_stem_render_mesh",
    "rail_return_chimney_flare": "rail_return_chimney_flare_render_mesh",
    "rail_return_chimney_rim": "rail_return_chimney_rim_render_mesh",
    "rail_return_small_dome": "rail_return_small_dome_render_mesh",
    "rail_return_boiler_cap": "rail_return_boiler_cap_render_mesh",
}

WHEEL_EDGE_RADIUS_M = 0.0024  # sanded edge of the drawn wheel, inside the collision cylinder

# Sleepers (render-only, drawn by rail_return_visuals): standard size, sanded edges, and
# several meshes that read different windows of the bare-wood board.
TIE_HALF_SPAN_M = 0.046
TIE_HALF_WIDTH_M = 0.0045
TIE_HEIGHT_M = 0.003
TIE_EDGE_RADIUS_M = 0.0006
TIE_RENDER_MESHES = tuple(f"rail_return_tie_render_mesh_{index}" for index in range(7))


# Internal helpers


# Public API


# Model initialization
if set(TRAIN_GEOM_FINISH) != set(TRAIN_GEOM_NAMES):
    raise RuntimeError("TRAIN_GEOM_FINISH must give every train geom a colour and a material")
