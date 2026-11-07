"""Single wooden locomotive with contact shells and matte textured render geometry.

Every shell that shapes the silhouette is a real, colliding geom built here; the
environment copies each one to a render-only ``*_visual`` twin. MuJoCo uses the
convex hull of each sampled shell for collision.

The painted-wood finish is render-side only and moves no physics. ``rail_return_visuals``
re-points the ``*_visual`` twins at finer render meshes of the same shapes (chord error
under 0.3 mm); the four wheel twins are turned wheels whose sanded edges sit up to 1 mm
inside the collision cylinders, so drawn and colliding surfaces match closely but not
exactly. Render meshes carry texture coordinates into two procedural flat-sawn boards
(``WOOD_BOARD_SIZE_M``); parts, faces, wheels and sleeper variants sample different
windows of a board with the grain laid along each part's natural direction.
``add_rail_return_materials`` registers matte paint over the neutral painted-wood board
(the geom colour sets the hue), the bare-wood board for the sleepers and natural-wood
chimney and boss, and satin metal/steel. Collision meshes are unchanged.

+y is the front (low boiler, round front cap, flared chimney); the high cab is at -y.
The environment attaches these wheels to passive axles; rendering follows their physics poses.
"""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from shakebench.models import xml_path_completion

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
WHEEL_AXLE_DAMPING = 0.00001  # N m s / rad for the 200 g locomotive, scaled with vehicle mass.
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
STATION_DECAL_MATERIAL = "rail_return_station_decal_mat"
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
    STATION_DECAL_MATERIAL: (0.04, 0.08),
    GLASS_MATERIAL: (0.35, 0.55),
    METAL_MATERIAL: (0.30, 0.40),
    SOOT_MATERIAL: (0.03, 0.10),
    NATURAL_WOOD_MATERIAL: (0.05, 0.12),
    RAIL_STEEL_MATERIAL: (0.24, 0.28),
    RAIL_RUNNING_MATERIAL: (0.45, 0.50),
    TIE_WOOD_MATERIAL: (0.04, 0.10),
    TIE_WOOD_BOX_MATERIAL: (0.04, 0.10),
}

# Wood textures from shakebench/scripts/generate_rail_return_textures.py: two flat-sawn boards
# (grain along texture u) that do not tile. Texture coordinates are true scale, one board =
# WOOD_BOARD_SIZE_M, and every render-mesh part / face / wheel / sleeper gets its own window
# inside a board (texrepeat 1: MuJoCo >= 3.12 multiplies mesh UVs by texrepeat, older ones ignore it).
TEXTURE_DIR = Path(xml_path_completion("textures"))
PAINT_GRAIN_TEXTURE = "rail_return_wood_paint_tex"
BARE_WOOD_TEXTURE = "rail_return_wood_bare_tex"
STATION_GRAIN_TEXTURE = "rail_return_station_grain_tex"
RAIL_GRAIN_TEXTURE = "rail_return_brushed_steel_tex"
WOOD_TEXTURE_FILES = {
    PAINT_GRAIN_TEXTURE: "rail_return_wood_paint_board.png",
    BARE_WOOD_TEXTURE: "rail_return_wood_bare_board.png",
}
WOOD_BOARD_SIZE_M = (0.40, 0.20)  # along, across the grain; generator BOARD_SIZE_M must match
UV_MARGIN = 0.01
MATERIAL_TEXTURES = {
    # material: (texture, texrepeat, texuniform)
    STATION_DECAL_MATERIAL: (STATION_GRAIN_TEXTURE, (8.0, 8.0), True),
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
if set(TRAIN_GEOM_FINISH) != set(TRAIN_GEOM_NAMES):
    raise RuntimeError("TRAIN_GEOM_FINISH must give every train geom a colour and a material")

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


def _fmt(values):
    return " ".join(f"{value:.17g}" for value in values)


def _unit_hash(key, salt):
    """Deterministic number in [0, 1) from two small integers (places texture windows)."""
    h = (key * 0x9E3779B1 + salt * 0x85EBCA77 + 0x165667B1) & 0xFFFFFFFF
    h ^= h >> 15
    h = (h * 0x2C1B3C6D) & 0xFFFFFFFF
    h ^= h >> 12
    h = (h * 0x297A2D39) & 0xFFFFFFFF
    h ^= h >> 15
    return h / 4294967296.0


def _board_uv(along, across, key):
    """UVs for points given in metres along / across the grain, in a window chosen by ``key``.

    The window keeps true scale and lies wholly inside the board (the boards do not tile).
    """
    along, across = np.asarray(along, dtype=float), np.asarray(across, dtype=float)
    along, across = along - along.min(), across - across.min()
    extent_u, extent_v = along.max() / WOOD_BOARD_SIZE_M[0], across.max() / WOOD_BOARD_SIZE_M[1]
    room_u, room_v = 1.0 - 2.0 * UV_MARGIN - extent_u, 1.0 - 2.0 * UV_MARGIN - extent_v
    if room_u < 0.0 or room_v < 0.0:
        raise ValueError(f"texture window {extent_u:.2f} x {extent_v:.2f} boards does not fit one board")
    offset_u = UV_MARGIN + room_u * _unit_hash(key, 1)
    offset_v = UV_MARGIN + room_v * _unit_hash(key, 2)
    return np.stack([along / WOOD_BOARD_SIZE_M[0] + offset_u, across / WOOD_BOARD_SIZE_M[1] + offset_v], axis=1)


def _mesh(asset, name, vertices, faces, normals, texcoords=None):
    """Write an inline mesh with explicit vertex normals, every triangle wound outward."""
    vertices = np.asarray(vertices, dtype=float)
    normals = np.asarray(normals, dtype=float)
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    faces = np.array(faces, dtype=int)
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), normals[faces].sum(axis=1)) < 0
    faces[inward] = faces[inward][:, ::-1]
    attributes = dict(
        name=name,
        vertex=_fmt(vertices.ravel()),
        normal=_fmt(normals.ravel()),
        face=" ".join(str(index) for index in faces.ravel()),
    )
    if texcoords is not None:
        attributes["texcoord"] = _fmt(np.asarray(texcoords, dtype=float).ravel())
    ET.SubElement(asset, "mesh", **attributes)
    return name


def _rounded_box(
    asset, name, half_size, radius, *, edge_steps=3, panel_size=0.006, max_cells=6, pillow=0.09, grain=None
):
    """Convex rounded box: a core box swept by a sphere of ``radius``.

    Per face, ``edge_steps`` rows on each rim sweep the 45 degrees of edge rounding that
    belong to that face, and the flat panel is cut into cells of about ``panel_size``, since
    MuJoCo's per-vertex lighting shows no sheen on a single large quad. Positions are exact.
    ``pillow`` tilts only the panel normals (tangent at the panel rim, fading to zero at
    mid-edge): a sanded, soft look that moves no vertex, so the collision hull is unchanged.
    ``grain=(axis, key)`` adds planar UVs per face, with texture u (the grain) along ``axis``
    wherever that axis lies in the face (faces across it show end grain); each face reads its
    own board window.
    """
    half_size = np.asarray(half_size, dtype=float)
    core = half_size - radius
    rim = [math.pi / 4 * step / edge_steps for step in range(edge_steps, 0, -1)]
    fade = [1.0 - 4.0 * angle / math.pi for angle in rim]

    def axis_nodes(axis):
        # (core fraction, tan of the true edge tilt, tan of the shading tilt) along one axis.
        cells = max(1, min(max_cells, round(2.0 * core[axis] / panel_size)))
        bend = pillow * min(1.0, 2.0 * core[axis] / panel_size)
        nodes = [(-1.0, -math.tan(a), -math.tan(a) - bend * f) for a, f in zip(rim, fade)]
        nodes += [(s, 0.0, bend * s) for s in np.linspace(-1.0, 1.0, cells + 1)]
        nodes += [(1.0, math.tan(a), math.tan(a) + bend * f) for a, f in zip(reversed(rim), reversed(fade))]
        return nodes

    vertices, normals, faces, texcoords = [], [], [], []
    for axis in range(3):
        u_axis, v_axis = [index for index in range(3) if index != axis]
        u_nodes, v_nodes = axis_nodes(u_axis), axis_nodes(v_axis)
        if grain is not None:
            along = grain[0] if grain[0] != axis else u_axis
            across = v_axis if along == u_axis else u_axis
        for side in (-1.0, 1.0):
            start = len(vertices)
            for u_fraction, u_tan, u_bend in u_nodes:
                for v_fraction, v_tan, v_bend in v_nodes:
                    centre, direction, bent = np.zeros(3), np.zeros(3), np.zeros(3)
                    centre[axis], centre[u_axis], centre[v_axis] = (
                        side * core[axis],
                        u_fraction * core[u_axis],
                        v_fraction * core[v_axis],
                    )
                    direction[axis], direction[u_axis], direction[v_axis] = side, u_tan, v_tan
                    bent[axis], bent[u_axis], bent[v_axis] = side, u_bend, v_bend
                    vertices.append(centre + radius * direction / np.linalg.norm(direction))
                    normals.append(bent)
            if grain is not None:
                face = np.array(vertices[start:])
                texcoords.extend(_board_uv(face[:, along], face[:, across], grain[1] * 8 + 2 * axis + (side > 0)))
            columns = len(v_nodes)
            for row in range(len(u_nodes) - 1):
                for column in range(columns - 1):
                    a = start + row * columns + column
                    faces.extend(((a, a + 1, a + columns + 1), (a, a + columns + 1, a + columns)))
    return _mesh(asset, name, vertices, faces, normals, texcoords if grain is not None else None)


def _arc(centre_r, centre_h, radius, start_deg, stop_deg, steps):
    """Profile points ``(r, h, normal_r, normal_h)`` along a circular arc, outward normals."""
    points = []
    for angle in np.radians(np.linspace(start_deg, stop_deg, steps + 1)):
        points.append(
            (centre_r + radius * math.cos(angle), centre_h + radius * math.sin(angle), math.cos(angle), math.sin(angle))
        )
    return points


def _cone_normal(r0, h0, r1, h1):
    """Outward profile normal of the straight segment (r0, h0) -> (r1, h1), going up."""
    normal = np.array((h1 - h0, -(r1 - r0)))
    return normal / np.linalg.norm(normal)


def _lathe(asset, name, rings, *, axis=2, slices=36, uv=None):
    """Surface of revolution from rings ``(r, h, normal_r, normal_h)``, listed bottom to top.

    ``r == 0`` is a pole (cap centre). Two consecutive rings on the same circle form a crease
    (new normals, no faces between them). ``h`` runs along body ``axis`` (1 = y, 2 = z).
    ``uv`` adds texture coordinates (render meshes), each in its own board window:
    ``("turned", key, seam)`` lays the grain along the axis and unrolls the surface around it
    at true scale, starting and ending at angle ``seam`` (radians from the first cross axis),
    while its pole caps get a separate planar window, like end grain;
    ``("planar", (a, b), key)`` projects onto body axes ``a`` (grain) and ``b``.
    """
    if uv is None:
        angles = np.linspace(0.0, 2.0 * math.pi, slices, endpoint=False)
    else:  # one extra seam column so the unrolled coordinate runs 0 -> circumference
        angles = (uv[2] if uv[0] == "turned" else 0.0) + np.linspace(0.0, 2.0 * math.pi, slices + 1)
    columns = len(angles)
    across = [index for index in range(3) if index != axis]
    vertices, normals, faces, ring_ids, along, around = [], [], [], [], [], []
    unroll = max(r for r, *_ in rings)
    turned = uv is not None and uv[0] == "turned"
    end_faces = []  # turned only: vertices of the pole caps, which get a planar (end-grain) window
    for r, h, normal_r, normal_h in rings:
        ids = []
        for angle in [0.0] if r == 0.0 else angles:
            point, normal = np.zeros(3), np.zeros(3)
            point[across[0]], point[across[1]], point[axis] = r * math.cos(angle), r * math.sin(angle), h
            normal[across[0]], normal[across[1]], normal[axis] = (
                normal_r * math.cos(angle),
                normal_r * math.sin(angle),
                normal_h,
            )
            ids.append(len(vertices))
            vertices.append(point)
            normals.append(normal)
            along.append(h)
            around.append(unroll * (angle - angles[0]) if r > 0.0 else math.pi * unroll)
        ring_ids.append(ids)
    span = columns - 1 if uv is not None else columns
    for (r0, h0, *_), (r1, h1, *_), lower, upper in zip(rings, rings[1:], ring_ids, ring_ids[1:]):
        if (r0, h0) == (r1, h1):
            continue
        if turned and (len(lower) == 1 or len(upper) == 1):  # cap: re-use its rim with planar UVs
            rim = lower if len(upper) == 1 else upper
            copies = list(range(len(vertices), len(vertices) + len(rim)))
            vertices.extend(vertices[i] for i in rim)
            normals.extend(normals[i] for i in rim)
            along.extend(along[i] for i in rim)
            around.extend(around[i] for i in rim)
            end_faces.extend([*copies, (upper if len(upper) == 1 else lower)[0]])
            lower, upper = (lower, copies) if len(lower) == 1 else (copies, upper)
        if len(lower) == 1:
            faces.extend((lower[0], upper[k], upper[(k + 1) % columns]) for k in range(span))
        elif len(upper) == 1:
            faces.extend((lower[k], lower[(k + 1) % columns], upper[0]) for k in range(span))
        else:
            for k in range(span):
                following = (k + 1) % columns
                faces.extend(((lower[k], lower[following], upper[following]), (lower[k], upper[following], upper[k])))
    texcoords = None
    if turned:
        points, cap = np.array(vertices), np.zeros(len(vertices), dtype=bool)
        cap[end_faces] = True
        texcoords = np.zeros((len(vertices), 2))
        texcoords[~cap] = _board_uv(np.array(along)[~cap], np.array(around)[~cap], uv[1])
        if cap.any():
            texcoords[cap] = _board_uv(points[cap, across[0]], points[cap, across[1]], uv[1] + 1000)
    elif uv is not None:
        points = np.array(vertices)
        texcoords = _board_uv(points[:, uv[1][0]], points[:, uv[1][1]], uv[2])
    return _mesh(asset, name, vertices, faces, normals, texcoords)


def _extruded_profile(asset, name, profile, half_length, chamfer, *, length_steps=1, grain_key=None):
    """Extrude a convex, counterclockwise x/z profile ``(x, z, nx, nz)`` along y.

    Both ends get a 45-degree chamfer of width ``chamfer``, so no knife edge is left to
    render flat; the overall length stays ``2 * half_length``. ``length_steps`` adds rings
    along y for smoother per-vertex lighting (render meshes only). ``grain_key`` adds UVs:
    grain along y and the other coordinate running along the profile (one extra seam point
    closes the loop, at the first profile point); each end cap gets its own planar window.
    """
    points = np.array([(x, z) for x, z, _, _ in profile])
    outward = np.array([(nx, nz) for _, _, nx, nz in profile])
    outward /= np.linalg.norm(outward, axis=1, keepdims=True)
    textured = grain_key is not None
    if textured:  # repeat the first point so the profile coordinate can run 0 -> perimeter
        points, outward = np.vstack([points, points[:1]]), np.vstack([outward, outward[:1]])
    inset = points - chamfer * outward
    along_profile = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    vertices, normals, faces, regions = [], [], [], []  # region per vertex: 0 sides, 1 / 2 end caps

    def ring(xz, y, normal_xz, normal_y, region=0):
        ids = list(range(len(vertices), len(vertices) + len(xz)))
        vertices.extend((x, y, z) for x, z in xz)
        normals.extend((nx, normal_y, nz) for nx, nz in normal_xz)
        regions.extend([region] * len(xz))
        return ids

    def band(first, second):
        count = len(first) - 1 if textured else len(first)
        for k in range(count):
            following = (k + 1) % len(first)
            faces.extend(((first[k], first[following], second[following]), (first[k], second[following], second[k])))

    sides = [
        ring(points, y, outward, 0.0)
        for y in np.linspace(-half_length + chamfer, half_length - chamfer, length_steps + 1)
    ]
    bevel_back = ring(inset, -half_length, outward, -1.0)
    bevel_front = ring(inset, half_length, outward, 1.0)
    for first, second in zip(sides, sides[1:]):
        band(first, second)
    band(bevel_back, sides[0])
    band(sides[-1], bevel_front)
    for region, (y, sign) in enumerate(((-half_length, -1.0), (half_length, 1.0)), start=1):
        cap = ring(inset, y, np.zeros_like(outward), sign, region)
        centre = len(vertices)
        x, z = inset[:-1].mean(axis=0) if textured else inset.mean(axis=0)
        vertices.append((x, y, z))
        normals.append((0.0, sign, 0.0))
        regions.append(region)
        count = len(cap) - 1 if textured else len(cap)
        faces.extend((centre, cap[k], cap[(k + 1) % len(cap)]) for k in range(count))
    texcoords = None
    if textured:
        points, regions = np.array(vertices), np.array(regions)
        perimeter = np.tile(along_profile, len(vertices) // len(along_profile) + 1)[: len(vertices)]
        texcoords = np.zeros((len(vertices), 2))
        sides = regions == 0  # side and bevel rings come first, each a full profile, so the tiling lines up
        texcoords[sides] = _board_uv(points[sides, 1], perimeter[sides], grain_key * 4)
        for region in (1, 2):
            cap = regions == region
            texcoords[cap] = _board_uv(points[cap, 0], points[cap, 2], grain_key * 4 + region)
    return _mesh(asset, name, vertices, faces, normals, texcoords)


def _roof_profile(half_width=0.029, height=0.020, eave=0.003, corner=0.001, steps=28, corner_steps=2):
    """Wide arched roof: a short vertical eave fascia under a half-elliptic arch."""
    rise = height - eave
    profile = _arc(half_width - corner, corner, corner, -90, 0, corner_steps)
    for t in np.linspace(0.0, math.pi, steps + 1):
        normal = np.array((rise * math.cos(t), half_width * math.sin(t)))
        normal /= np.linalg.norm(normal)
        profile.append((half_width * math.cos(t), eave + rise * math.sin(t), *normal))
    profile += _arc(-half_width + corner, corner, corner, 180, 270, corner_steps)
    return profile


def _chimney_rings(lip_steps=(1, 3)):
    """Flared chimney as three convex lathes: narrow stem, trumpet flare, rounded lip."""
    stem_bottom, stem_top, flare_top = (0.0060, 0.026), (0.0076, 0.0455), (0.0150, 0.0598)
    stem_normal = _cone_normal(*stem_bottom, *stem_top)
    flare_normal = _cone_normal(*stem_top, *flare_top)
    neck = (stem_normal + flare_normal) / np.linalg.norm(stem_normal + flare_normal)
    stem = [
        (0.0, stem_bottom[1], 0.0, -1.0),
        (*stem_bottom, 0.0, -1.0),
        (*stem_bottom, *stem_normal),
        (*stem_top, *neck),
        (*stem_top, 0.0, 1.0),
        (0.0, stem_top[1], 0.0, 1.0),
    ]
    flare = [
        (0.0, stem_top[1], 0.0, -1.0),
        (*stem_top, 0.0, -1.0),
        (*stem_top, *neck),
        (*flare_top, *flare_normal),
        (*flare_top, 0.0, 1.0),
        (0.0, flare_top[1], 0.0, 1.0),
    ]
    lip_radius, lip_bottom, top = 0.0162, 0.0588, CHIMNEY_TOP_Z_M
    rim = [(0.0, lip_bottom, 0.0, -1.0)]
    rim += _arc(lip_radius - 0.0009, lip_bottom + 0.0009, 0.0009, -90, 0, lip_steps[0])
    rim += _arc(lip_radius - 0.0017, top - 0.0017, 0.0017, 0, 90, lip_steps[1])
    rim += [(0.0, top, 0.0, 1.0)]
    return stem, flare, rim


def _boiler_cap_rings(radius=0.0195, depth=0.0038, dome=0.0004, edge_steps=3, dome_fractions=(0.66, 0.33)):
    """Round front end cap: a disc 1.5 mm proud of the boiler, rounded lip, shallow dome."""
    front_edge = 0.0015
    rings = [(0.0, 0.0, 0.0, -1.0), (radius, 0.0, 0.0, -1.0), (radius, 0.0, 1.0, 0.0)]
    rings += _arc(radius - front_edge, depth - front_edge, front_edge, 0, 90, edge_steps)
    base = radius - front_edge
    sphere = (base * base + dome * dome) / (2.0 * dome)
    centre_h = depth + dome - sphere
    for r in (fraction * base for fraction in dome_fractions):
        h = centre_h + math.sqrt(sphere * sphere - r * r)
        rings.append((r, h, r / sphere, (h - centre_h) / sphere))
    rings.append((0.0, depth + dome, 0.0, 1.0))
    return rings


def _small_dome_rings(radius=0.0055, bottom=0.0272, top=0.040, edge=0.0014, steps=3):
    """Short, thin black boss on the boiler next to the cab: a cylinder with a soft top edge."""
    rings = [(0.0, bottom, 0.0, -1.0), (radius, bottom, 0.0, -1.0), (radius, bottom, 1.0, 0.0)]
    rings += _arc(radius - edge, top - edge, edge, 0, 90, steps)
    rings.append((0.0, top, 0.0, 1.0))
    return rings


def _boiler_rings(radius=0.018, half_length=0.037, max_step=0.004):
    """The boiler barrel along its own z (the twin keeps the collision cylinder's quat)."""
    rings = [(0.0, -half_length, 0.0, -1.0), (radius, -half_length, 0.0, -1.0), (radius, -half_length, 1.0, 0.0)]
    rings += [(radius, half_length, 1.0, 0.0), (radius, half_length, 0.0, 1.0), (0.0, half_length, 0.0, 1.0)]
    return _densify(rings, max_step)


def _wheel_rings(steps=6):
    """Drawn toy wheel: the collision cylinder's envelope with both outer edges sanded round."""
    radius, half_width, edge = WHEEL_RADIUS_M, WHEEL_HALF_WIDTH_M, WHEEL_EDGE_RADIUS_M
    rings = [(0.0, -half_width, 0.0, -1.0)]
    rings += _arc(radius - edge, -half_width + edge, edge, -90, 0, steps)
    rings += _arc(radius - edge, half_width - edge, edge, 0, 90, steps)
    rings.append((0.0, half_width, 0.0, 1.0))
    return rings


def _densify(rings, max_step):
    """Insert rings along long straight profile segments, interpolating the normals too."""
    out = [rings[0]]
    for start, stop in zip(rings, rings[1:]):
        r0, h0, r1, h1 = start[0], start[1], stop[0], stop[1]
        if r0 > 0.0 and r1 > 0.0 and (r0, h0) != (r1, h1):
            count = math.ceil(math.hypot(r1 - r0, h1 - h0) / max_step)
            for k in range(1, count):
                t = k / count
                out.append(tuple(a + t * (b - a) for a, b in zip(start, stop)))
        out.append(stop)
    return out


def add_rail_return_materials(asset):
    """Register the RailReturn wood-grain textures and finish materials on ``<asset>``.

    Called by ``add_rail_return_train``, the one RailReturn builder that receives the asset
    element; ``rail_return_visuals`` only references these names. The PNGs come from
    ``python -m shakebench.scripts.generate_rail_return_textures``.
    """
    for texture, file_name in WOOD_TEXTURE_FILES.items():
        path = TEXTURE_DIR / file_name
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} is missing: run python -m shakebench.scripts.generate_rail_return_textures"
            )
        ET.SubElement(asset, "texture", name=texture, type="2d", file=str(path))
    # Push-T's matte micro-speckles, neutral so the station geom retains its blue tint.
    ET.SubElement(
        asset,
        "texture",
        name=STATION_GRAIN_TEXTURE,
        type="2d",
        builtin="flat",
        width="128",
        height="128",
        rgb1="1 1 1",
        mark="random",
        markrgb="0.77 0.78 0.79",
        random="0.2",
    )
    # Anisotropic material repeats stretch the low-contrast marks along the rail.
    ET.SubElement(
        asset,
        "texture",
        name=RAIL_GRAIN_TEXTURE,
        type="2d",
        builtin="flat",
        width="256",
        height="256",
        rgb1="0.97 0.97 0.97",
        mark="random",
        markrgb="0.87 0.88 0.89",
        random="0.15",
    )
    for name, (specular, shininess) in FINISH_MATERIALS.items():
        attributes = dict(name=name, rgba="1 1 1 1", specular=str(specular), shininess=str(shininess), reflectance="0")
        if name in MATERIAL_TEXTURES:
            texture, repeat, uniform = MATERIAL_TEXTURES[name]
            attributes.update(texture=texture, texrepeat=_fmt(repeat), texuniform="true" if uniform else "false")
        ET.SubElement(asset, "material", **attributes)


def add_rail_return_render_meshes(asset):
    """Register the finer render meshes named in ``TRAIN_RENDER_MESHES`` on ``<asset>``.

    Finer approximations of the shell surfaces with normals and texture coordinates;
    only render-only ``*_visual`` twins reference them. Contact meshes retain their original tessellation.
    """
    fine_box = dict(edge_steps=6, panel_size=0.004, max_cells=10)
    names = TRAIN_RENDER_MESHES
    stem, flare, rim = _chimney_rings(lip_steps=(3, 6))
    # Grain: chassis and roof along the length (y), cab boards upright (z), end plate across (x).
    _rounded_box(
        asset, names["rail_return_chassis"], (0.025, TRAIN_HALF_LENGTH_M, 0.005), 0.0035, grain=(1, 1), **fine_box
    )
    _rounded_box(asset, names["rail_return_cab"], CAB_HALF_SIZE_M, 0.005, grain=(2, 2), **fine_box)
    _rounded_box(asset, names["rail_return_front_plate"], (0.024, 0.002, 0.013), 0.0018, grain=(0, 3), **fine_box)
    roof = _roof_profile(steps=56, corner_steps=4)
    _extruded_profile(asset, names["rail_return_roof"], roof, 0.023, 0.0012, length_steps=8, grain_key=4)
    # Turned parts: grain along the turning axis; the unrolled seam faces down (boiler, its twin
    # keeps the collision quat that maps local +y up) or away from the arm (chimney, boss).
    _lathe(asset, names["rail_return_boiler"], _boiler_rings(), slices=64, uv=("turned", 5, -0.5 * math.pi))
    _lathe(asset, names["rail_return_chimney_stem"], _densify(stem, 0.002), slices=64, uv=("turned", 6, math.pi))
    _lathe(asset, names["rail_return_chimney_flare"], _densify(flare, 0.0015), slices=64, uv=("turned", 7, math.pi))
    _lathe(asset, names["rail_return_chimney_rim"], rim, slices=64, uv=("turned", 8, math.pi))
    dome = _densify(_small_dome_rings(steps=6), 0.002)
    _lathe(asset, names["rail_return_small_dome"], dome, slices=48, uv=("turned", 9, math.pi))
    # Discs seen face-on: flat-sawn grain across the cap (along x) and across each wheel face.
    cap = _boiler_cap_rings(edge_steps=6, dome_fractions=(0.8, 0.6, 0.4, 0.2))
    _lathe(asset, names["rail_return_boiler_cap"], cap, axis=1, slices=64, uv=("planar", (0, 2), 10))
    for index, mesh in enumerate(WHEEL_RENDER_MESHES):
        _lathe(asset, mesh, _wheel_rings(), slices=64, uv=("planar", (1, 0), 11 + index))
    # Sleepers: lengthwise grain (x) from the bare-wood board, softly sanded edges.
    for index, mesh in enumerate(TIE_RENDER_MESHES):
        _rounded_box(
            asset,
            mesh,
            (TIE_HALF_SPAN_M, TIE_HALF_WIDTH_M, TIE_HEIGHT_M / 2),
            TIE_EDGE_RADIUS_M,
            edge_steps=2,
            panel_size=0.006,
            max_cells=8,
            pillow=0.03,
            grain=(0, 20 + index),
        )


def add_rail_return_train(asset, train, mass_kg):
    """Build one rigid engine; wheel contacts still carry its prescribed total mass.

    Preserve the original 90 mm chassis / four-wheel mass distribution as an
    explicit inertial, scaled by the task mass. Recomputing inertia from a thin
    cosmetic base perturbs the stiff deck/contact solver. New shells change the
    contact silhouette, without changing the calibrated inertial profile.
    """
    scale = mass_kg / 0.20
    ET.SubElement(
        train,
        "inertial",
        mass=str(0.20000000000000007 * scale),
        pos="0 0 -0.0031999999999999997",
        quat="0.5 0.5 -0.5 0.5",
        diaginertia=_fmt(scale * np.array((0.0002044533333333334, 0.00016420533333333335, 0.00008145866666666667))),
    )
    add_rail_return_materials(asset)
    add_rail_return_render_meshes(asset)
    stem, flare, rim = _chimney_rings()
    meshes = {
        "chassis": _rounded_box(asset, "rail_return_chassis_mesh", (0.025, TRAIN_HALF_LENGTH_M, 0.005), 0.0035),
        "cab": _rounded_box(asset, "rail_return_cab_mesh", CAB_HALF_SIZE_M, 0.005),
        "front_plate": _rounded_box(asset, "rail_return_front_plate_mesh", (0.024, 0.002, 0.013), 0.0018),
        "roof": _extruded_profile(asset, "rail_return_roof_mesh", _roof_profile(), 0.023, 0.0012),
        "chimney_stem": _lathe(asset, "rail_return_chimney_stem_mesh", stem),
        "chimney_flare": _lathe(asset, "rail_return_chimney_mesh", flare),
        "chimney_rim": _lathe(asset, "rail_return_chimney_rim_mesh", rim, slices=32),
        "small_dome": _lathe(asset, "rail_return_small_dome_mesh", _small_dome_rings(), slices=28),
        "boiler_cap": _lathe(asset, "rail_return_boiler_cap_mesh", _boiler_cap_rings(), axis=1, slices=36),
    }

    def add(name, shape, pos, size=(), quat=None):
        rgba, material = TRAIN_GEOM_FINISH[name]
        attributes = dict(name=name, pos=_fmt(pos), rgba=_fmt(rgba), material=material, mass="0", group="1")
        if shape in meshes:
            attributes.update(type="mesh", mesh=meshes[shape])
        else:
            attributes.update(type=shape, size=_fmt(size))
        if quat is not None:
            attributes["quat"] = _fmt(quat)
        ET.SubElement(train, "geom", **attributes)

    add("rail_return_chassis", "chassis", (0, 0, -0.009))
    for index, (x, y) in enumerate((x, y) for x in (-0.026, 0.026) for y in (-0.029, 0.029)):
        add(
            WHEEL_GEOM_NAMES[index],
            "cylinder",
            (x, y, -0.016),
            (WHEEL_RADIUS_M, WHEEL_HALF_WIDTH_M),
            quat=(math.sqrt(0.5), 0, math.sqrt(0.5), 0),
        )
    add("rail_return_cab", "cab", CAB_POS_M)
    add("rail_return_roof", "roof", (0, -0.037, 0.044))
    add(
        "rail_return_boiler", "cylinder", (0, 0.021, 0.012), (0.018, 0.037), quat=(math.sqrt(0.5), math.sqrt(0.5), 0, 0)
    )
    add("rail_return_boiler_cap", "boiler_cap", (0, 0.0555, 0.012))
    add("rail_return_front_plate", "front_plate", (0, 0.058, -0.001))
    add("rail_return_chimney_stem", "chimney_stem", (*CHIMNEY_AXIS_XY_M, 0))
    add("rail_return_chimney_flare", "chimney_flare", (*CHIMNEY_AXIS_XY_M, 0))
    add("rail_return_chimney_rim", "chimney_rim", (*CHIMNEY_AXIS_XY_M, 0))
    add("rail_return_small_dome", "small_dome", (0, -0.002, 0))
    return list(TRAIN_GEOM_NAMES)


def add_passive_wheels(vehicle, wheel_names, mass_kg):
    """Move each wheel and its render details onto an unactuated, resistive axle."""
    remaining = 1 - len(wheel_names) * WHEEL_MASS_FRACTION
    inertial = vehicle.find("inertial")
    inertial.set("mass", str(mass_kg * remaining))
    inertial.set("diaginertia", _fmt(np.fromstring(inertial.get("diaginertia"), sep=" ") * remaining))
    wheel_mass = mass_kg * WHEEL_MASS_FRACTION
    for name in wheel_names:
        geom = vehicle.find(f"geom[@name='{name}']")
        centre = geom.get("pos")
        radius, half_width = np.fromstring(geom.get("size"), sep=" ")
        wheel = ET.SubElement(vehicle, "body", name=name + "_body")
        ET.SubElement(
            wheel,
            "joint",
            name=name + "_axle",
            type="hinge",
            pos=centre,
            axis="1 0 0",
            limited="false",
            stiffness="0",
            armature="0",
            damping=str(WHEEL_AXLE_DAMPING * mass_kg / 0.20),
            frictionloss=str(WHEEL_AXLE_FRICTION_NM * mass_kg / 0.20),
        )
        transverse = wheel_mass * (3 * radius**2 + 4 * half_width**2) / 12
        ET.SubElement(
            wheel,
            "inertial",
            pos=centre,
            mass=str(wheel_mass),
            diaginertia=_fmt((wheel_mass * radius**2 / 2, transverse, transverse)),
        )
        for part in list(vehicle.findall("geom")):
            if part.get("name") == name or part.get("name").startswith(name + "_"):
                vehicle.remove(part)
                wheel.append(part)
