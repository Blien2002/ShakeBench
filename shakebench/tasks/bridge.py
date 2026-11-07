"""Stack bridge geometry, explicit starts, route selection and success-only quotas.

Distances and yaw below are in the tabletop frame. Thresholds are provisional
until the physical calibration sweep documented in docs/stack_bridge.md passes.
"""

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from copy import deepcopy

import numpy as np

SCHEMA = "shakebench.stack_bridge.states"
SCHEMA_VERSION = 3
TASK = {"task_type": "stack_bridge", "version": 3}
HALF = 0.025
SPAN = 0.110
FIXED_XY_M = (-0.150, -0.090)
FIXED_GOALS = (((-0.040, -0.090), 0.0), ((-0.150, 0.020), np.pi / 2))
LEGACY_ARCH_HEIGHT = 0.065
LEGACY_FOOT_HALF = np.array([0.025, 0.025, LEGACY_ARCH_HEIGHT / 2])
ARCH_INNER_RADIUS = 0.030
ARCH_OUTER_RADIUS = 0.080
ARCH_DEPTH = 0.050
ARCH_SECTORS = 64
ARCH_HEIGHT = ARCH_OUTER_RADIUS
REFERENCE_HALF_M = 0.0315  # Inclusive outer boundary of the 63 mm target sticker.
REFERENCE_EPS_M = 1e-7  # Explicit 0.1 micrometre float32 boundary tolerance.
EVAL_KEYS = ("movable_com_in_reference", "arch_above_bases", "arch_bottom_on_both_bases")
DENSITY = 650.0
LEGACY_PUSH_DISTANCE = 0.045
PUSH_DISTANCE = 0.050
ROUTE_CALIBRATION_ID = "bridge-response-canonical-v2-level1-20261030"
RESPONSE_WINDOW_S = 1.0
SAMPLING_PROFILE_ID = "bridge-connected-workspace-v2"
MOVABLE_XY_BOUNDS_M = ((-0.240, -0.244), (0.020, 0.220))
ARCH_XY_BOUNDS_M = ((-0.200, 0.060), (0.025, 0.180))
ARCH_BASE_CLEARANCE_M = 0.084 + 0.036 + 0.012
PUSH_YAW = np.deg2rad(12)
EDGE_MARGIN = 0.020
SWEEP_RADIUS = 0.060
HOLD_S = 0.5
DRIFT_M = 0.003
DRIFT_RAD = np.deg2rad(2)


def square_yaw(error):
    """Smallest equivalent rotation for an unmarked square (90 degree symmetry)."""
    return (np.asarray(error) + np.pi / 4) % (np.pi / 2) - np.pi / 4


def yaw_rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def legacy_default_state(route="push"):
    """Retain the explicit v1 layout for replay of existing local states."""
    if route not in {"push", "grasp"}:
        raise ValueError("route must be push or grasp")
    return {
        "state_id": f"bridge-dev-{route}",
        "task": {"task_type": "stack_bridge", "version": 1},
        "fixed_xy_m": [-0.150, -0.090],
        "bridge_yaw_rad": 0.0,
        "movable_xy_m": [-0.010, -0.090] if route == "push" else [-0.165, 0.080],
        "movable_yaw_rad": 0.0,
        "arch_xy_m": [-0.070, 0.185],
        "arch_yaw_rad": 0.0,
        "requested_route": route,
        "excitation_seed": 0,
        "imu_seed": 0,
        "t0_s": 0.0,
    }


def legacy_goal_state(route="push", goal_id=0):
    """One fixed pose and one active goal per episode, matching Push-T semantics."""
    if type(goal_id) is not int or goal_id not in range(len(FIXED_GOALS)):
        raise ValueError("goal_id must be 0 or 1")
    state = legacy_default_state(route)
    state.pop("fixed_xy_m")
    state.pop("bridge_yaw_rad")
    state.update(
        state_id=f"bridge-v2-dev-g{goal_id}-{route}",
        task={"task_type": "stack_bridge", "version": 2},
        goal_id=goal_id,
        arch_xy_m=[0.025, 0.170],
    )
    if route == "push":
        direction = yaw_rotation(target_yaw(state))[:2, 0]
        state["movable_xy_m"] = (target_xy(state) + 0.030 * direction).tolist()
    return state


def default_state(route="push", goal_id=0):
    state = legacy_goal_state(route, goal_id)
    state.update(task=dict(TASK), state_id=f"bridge-v3-dev-g{goal_id}-{route}")
    if route == "push":
        # Millimetre / centimetre recovery examples inside the measured response
        # envelope; no whole-workspace displacement is called a small correction.
        state["movable_xy_m"] = (target_xy(state) + [0.0, 0.040]).tolist()
    else:
        state["movable_xy_m"] = [-0.220, 0.185] if goal_id == 0 else [0.012, -0.242]
    return state


def geometry_version(state):
    return 3 if state["task"]["version"] >= 3 else 2


def arch_height(state):
    return ARCH_HEIGHT if geometry_version(state) == 3 else LEGACY_ARCH_HEIGHT


def arch_geom_count(state):
    return ARCH_SECTORS if geometry_version(state) == 3 else 34


def push_channel(position, target, fixed, arch, *, approach_m=0.075):
    """Straight approach/sweep; arch=None checks the base before sampling its arch."""
    p, q = np.asarray(position, float), np.asarray(target, float)
    direction = (q - p) / max(np.linalg.norm(q - p), 1e-9)
    behind = p - direction * approach_m
    samples = np.linspace(behind, q, 40)
    clear = bool(
        np.min(np.linalg.norm(samples - fixed, axis=1)) > 0.070
        and np.all(np.abs(samples) + SWEEP_RADIUS < [0.325, 0.300])
    )
    if arch is not None:
        clear &= bool(np.min(np.linalg.norm(samples - arch, axis=1)) > 0.084 + SWEEP_RADIUS)
    return behind, clear


def fixed_xy(state):
    return np.asarray(FIXED_XY_M if state["task"]["version"] >= 2 else state["fixed_xy_m"], float)


def fixed_yaw(state):
    return 0.0 if state["task"]["version"] >= 2 else state["bridge_yaw_rad"]


def target_yaw(state):
    return FIXED_GOALS[state["goal_id"]][1] if state["task"]["version"] >= 2 else state["bridge_yaw_rad"]


def target_xy(state):
    if state["task"]["version"] >= 2:
        return np.asarray(FIXED_GOALS[state["goal_id"]][0], float)
    return fixed_xy(state) + (yaw_rotation(target_yaw(state)) @ [SPAN, 0, 0])[:2]


def select_route(position, yaw, target, target_yaw, *, reachable=True, channel_clear=True, policy_version=3):
    """Use push for every feasible near cube; legacy policies also gate square yaw."""
    p, q = np.asarray(position, float), np.asarray(target, float)
    if p.shape != (2,) or q.shape != (2,) or not np.isfinite([*p, *q, yaw, target_yaw]).all():
        raise ValueError("finite 2D positions and yaw required")
    distance = float(np.linalg.norm(p - q))
    edge_clear = bool(np.all(np.maximum(np.abs(p), np.abs(q)) + HALF * np.sqrt(2) + EDGE_MARGIN < [0.325, 0.300]))
    if policy_version >= 3:
        if distance <= PUSH_DISTANCE:
            return "push" if reachable and channel_clear and edge_clear else "reject"
        return "grasp"
    push = (
        reachable
        and channel_clear
        and edge_clear
        and distance <= LEGACY_PUSH_DISTANCE
        and abs(square_yaw(yaw - target_yaw)) <= PUSH_YAW
    )
    return "push" if push else "grasp"


def validate_state(state):
    if not isinstance(state, Mapping) or not isinstance(state.get("task"), Mapping):
        raise ValueError("expected an explicit stack_bridge task")
    version = state["task"].get("version")
    if (
        type(version) is not int
        or version not in (1, 2, 3)
        or state["task"] != {"task_type": "stack_bridge", "version": version}
    ):
        raise ValueError("expected stack_bridge v1, v2 or v3")
    required = set(
        default_state() if version >= 3 else (legacy_goal_state() if version == 2 else legacy_default_state())
    )
    if not required <= set(state) or set(state) - required - {"split"}:
        raise ValueError(f"bridge state fields must match explicit version {version} schema")
    result = deepcopy(dict(state))
    if result["requested_route"] not in {"push", "grasp"}:
        raise ValueError("expected push/grasp route")
    if version >= 2 and (type(result["goal_id"]) is not int or result["goal_id"] not in range(len(FIXED_GOALS))):
        raise ValueError("goal_id must be 0 or 1")
    if not isinstance(result["state_id"], str) or not result["state_id"]:
        raise ValueError("nonempty state_id required")
    for key in ("excitation_seed", "imu_seed"):
        if type(result[key]) is not int or not 0 <= result[key] < 2**32:
            raise ValueError("32-bit unsigned seeds required")
    for key in ("movable_yaw_rad", "arch_yaw_rad", "t0_s") + (("bridge_yaw_rad",) if version == 1 else ()):
        if isinstance(result[key], bool) or not np.isfinite(float(result[key])):
            raise ValueError(f"{key} must be finite")
        result[key] = float(result[key])
    points = []
    for key, radius in (("fixed_xy_m", 0.045), ("movable_xy_m", 0.036), ("arch_xy_m", 0.084)):
        p = fixed_xy(result) if key == "fixed_xy_m" else np.asarray(result[key], float)
        if p.shape != (2,) or not np.isfinite(p).all() or np.any(np.abs(p) + radius + EDGE_MARGIN > [0.325, 0.300]):
            raise ValueError(f"{key} violates tabletop edge clearance")
        if any(np.linalg.norm(p - q) < radius + r + 0.012 for q, r in points):
            raise ValueError("initial objects overlap or lack clearance")
        points.append((p, radius))
        if key != "fixed_xy_m" or version == 1:
            result[key] = p.tolist()
    target = target_xy(result)
    if np.any(np.abs(target) + 0.036 + EDGE_MARGIN > [0.325, 0.300]):
        raise ValueError("target is outside the safe tabletop")
    route = select_route(
        result["movable_xy_m"], result["movable_yaw_rad"], target, target_yaw(result), policy_version=version
    )
    if version >= 3:
        distance = float(np.linalg.norm(np.asarray(result["movable_xy_m"]) - target))
        if route == "push":
            if (
                distance <= 1e-6
                or not push_channel(result["movable_xy_m"], target, fixed_xy(result), np.asarray(result["arch_xy_m"]))[
                    1
                ]
            ):
                raise ValueError("near push start needs adjustment and a clear approach; reject rather than grasp")
    if route != result["requested_route"]:
        raise ValueError("requested route does not match geometric distance/yaw stratum")
    return result


def load_states(payload):
    if (
        payload.get("schema_id") != SCHEMA
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] not in (1, 2, 3)
    ):
        raise ValueError("unsupported bridge schema")
    if not isinstance(payload.get("states"), list) or not payload["states"]:
        raise ValueError("nonempty bridge states required")
    states = [validate_state(s) for s in payload["states"]]
    if any(s["task"]["version"] != payload["schema_version"] for s in states):
        raise ValueError("bridge payload and task versions must match")
    if len({s["state_id"] for s in states}) != len(states):
        raise ValueError("duplicate bridge state_id")
    return {"states": states, "authority": {"kind": SCHEMA, "scoreable": False}}


def sample_state(seed, route, goal_id=None):
    """Sample a base first, then its non-obstructing arch; runtime IK can still reject.

    The grasp domain starts immediately outside the unchanged 50 mm push
    boundary. Arch rejection retries only the arch, preserving the base draw.
    """
    if route not in {"push", "grasp"}:
        raise ValueError("route must be push or grasp")
    rng = np.random.default_rng(seed)
    if goal_id is None:
        goal_id = int(rng.integers(len(FIXED_GOALS)))
    for _ in range(2000):
        s = default_state(route, goal_id)
        s.update(
            state_id=f"bridge-v3-wide2-{seed:08d}-g{goal_id}-{route}", excitation_seed=int(seed), imu_seed=int(seed)
        )
        target = target_xy(s)
        if route == "push":
            angle = float(rng.uniform(-np.pi, np.pi))
            s["movable_xy_m"] = (
                target + rng.uniform(0.002, PUSH_DISTANCE) * np.array([np.cos(angle), np.sin(angle)])
            ).tolist()
            s["movable_yaw_rad"] = float(target_yaw(s) + rng.uniform(-0.12, 0.12))
        else:
            s["movable_xy_m"] = rng.uniform(*MOVABLE_XY_BOUNDS_M).tolist()
            s["movable_yaw_rad"] = float(rng.uniform(-np.pi / 4, np.pi / 4))
        position = np.asarray(s["movable_xy_m"])
        if select_route(position, s["movable_yaw_rad"], target, target_yaw(s)) != route:
            continue
        if np.linalg.norm(position - fixed_xy(s)) < 0.045 + 0.036 + 0.012:
            continue
        if route == "push" and not push_channel(position, target, fixed_xy(s), None)[1]:
            continue
        for _ in range(2000):
            s["arch_xy_m"] = rng.uniform(*ARCH_XY_BOUNDS_M).tolist()
            s["arch_yaw_rad"] = float(rng.uniform(-0.25, 0.25))
            # Reserve the destination too: the free base moves there before
            # the arch is picked. Initial separation alone is insufficient.
            if np.linalg.norm(np.asarray(s["arch_xy_m"]) - target) < ARCH_BASE_CLEARANCE_M:
                continue
            try:
                return validate_state(s)
            except ValueError:
                pass
    raise RuntimeError("no collision-clear bridge start in 2000 proposals")


def _fmt(values):
    return " ".join(f"{float(v):.10g}" for v in values)


def _add_legacy_arch(asset, body):
    """160 x 50 x 65 mm block with a 60 mm semicylindrical through-cut.

    Both underside feet are exactly 50 x 50 mm. Separate convex columns
    approximate only the circular cut, never closing its empty volume.
    """
    names = []
    for side, x in (("left", -SPAN / 2), ("right", SPAN / 2)):
        name = f"bridge_arch_{side}_foot"
        ET.SubElement(
            body,
            "geom",
            name=name,
            type="box",
            size=_fmt(LEGACY_FOOT_HALF),
            pos=_fmt([x, 0, LEGACY_ARCH_HEIGHT / 2]),
            density=str(DENSITY),
            rgba=".65 .55 .36 1",
        )
        names.append(name)
    radius = 0.030
    angles = np.linspace(np.pi, 0, 33)
    for i, (a, b) in enumerate(zip(angles[:-1], angles[1:])):
        x0, z0 = radius * np.cos(a), radius * np.sin(a)
        x1, z1 = radius * np.cos(b), radius * np.sin(b)
        profile = [(x0, z0), (x1, z1), (x1, LEGACY_ARCH_HEIGHT), (x0, LEGACY_ARCH_HEIGHT)]
        vertices = [[x, y, z] for y in (-LEGACY_FOOT_HALF[1], LEGACY_FOOT_HALF[1]) for x, z in profile]
        name = f"bridge_arch_wedge_{i}"
        ET.SubElement(asset, "mesh", name=f"{name}_mesh", vertex=_fmt(np.array(vertices).ravel()))
        ET.SubElement(
            body, "geom", name=name, type="mesh", mesh=f"{name}_mesh", density=str(DENSITY), rgba=".65 .55 .36 1"
        )
        names.append(name)
    return names


def _add_legacy_arch_visual(asset, body):
    """Reuse plain yellow wood atlas and finish with continuous whole-block UVs."""
    from shakebench.models.objects import stack_parts as parts

    mesh = parts._Mesh()
    for geom in body.findall("geom"):
        geom.set("rgba", "0 0 0 0")
        if geom.get("type") == "box":
            centre = np.fromstring(geom.get("pos"), sep=" ")
            half = np.fromstring(geom.get("size"), sep=" ")
            x0, x1 = centre[0] - half[0], centre[0] + half[0]
            profile = np.array([[x0, 0], [x1, 0], [x1, LEGACY_ARCH_HEIGHT], [x0, LEGACY_ARCH_HEIGHT]])
            vertices = np.array([[x, y, z] for y in (-0.025, 0.025) for x, z in profile])
        else:
            item = asset.find(f"mesh[@name='{geom.get('mesh')}']")
            vertices = np.fromstring(item.get("vertex"), sep=" ").reshape(-1, 3)
        faces = [(list(range(4)), np.array([0, -1, 0.0])), (list(range(4, 8)), np.array([0, 1, 0.0]))]
        for i in range(4):
            j = (i + 1) % 4
            delta = vertices[j] - vertices[i]
            normal = np.array([delta[2], 0, -delta[0]])
            faces.append(([i, j, j + 4, i + 4], normal))
        for indices, normal in faces:
            points = vertices[indices]
            axis = int(np.argmax(np.abs(normal)))
            sign = 1 if normal[axis] > 0 else -1
            rect = parts.FACE_RECTS[(axis, sign)]
            mapped = points.copy()
            mapped[:, 0] *= 0.05 / 0.16
            mapped[:, 2] = (mapped[:, 2] / LEGACY_ARCH_HEIGHT - 0.5) * 0.05
            uv = [parts.atlas_uv("yellow", rect, point) for point in mapped]
            mesh.quad(points, [normal] * 4, uv)
    ET.SubElement(asset, "mesh", name="bridge_arch_visual_mesh", **mesh.attributes())
    parts.visual_geom(body, "bridge_arch_visual", "bridge_arch_visual_mesh", "stack_wood_yellow", [0, 0, 0])


def add_arch(asset, body, *, version=3):
    """Half-annular cylinder: R80/R30 x 50 mm, with two exact 50 x 50 mm feet."""
    if version < 3:
        return _add_legacy_arch(asset, body)
    names = []
    angles = np.linspace(np.pi, 0, ARCH_SECTORS + 1)
    for i, (a, b) in enumerate(zip(angles[:-1], angles[1:])):
        profile = [
            (radius * np.cos(angle), max(0.0, radius * np.sin(angle)))
            for radius, angle in (
                (ARCH_OUTER_RADIUS, a),
                (ARCH_OUTER_RADIUS, b),
                (ARCH_INNER_RADIUS, b),
                (ARCH_INNER_RADIUS, a),
            )
        ]
        if i == 0:
            name = "bridge_arch_left_foot"
            profile[0] = (-ARCH_OUTER_RADIUS, 0.0)
            profile[3] = (-ARCH_INNER_RADIUS, 0.0)
        elif i == ARCH_SECTORS - 1:
            name = "bridge_arch_right_foot"
            profile[1] = (ARCH_OUTER_RADIUS, 0.0)
            profile[2] = (ARCH_INNER_RADIUS, 0.0)
        else:
            name = f"bridge_arch_sector_{i}"
        vertices = [[x, y, z] for y in (-ARCH_DEPTH / 2, ARCH_DEPTH / 2) for x, z in profile]
        ET.SubElement(asset, "mesh", name=f"{name}_mesh", vertex=_fmt(np.asarray(vertices).ravel()))
        ET.SubElement(body, "geom", name=name, type="mesh", mesh=f"{name}_mesh", density=str(DENSITY), rgba="0 0 0 0")
        names.append(name)
    return names


def add_arch_visual(asset, body, *, version=3):
    """Smooth half-ring surface, without internal sector faces, in the plain yellow atlas."""
    if version < 3:
        return _add_legacy_arch_visual(asset, body)
    from shakebench.models.objects import stack_parts as parts

    mesh = parts._Mesh()
    for geom in body.findall("geom"):
        geom.set("rgba", "0 0 0 0")

    def face(points, normals, axis, sign):
        points = np.asarray(points, float)
        mapped = points.copy()
        mapped[:, 0] *= 0.05 / (2 * ARCH_OUTER_RADIUS)
        mapped[:, 2] = (mapped[:, 2] / ARCH_HEIGHT - 0.5) * 0.05
        uv = [parts.atlas_uv("yellow", parts.FACE_RECTS[(axis, sign)], p) for p in mapped]
        mesh.quad(points, normals, uv)

    angles = np.linspace(np.pi, 0, 129)

    def point(radius, angle, y):
        return [radius * np.cos(angle), y, max(0.0, radius * np.sin(angle))]

    for a, b in zip(angles[:-1], angles[1:]):
        for y, sign in ((-ARCH_DEPTH / 2, -1), (ARCH_DEPTH / 2, 1)):
            points = [
                point(radius, angle, y)
                for radius, angle in (
                    (ARCH_OUTER_RADIUS, a),
                    (ARCH_OUTER_RADIUS, b),
                    (ARCH_INNER_RADIUS, b),
                    (ARCH_INNER_RADIUS, a),
                )
            ]
            face(points, [[0, sign, 0]] * 4, 1, sign)
        for radius, sign in ((ARCH_OUTER_RADIUS, 1), (ARCH_INNER_RADIUS, -1)):
            points = [
                point(radius, angle, y)
                for angle, y in ((a, -ARCH_DEPTH / 2), (b, -ARCH_DEPTH / 2), (b, ARCH_DEPTH / 2), (a, ARCH_DEPTH / 2))
            ]
            normals = [[sign * np.cos(angle), 0, sign * np.sin(angle)] for angle in (a, b, b, a)]
            face(points, normals, 2, sign)
    for sign in (-1, 1):
        points = [
            [sign * radius, y, 0]
            for radius, y in (
                (ARCH_INNER_RADIUS, -ARCH_DEPTH / 2),
                (ARCH_OUTER_RADIUS, -ARCH_DEPTH / 2),
                (ARCH_OUTER_RADIUS, ARCH_DEPTH / 2),
                (ARCH_INNER_RADIUS, ARCH_DEPTH / 2),
            )
        ]
        face(points, [[0, 0, -1]] * 4, 2, -1)
    ET.SubElement(asset, "mesh", name="bridge_arch_visual_mesh", **mesh.attributes())
    parts.visual_geom(body, "bridge_arch_visual", "bridge_arch_visual_mesh", "stack_wood_yellow", [0, 0, 0])
