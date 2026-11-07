"""Shared frozen physics and independent requested starts; no integration on import."""

import hashlib
import json
from collections import deque
from itertools import product
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from shakebench import models
from shakebench.tasks.wine_c945_geometry import CollisionSupport

ROOT = Path(models.assets_root) / "wine_c945_v1"
CONFIG = json.loads((ROOT / "COMMON_CONFIG.json").read_text())
VERSION = CONFIG["version"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_model(variant):
    assert mujoco.__version__ == "3.9.0", "Use the tested MJB runtime"
    cfg = CONFIG["physics"]
    water = variant == "bottled_water_16"
    assert water or variant == "wine_3"
    path = ROOT / (cfg["water_model_relpath"] if water else cfg["wine"]["model_relpath"])
    want = cfg["water"]["sha256"] if water else cfg["wine"]["model_sha256"]
    assert digest(path) == want, "Frozen physics mismatch"
    m = mujoco.MjModel.from_binary_path(str(path))
    return m


def roles(m):
    b = m.body("wine_bottle_main").id
    r = m.body("wine_rack").id
    t = m.geom("table_collision").id
    explicit = set(map(int, np.r_[m.pair_geom1, m.pair_geom2]))
    active = lambda i: bool(m.geom_contype[i] or m.geom_conaffinity[i] or i in explicit)
    geoms = lambda body: [i for i in range(m.ngeom) if m.geom_bodyid[i] == body and active(i)]
    return {
        "bottle": b,
        "rack": r,
        "table_geom": t,
        "table_body": int(m.geom_bodyid[t]),
        "bottle_geoms": geoms(b),
        "rack_geoms": geoms(r),
        "robot_geoms": [
            i for i in range(m.ngeom) if active(i) and (m.geom(i).name or "").startswith(("robot0_", "gripper0_"))
        ],
    }


def collision_points(m, body, geoms):
    shape = CollisionSupport(m, body, geoms)
    result = []
    for kind, pos, rot, size, v in shape.parts:
        if v is None:
            assert kind == mujoco.mjtGeom.mjGEOM_BOX, "Unsupported analytic shape"
            v = np.array(list(product([-1.0, 1.0], repeat=3))) * size
        result.append(v @ rot.T + pos)
    return np.concatenate(result)


def make_request(state):
    m = load_model(state["variant"])
    d = mujoco.MjData(m)
    r = roles(m)
    template = np.load(ROOT / ("water_REQUEST.npz" if state["variant"] == "bottled_water_16" else "wine_REQUEST.npz"))
    fields = ["qpos", "qvel", "ctrl", "act", "mocap_pos", "mocap_quat", "qacc_warmstart"]
    for f in fields:
        getattr(d, f)[:] = template[f]
    mujoco.mj_forward(m, d)
    points = collision_points(m, r["bottle"], r["bottle_geoms"])
    tableR = d.geom_xmat[r["table_geom"]].reshape(3, 3)
    top = d.geom_xpos[r["table_geom"]] + tableR @ np.r_[0.0, 0.0, m.geom_size[r["table_geom"], 2]]
    rot = Rotation.from_quat(np.asarray(state["bottle_quat_wxyz"])[[1, 2, 3, 0]]).as_matrix()
    rootz = (
        float(state["bottle_z_table_m"])
        if "bottle_z_table_m" in state
        else -float((points @ rot.T)[:, 2].min()) + 0.001
    )
    ba = int(m.jnt_qposadr[m.body_jntadr[r["bottle"]]])
    ra = int(m.jnt_qposadr[m.body_jntadr[r["rack"]]])
    d.qpos[ba : ba + 7] = [*top + tableR @ np.r_[state["bottle_xy_m"], rootz], *state["bottle_quat_wxyz"]]
    rackrot = Rotation.from_euler("z", state["rack_yaw_deg"], degrees=True)
    d.qpos[ra : ra + 7] = [*top + tableR @ np.r_[state["rack_xy_m"], 0.0], *np.roll(rackrot.as_quat(), 1)]
    mujoco.mj_forward(m, d)
    return m, d, {f: np.array(getattr(d, f)) for f in fields}, points


def validate_initial_geometry(m, d, tolerance_m=1e-8):
    """Check the explicit requested pose without stepping, moving or replacing it.

    Contact is allowed. Signed penetration deeper than numerical tolerance is
    rejected. Exact support functions bound each whole collision envelope in
    table coordinates; initial table containment is distinct from departure.
    """
    mujoco.mj_forward(m, d)
    r = roles(m)
    g = r["table_geom"]
    table_r = d.geom_xmat[g].reshape(3, 3)
    top = d.geom_xpos[g] + table_r @ np.r_[0.0, 0.0, m.geom_size[g, 2]]
    envelopes = {}
    for name in ("bottle", "rack"):
        body = r[name]
        shape = CollisionSupport(m, body, r[name + "_geoms"])
        rotation = table_r.T @ d.xmat[body].reshape(3, 3)
        position = table_r.T @ (d.xpos[body] - top)
        lower = np.array([(position + rotation @ shape.support(rotation.T @ -a)) @ a for a in np.eye(3)])
        upper = np.array([(position + rotation @ shape.support(rotation.T @ a)) @ a for a in np.eye(3)])
        envelopes[name] = {"lower_table_m": lower.tolist(), "upper_table_m": upper.tolist()}
        if np.any(lower[:2] < -m.geom_size[g, :2] - tolerance_m) or np.any(
            upper[:2] > m.geom_size[g, :2] + tolerance_m
        ):
            raise ValueError(f"Explicit initial {name} collision envelope exceeds tabletop: {envelopes[name]}")
        if lower[2] < -tolerance_m:
            raise ValueError(f"Explicit initial {name} penetrates tabletop: {lower[2]}m")
    distance_checks = 0
    for first, second in (("bottle", "rack"), ("bottle", "robot"), ("rack", "robot")):
        for a in r[first + "_geoms"]:
            for b in r[second + "_geoms"]:
                # Compiled bounding spheres only prune disjoint pairs. The final
                # penetration decision uses native signed convex geom distance.
                if np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) > m.geom_rbound[a] + m.geom_rbound[b] + tolerance_m:
                    continue
                distance = float(mujoco.mj_geomDistance(m, d, a, b, 0.01, None))
                distance_checks += 1
                if distance < -tolerance_m:
                    raise ValueError(
                        f"Explicit initial {first}/{second} interpenetration: {m.geom(a).name}/{m.geom(b).name}, {distance}m"
                    )
    return {
        "passed": True,
        "numerical_tolerance_m": tolerance_m,
        "collision_envelopes": envelopes,
        "native_signed_distance_checks": distance_checks,
        "physics_steps": 0,
        "contact_allowed": True,
        "resampled_or_adjusted": False,
    }


TASK_VERSION = 11
STATE_SCHEMA = "shakebench.wine_c945.states"


def normalize_state(state):
    result = dict(state)
    if result.get("task") != {"task_type": "wine_rack", "version": TASK_VERSION}:
        raise ValueError("Wine C945 task version11 required")
    variant = result.get("bottle_variant", result.get("variant"))
    if variant not in ("bottled_water_16", "wine_3"):
        raise ValueError("Unknown Wine variant")
    if result.get("location") not in ("left", "right"):
        raise ValueError("Two-slot goal required")
    if not isinstance(result.get("state_id"), str) or not result["state_id"]:
        raise ValueError("state_id required")
    for key, size in [("object_xy_m", 2), ("object_quat_wxyz", 4), ("rack_xy_m", 2)]:
        array = np.asarray(result[key], float)
        if array.shape != (size,) or not np.isfinite(array).all():
            raise ValueError(key)
        result[key] = array.tolist()
    if not np.isclose(np.linalg.norm(result["object_quat_wxyz"]), 1.0, atol=1e-8):
        raise ValueError("Quaternion must be normalized wxyz")
    for key in ("object_z_table_m", "rack_yaw_rad", "t0_s"):
        if key not in result:
            result[key] = 0.0 if key != "object_z_table_m" else None
        if result[key] is None or isinstance(result[key], bool) or not np.isfinite(float(result[key])):
            raise ValueError("Explicit finite " + key + " required")
        result[key] = float(result[key])
    for key in ("excitation_seed", "imu_seed"):
        if type(result.get(key)) is not int or not 0 <= result[key] < 2**32:
            raise ValueError(key)
    result["bottle_variant"] = variant
    result["common_version"] = VERSION
    result.setdefault("origin", "explicit_requested_reset")
    return result


def request_from_state(state):
    state = normalize_state(state)
    return make_request(
        {
            "variant": state["bottle_variant"],
            "bottle_xy_m": state["object_xy_m"],
            "bottle_z_table_m": state["object_z_table_m"],
            "bottle_quat_wxyz": state["object_quat_wxyz"],
            "rack_xy_m": state["rack_xy_m"],
            "rack_yaw_deg": float(np.rad2deg(state["rack_yaw_rad"])),
        }
    )


def load_states(payload):
    if payload.get("schema_id") != STATE_SCHEMA or payload.get("schema_version") != 1:
        raise ValueError("Unsupported explicit Wine states")
    states = [normalize_state(s) for s in payload["states"]]
    if not states or len({s["state_id"] for s in states}) != len(states):
        raise ValueError("Empty/duplicate Wine states")
    return {"states": states, "authority": {"kind": STATE_SCHEMA, "scoreable": False}}


def rebase_imu_after_quiet(imu, offset):
    """Retain filter/RNG/bias/history, rebase clock and clear only unrecorded trace entries."""
    for name in ["_window", "_delivery_queue"]:
        items = getattr(imu, name)
        setattr(
            imu,
            name,
            deque([type(x)(x.acquisition_time_s - offset, x.measurement.copy()) for x in items], maxlen=items.maxlen),
        )
    x = imu._prefill_item
    imu._prefill_item = type(x)(x.acquisition_time_s - offset, x.measurement.copy())
    imu._episode_start_time_s = 0.0
    imu._last_timestamp_s = 0.0
    imu._records = []
    imu._last_sample = None
