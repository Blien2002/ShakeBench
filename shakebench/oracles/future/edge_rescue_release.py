"""Estimate an S2 ball release opportunity from the commanded deck trajectory."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from mujoco.rollout import Rollout
from numba import njit

from shakebench.environments.edge_rescue import (
    ANGULAR_SPEED_LIMIT_RAD_S,
    SPEED_LIMIT_M_S,
    TARGET_SURFACE_SLIDING_MU,
    safe_center_xy_m,
    variant_spec,
)

SAMPLE_DT = 0.005
BALL_RADIUS_M = variant_spec("tennis_ball")["size"][0]
BALL_INERTIA_FACTOR = 0.55


@njit(cache=True)
def _candidate_windows(velocity, width, step_s, torque_factor):
    """Find windows within the translation and rolling impulse budget."""
    ticks = len(velocity) - width
    blocks = np.zeros(ticks + 1, dtype=np.int64)
    for left in range(len(velocity)):
        for right in range(left + 1, min(left + width + 1, len(velocity))):
            dx, dy, dz = velocity[right] - velocity[left]
            impulse = max(0.0, 9.81 * (right - left) * step_s + dz + 2 * SPEED_LIMIT_M_S)
            budget = 2 * (SPEED_LIMIT_M_S + BALL_INERTIA_FACTOR * BALL_RADIUS_M) + torque_factor * impulse
            if dx * dx + dy * dy > budget * budget:
                first, last = max(0, right - width), min(left, ticks - 1)
                if first <= last:
                    blocks[first] += 1
                    blocks[last + 1] -= 1
                break
    return np.flatnonzero(np.cumsum(blocks[:-1]) == 0)


@njit(cache=True)
def _rolling_guesses(acceleration, starts, velocities, slide, roll, span):
    guesses = np.empty((len(starts), 4))
    for row, start in enumerate(starts):
        guesses[row] = np.array([start, 0.0, 0.0, np.inf])
        for velocity in velocities:
            linear = velocity.copy()
            rolling = velocity.copy()
            peak = np.linalg.norm(linear) / BALL_RADIUS_M
            for tick in range(start, start + span):
                deck = acceleration[tick]
                load = max(0.0, 9.81 + deck[2])
                stop = roll * load / (BALL_INERTIA_FACTOR * BALL_RADIUS_M)
                brake = rolling * min(1 / SAMPLE_DT, stop / max(np.linalg.norm(rolling), 1e-10))
                force = (deck[:2] - brake - (linear - rolling) / SAMPLE_DT) / (1 + 1 / BALL_INERTIA_FACTOR)
                force *= min(1.0, slide * load / max(1e-10, np.linalg.norm(force)))
                linear += SAMPLE_DT * (force - deck[:2])
                rolling -= SAMPLE_DT * (force / BALL_INERTIA_FACTOR + brake)
                ratio = max(np.linalg.norm(linear) / SPEED_LIMIT_M_S, np.linalg.norm(rolling) / BALL_RADIUS_M)
                peak = max(peak, ratio if load else 5.0)
            if peak < guesses[row, 3]:
                guesses[row] = np.array([start, velocity[0], velocity[1], peak])
    return guesses[np.argsort(guesses[:, 3])[:5]]


def _rollout_model(env):
    """Copy only the moving support and ball into the release-opportunity rollout."""
    root = ET.fromstring(env.sim.model.get_xml())
    config = env.deck_driver.config
    world = root.find("worldbody")
    for item in list(world):
        if item.tag != "body" or item.get("name") not in {
            config.driver_body_name,
            config.deck_body_name,
            "edge_rescue_object",
        }:
            world.remove(item)
    deck = world.find(f"body[@name='{config.deck_body_name}']")
    for item in list(deck):
        if item.tag == "body" and item.get("name") != env.worktable_body_name:
            deck.remove(item)
    contacts = root.find("contact")
    for pair in list(contacts):
        if pair.get("geom1") not in env.table_surfaces and pair.get("geom2") not in env.table_surfaces:
            contacts.remove(pair)
    for tag in ("actuator", "sensor"):
        child = root.find(tag)
        if child is not None:
            root.remove(child)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def _longest_runs(ready):
    edges = np.diff(np.pad(ready, ((0, 0), (1, 1))), axis=1)
    switches = (np.flatnonzero(row) for row in edges)
    return np.array([max(ticks[1::2] - ticks[::2], default=0) for ticks in switches])


def _refine_release(env, guesses, earliest_s, end_s):
    model = _rollout_model(env)
    data = mujoco.MjData(model)
    config = env.deck_driver.config
    deck, ball = model.joint(config.deck_freejoint_name), model.joint("edge_rescue_free")
    dp, bp = 1 + deck.qposadr[0], 1 + ball.qposadr[0]
    dv, bv = 1 + model.nq + deck.dofadr[0], 1 + model.nq + ball.dofadr[0]
    table_height = env.arena.table_half_size[2] + model.body(env.worktable_body_name).pos[2]
    ball_offset = np.r_[safe_center_xy_m(env.task_state), table_height + BALL_RADIUS_M]
    data.qpos[bp - 1 + 2] = -10
    dt = float(model.opt.timestep)
    hold_s = env.success_criteria["hold_duration_s"]
    span = round((hold_s + 0.05) / dt)
    start_times = guesses[:, 0, None] * SAMPLE_DT + np.arange(-0.04, 0.045, SAMPLE_DT)
    starts = np.unique(np.round(start_times / dt).astype(int))
    starts = starts[(starts * dt >= earliest_s) & ((starts + span) * dt <= end_s)]
    if not len(starts):
        return None
    clock = np.arange(starts[-1] + span + 1) * dt
    program = env.deck_driver.trajectory
    positions = np.vstack(
        [program.evaluate(chunk).q[:, :3] for chunk in np.array_split(clock, len(clock) // 12000 + 1)]
    )
    commands = np.column_stack([positions + config.deck_pos_m, np.broadcast_to([1.0, 0.0, 0.0, 0.0], (len(clock), 4))])
    physics = mujoco.mjtState.mjSTATE_FULLPHYSICS
    mocap = mujoco.mjtState.mjSTATE_MOCAP_POS | mujoco.mjtState.mjSTATE_MOCAP_QUAT
    initial = np.empty(mujoco.mj_stateSize(model, physics))
    mujoco.mj_getState(model, data, initial, physics)
    grid = np.arange(-0.024, 0.025, 0.006)
    velocities = guesses[0, 1:3] + np.array([(x, y) for x in grid for y in grid])
    velocities = velocities[np.linalg.norm(velocities, axis=1) < BALL_RADIUS_M]
    spins = velocities[:, ::-1] * [-1, 1] / BALL_RADIUS_M

    best, best_steps = None, 0
    with Rollout() as rollout:
        history, _ = rollout.rollout(model, data, initial, commands[: starts[-1]], control_spec=mocap)
        for tick in starts:
            start = history[0, tick - 1]
            states = np.tile(start, (len(velocities), 1))
            states[:, bp : bp + 3] = start[dp : dp + 3] + ball_offset
            states[:, bp + 3 : bp + 7] = [1, 0, 0, 0]
            states[:, bv : bv + 6] = start[dv : dv + 6]
            states[:, bv : bv + 2] += velocities
            states[:, bv + 3 : bv + 5] += spins
            result, _ = rollout.rollout(model, data, states, commands[tick : tick + span], control_spec=mocap)
            relative = result[:, :, bv : bv + 6] - result[:, :, dv : dv + 6]
            clearance = result[:, :, bp + 2] - result[:, :, dp + 2] - ball_offset[2]
            ready = (
                (np.linalg.norm(relative[:, :, :3], axis=2) <= SPEED_LIMIT_M_S)
                & (np.linalg.norm(relative[:, :, 3:], axis=2) <= ANGULAR_SPEED_LIMIT_RAD_S)
                & (clearance <= 0.001)
            )
            durations = _longest_runs(ready)
            index = np.argmax(durations)
            if durations[index] > best_steps:
                best, best_steps = (tick * dt, velocities[index]), durations[index]
            if best_steps == span:
                break
    if best_steps * dt >= hold_s and np.linalg.norm(best[1]) > 1e-6:
        return best
    return None


def s2_ball_release_opportunity(env, earliest_s, end_s):
    """Return the target time and rolling velocity for a prospective supported release."""
    clock = np.arange(0, end_s, SAMPLE_DT)
    hold_s = env.success_criteria["hold_duration_s"]
    span = round(hold_s / SAMPLE_DT)
    if len(clock) <= span or earliest_s + hold_s + 0.05 > end_s:
        return None
    program, state = env.deck_driver.trajectory, env.task_state
    torque = np.sqrt(2) * state["rolling_friction_m"] / (BALL_RADIUS_M - 0.002)
    fine_width = span - 2
    # A fine window can start between coarse samples.
    coarse_stride = 4
    coarse_width = (fine_width - (coarse_stride - 1)) // coarse_stride
    coarse = program.evaluate(clock[::coarse_stride]).qdot[:, :3].copy()
    if not len(_candidate_windows(coarse, coarse_width, coarse_stride * SAMPLE_DT, torque)):
        return None
    sample = program.evaluate(clock)
    starts = _candidate_windows(sample.qdot[:, :3].copy(), fine_width, SAMPLE_DT, torque)
    starts = starts[(starts * SAMPLE_DT >= earliest_s) & (starts + span < len(clock))]
    if not len(starts):
        return None
    speeds = np.linspace(-0.032, 0.032, 11)
    velocities = np.array([(x, y) for x in speeds for y in speeds if np.hypot(x, y) < BALL_RADIUS_M])
    guesses = _rolling_guesses(
        sample.qdd[:, :3].copy(),
        starts[::2],
        velocities,
        TARGET_SURFACE_SLIDING_MU,
        state["rolling_friction_m"],
        span,
    )
    return _refine_release(env, guesses, earliest_s, end_s)
