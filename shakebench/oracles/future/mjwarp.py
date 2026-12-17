"""Shared MJWarp passive replay and native contact buffers for PickPlace and PushT."""

import copy
import dataclasses
import hashlib

import numpy as np
import warp as wp

from shakebench.controllers.osc_warp import PandaOSC, set_goals
from shakebench.oracles.future.passive import CONTACT_TOLERANCE_M, PassiveForecast
from shakebench.oracles.future.replay import common_replay_prefix
from shakebench.utils.data.mjwarp import MJWarpBatch, RuntimeBuffers
from shakebench.utils.data.sampling import DeviceSampler

# Oracle parameters (SI units unless the name specifies otherwise).
NO_CONTACT_TICK = -1_000_000_000
INFLUENCE_CLEARANCE_M = 0.002
DEFAULT_FORECAST_HORIZON_S = 0.5
MIN_FORECAST_HORIZON_S = 0.05
MAX_FORECAST_HORIZON_S = 2.0
NORM_EPS = 1e-9
CAPTURE_CUDA_GRAPH = True
DEFAULT_DEVICE = "cuda:0"


@wp.kernel
def audit_influence(
    nacon: wp.array[int],
    world: wp.array[int],
    geoms: wp.array[wp.vec2i],
    dist: wp.array[float],
    robot: wp.array[int],
    dynamic: wp.array[int],
    tick: wp.array[int],
    contact: wp.array[int],
    near: wp.array[int],
):
    i = wp.tid()
    if i < wp.min(nacon[0], geoms.shape[0]) and world[i] == 0:
        a, b = geoms[i][0], geoms[i][1]
        if a >= 0 and b >= 0:
            relevant = (robot[a] != 0 and dynamic[b] != 0) or (robot[b] != 0 and dynamic[a] != 0)
            if relevant and dist[i] <= INFLUENCE_CLEARANCE_M:
                wp.atomic_max(near, 0, tick[0])
                if dist[i] <= CONTACT_TOLERANCE_M:
                    wp.atomic_max(contact, 0, tick[0])


def _normalized_gripper_targets(positions, ranges):
    """Invert actuator ctrl scaling, including the second finger's negative range."""
    return np.clip(2 * (positions - ranges[:, 0]) / (ranges[:, 1] - ranges[:, 0]) - 1, -1, 1)


def _clone_device(value, memo=None):
    """Copy every native device field, including solver/contact workspace."""
    memo = {} if memo is None else memo
    if id(value) in memo:
        return memo[id(value)]
    if isinstance(value, wp.array):
        result = wp.clone(value)
    elif dataclasses.is_dataclass(value):
        result = copy.copy(value)
        memo[id(value)] = result
        for field in dataclasses.fields(value):
            setattr(result, field.name, _clone_device(getattr(value, field.name), memo))
    elif isinstance(value, list):
        result = [_clone_device(x, memo) for x in value]
    elif isinstance(value, tuple):
        result = tuple(_clone_device(x, memo) for x in value)
    elif isinstance(value, dict):
        result = {k: _clone_device(v, memo) for k, v in value.items()}
    else:
        result = copy.deepcopy(value)
    memo[id(value)] = result
    return result


def _copy_device(target, source):
    if isinstance(source, wp.array):
        if target.shape != source.shape or target.dtype != source.dtype:
            raise ValueError("device snapshot layout changed")
        if source.size:
            wp.copy(target, source)
    elif dataclasses.is_dataclass(source):
        for field in dataclasses.fields(source):
            a, b = getattr(target, field.name), getattr(source, field.name)
            if isinstance(b, (wp.array, tuple, list, dict)) or dataclasses.is_dataclass(b):
                _copy_device(a, b)
            else:
                setattr(target, field.name, copy.deepcopy(b))
    elif isinstance(source, (tuple, list)):
        if len(target) != len(source):
            raise ValueError("device sequence layout changed")
        for a, b in zip(target, source):
            _copy_device(a, b)
    elif isinstance(source, dict):
        if target.keys() != source.keys():
            raise ValueError("device mapping layout changed")
        for key in source:
            _copy_device(target[key], source[key])


def _clone_struct(value, factory):
    result = factory()
    for key, item in vars(value).items():
        if key != "_ctype":
            setattr(result, key, _clone_device(item))
    return result


def device_fingerprint(batch):
    digest = hashlib.sha256()
    fields = (
        "time",
        "qpos",
        "qvel",
        "act",
        "history",
        "qacc_warmstart",
        "ctrl",
        "qfrc_applied",
        "xfrc_applied",
        "eq_active",
        "mocap_pos",
        "mocap_quat",
    )
    for name in fields:
        digest.update(getattr(batch.data, name).numpy().tobytes())
    for state in (batch.c, batch.e):
        for value in vars(state).values():
            if isinstance(value, wp.array):
                digest.update(value.numpy().tobytes())
    if batch.spec.components:
        digest.update(batch.sampler.buffers.component_state.numpy().tobytes())
        digest.update(batch.model.qpos_spring.numpy().tobytes())
    digest.update(batch.tick.numpy().tobytes())
    return digest.hexdigest()


def passive_inputs_fingerprint(batch):
    """Detect force/constraint/physics edits that pose matching alone cannot catch."""
    digest = hashlib.sha256()
    for name in (
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "geom_size",
        "geom_pos",
        "geom_quat",
        "geom_friction",
        "geom_solref",
        "geom_solimp",
        "pair_friction",
        "pair_solref",
        "pair_solimp",
        "qpos_spring",
        "dof_damping",
        "dof_armature",
        "jnt_stiffness",
        "eq_data",
    ):
        value = getattr(batch.model, name, None)
        if isinstance(value, wp.array):
            digest.update(value.numpy().tobytes())
    for name in ("qfrc_applied", "xfrc_applied", "eq_active"):
        digest.update(getattr(batch.data, name).numpy().tobytes())
    return digest.hexdigest()


class FutureMJWarpBatch(MJWarpBatch):
    """One native world with contact latches inside the captured physics graph."""

    def __init__(self, env, program, *, device=DEFAULT_DEVICE, capture=CAPTURE_CUDA_GRAPH, binding=None):
        if binding is None:
            from shakebench.oracles.future.pick_place_future_oracle import PickPlaceBinding

            binding = PickPlaceBinding(env)
        wp.init()
        if not wp.get_device(device).is_cuda:
            raise RuntimeError("future MJWarp expert requires a real CUDA device")
        with wp.ScopedDevice(device):
            self.robot_mask = wp.array(binding.robot_geoms.astype(np.int32), dtype=int)
            self.dynamic_mask = wp.array(binding.dynamic_geoms.astype(np.int32), dtype=int)
            self.last_contact_tick = wp.full(1, NO_CONTACT_TICK, dtype=int)
            self.last_near_tick = wp.full(1, NO_CONTACT_TICK, dtype=int)
        self.passive_hold = False
        super().__init__([env], [program], device=device, capture=capture)

    def reset(self):
        self.last_contact_tick.fill_(NO_CONTACT_TICK)
        self.last_near_tick.fill_(NO_CONTACT_TICK)
        return super().reset()

    def _after_contacts(self):
        d = self.data
        super()._launch(
            audit_influence,
            [
                d.nacon,
                d.contact.worldid,
                d.contact.geom,
                d.contact.dist,
                self.robot_mask,
                self.dynamic_mask,
                self.tick,
                self.last_contact_tick,
                self.last_near_tick,
            ],
            d.naconmax,
        )

    def finish_interval(self, start_tick, executed):
        observations, metrics = super().finish_interval(start_tick, executed)
        observer = getattr(self, "interval_observer", None)
        if observer is not None and not metrics["invalid"][0]:
            observer()
        return observations, metrics

    def fork_passive(self):
        """Clone the effective device model/data, never re-upload the CPU contact model."""
        with wp.ScopedDevice(self.device):
            shadow = copy.copy(self)
            shadow.model = _clone_device(self.model)
            shadow.data = _clone_device(self.data)
            shadow.k = shadow._kinematics()
            shadow.c = _clone_struct(self.c, PandaOSC)
            shadow.e = _clone_struct(self.e, RuntimeBuffers)
            shadow.sampler = DeviceSampler(shadow, self.sampler.buffers.contacts.shape[2])
            shadow.robot_object_violation = wp.clone(self.robot_object_violation)
            shadow.control_mode = "hold"
            shadow._hold_initialized = True
            shadow.tick = wp.clone(self.tick)
            shadow.poses = wp.clone(self.poses)
            shadow.last_contact_tick = wp.clone(self.last_contact_tick)
            shadow.last_near_tick = wp.clone(self.last_near_tick)
            shadow.programs = copy.deepcopy(self.programs)
            shadow.graph = None
            shadow.passive_hold = True
            # envs are read only static metadata. Never call shadow.step/reset/sync_metrics.
            shadow.restore_passive(self)
            shadow._upload_poses()
            with wp.ScopedCapture(device=self.device) as captured:
                shadow._block()
            shadow.graph = captured.graph
            shadow.restore_passive(self)
            return shadow

    def restore_passive(self, source):
        with wp.ScopedDevice(self.device):
            _copy_device(self.model, source.model)
            _copy_device(self.data, source.data)
            for key, value in vars(source.c).items():
                if isinstance(value, wp.array):
                    _copy_device(getattr(self.c, key), value)
            for key, value in vars(source.e).items():
                if isinstance(value, wp.array):
                    _copy_device(getattr(self.e, key), value)
            wp.copy(self.sampler.buffers.component_state, source.sampler.buffers.component_state)
            self._hold_initialized = True
            wp.copy(self.tick, source.tick)
            self.policy_step = source.policy_step
            self.last_contact_tick.fill_(NO_CONTACT_TICK)
            self.last_near_tick.fill_(NO_CONTACT_TICK)
            self.c.actions.zero_()
            # Exactly once: set the measured hold goal, preserving the source gripper target.
            MJWarpBatch._launch(self, set_goals, [self.k, self.c, self.tick, self.steps])
            if self.policy_step == 0:
                env, m = self.envs[0], self.raw_model
                ids = env.robots[0]._ref_gripper_joint_pos_indexes["right"]
                aids = env.robots[0]._ref_actuators_indexes_dict["right_gripper"]
                ranges = m.actuator_ctrlrange[aids]
                fingers = source.data.qpos.numpy()[0, ids]
                norm = _normalized_gripper_targets(fingers, ranges)
                wp.copy(self.c.gripper, self._array(norm[None]))


def _all_array_fingerprint(batch):
    digest = hashlib.sha256()

    def visit(value):
        if isinstance(value, wp.array):
            digest.update(str((value.dtype, value.shape, value.strides)).encode())
            digest.update(value.numpy().tobytes())
        elif dataclasses.is_dataclass(value):
            for field in dataclasses.fields(value):
                visit(getattr(value, field.name))
        elif isinstance(value, dict):
            for key in sorted(value):
                visit(value[key])
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    for name in ["model", "data", "tick", "poses", "last_contact_tick", "last_near_tick"]:
        visit(getattr(batch, name))
    for state in [batch.c, batch.e, batch.sampler.buffers]:
        visit(vars(state))
    digest.update(str((batch.policy_step, batch.passive_hold, batch.control_mode, batch._hold_initialized)).encode())
    return digest.hexdigest()


class _OriginalBufferCheckpoint:
    def __init__(self, batch):
        self.items = {
            name: _clone_device(getattr(batch, name))
            for name in ["model", "data", "tick", "poses", "last_contact_tick", "last_near_tick"]
        }
        self.structs = {
            name: {
                key: wp.clone(value) for key, value in vars(getattr(batch, name)).items() if isinstance(value, wp.array)
            }
            for name in ["c", "e"]
        }
        self.sampler_arrays = {
            key: wp.clone(value) for key, value in vars(batch.sampler.buffers).items() if isinstance(value, wp.array)
        }
        self.robot_object_violation = wp.clone(batch.robot_object_violation)
        self.control_mode = batch.control_mode
        self.hold_initialized = batch._hold_initialized
        self.policy_step = batch.policy_step
        self.passive_hold = batch.passive_hold
        self.programs = batch.programs

    def restore(self, batch):
        for name, value in self.items.items():
            _copy_device(getattr(batch, name), value)
        for name, values in self.structs.items():
            for key, value in values.items():
                wp.copy(getattr(getattr(batch, name), key), value)
        for key, value in self.sampler_arrays.items():
            wp.copy(getattr(batch.sampler.buffers, key), value)
        wp.copy(batch.robot_object_violation, self.robot_object_violation)
        batch.control_mode = self.control_mode
        batch._hold_initialized = self.hold_initialized
        batch.policy_step = self.policy_step
        batch.passive_hold = self.passive_hold
        batch.programs = self.programs


def _forecast_on_original_buffers(self, *, epoch=0):
    if not self.permission():
        raise RuntimeError("future access forbidden during continuous contact or release")
    batch = self.batch
    before = device_fingerprint(batch)
    full_before = _all_array_fingerprint(batch)
    with wp.ScopedDevice(batch.device):
        checkpoint = _OriginalBufferCheckpoint(batch)
        self.inputs_hash = passive_inputs_fingerprint(batch)

        def prepare():
            checkpoint.restore(batch)
            batch.passive_hold = True
            batch.control_mode = "hold"
            batch._hold_initialized = True
            batch.programs = copy.deepcopy(checkpoint.programs)
            batch.last_contact_tick.fill_(NO_CONTACT_TICK)
            batch.last_near_tick.fill_(NO_CONTACT_TICK)
            batch.c.actions.zero_()
            MJWarpBatch._launch(batch, set_goals, [batch.k, batch.c, batch.tick, batch.steps])
            if batch.policy_step == 0:
                env = batch.envs[0]
                ids = env.robots[0]._ref_gripper_joint_pos_indexes["right"]
                aids = env.robots[0]._ref_actuators_indexes_dict["right_gripper"]
                targets = _normalized_gripper_targets(
                    batch.data.qpos.numpy()[0, ids], batch.raw_model.actuator_ctrlrange[aids]
                )
                wp.copy(batch.c.gripper, batch._array(targets[None]))

        def replay(max_samples):
            prepare()
            times, positions, rotations, qpos, qvel = [], [], [], [], []

            def sample():
                times.append(float(batch.data.time.numpy()[0]))
                positions.append(batch.data.xpos.numpy()[0, self.binding.body_ids].copy())
                rotations.append(batch.data.xmat.numpy()[0, self.binding.body_ids].copy())
                qpos.append(batch.data.qpos.numpy()[0].astype(float))
                qvel.append(batch.data.qvel.numpy()[0].astype(float))

            sample()
            reason = "horizon"
            for sample_index in range(max_samples):
                if sample_index % self.subdivisions == 0:
                    batch._upload_poses()
                influenced = False
                for _ in range(batch.steps // (batch.imu_stride * self.subdivisions)):
                    wp.capture_launch(self._original_passive_graph)
                    if batch.e.invalid.numpy()[0]:
                        raise RuntimeError("invalid/overflow in original-buffer passive replay")
                    if batch.last_contact_tick.numpy()[0] >= 0:
                        influenced = True
                        break
                if influenced:
                    reason = "robot_influence"
                    break
                if (sample_index + 1) % self.subdivisions == 0:
                    batch.policy_step += 1
                sample()
                if self.arrival_ready is not None and self.arrival_ready(times[-1], positions[-1], rotations[-1]):
                    reason = "first_reachable_arrival"
                    break
            arrays = [np.asarray(value) for value in [times, positions, rotations, qpos, qvel]]
            if not all(np.isfinite(value).all() for value in arrays):
                raise RuntimeError("nonfinite original-buffer passive replay")
            for value in arrays:
                value.setflags(write=False)
            return PassiveForecast(*arrays, before, epoch, reason)

        try:
            if not hasattr(self, "_original_passive_graph"):
                prepare()
                batch._upload_poses()
                capture = batch
                if self.replay_masks is not None:
                    # Capture the same device buffers with a different actor/support boundary.
                    capture = copy.copy(batch)
                    capture.robot_mask, capture.dynamic_mask = self.replay_masks
                with wp.ScopedCapture(device=batch.device) as captured:
                    capture._block()
                self._original_passive_graph = captured.graph
            first = replay(self.max_steps * self.subdivisions)
            second = replay(len(first.times) - 1)
            accepted = self.restrict_to_prefix(first, second)
            self.calls += 1
            return accepted
        finally:
            checkpoint.restore(batch)
            if device_fingerprint(batch) != before or _all_array_fingerprint(batch) != full_before:
                raise RuntimeError("original-buffer passive replay failed complete device rollback")


class MJWarpForecaster:
    def __init__(
        self,
        batch,
        binding,
        horizon_s=DEFAULT_FORECAST_HORIZON_S,
        *,
        subdivisions=1,
        max_horizon_s=MAX_FORECAST_HORIZON_S,
        use_binding_masks=False,
    ):
        if batch.nworld != 1 or not batch.device.is_cuda:
            raise ValueError("only one native CUDA world is supported")
        if not np.isfinite(horizon_s) or not MIN_FORECAST_HORIZON_S <= horizon_s <= max_horizon_s:
            raise ValueError(f"forecast horizon must be in [0.05, {max_horizon_s}] seconds")
        if subdivisions < 1 or batch.steps % (batch.imu_stride * subdivisions):
            raise ValueError("forecast subdivisions must split complete device blocks")
        self.subdivisions = subdivisions
        self.batch, self.binding, self.horizon_s = batch, binding, horizon_s
        self.replay_masks = None
        if use_binding_masks:
            self.replay_masks = tuple(batch._array(mask, int) for mask in (binding.robot_geoms, binding.dynamic_geoms))
        self.calls = 0
        self.max_steps = max(1, int(np.ceil(horizon_s * batch.envs[0].control_freq - NORM_EPS)))
        self.last_rejected_error_m = 0.0
        self.inputs_hash = None
        self.permission = lambda: True
        self.arrival_ready = None

    def restrict_to_prefix(self, first, second):
        accepted = common_replay_prefix(first, second)
        self.last_rejected_error_m = max(self.last_rejected_error_m, accepted.rejected_replay_position_error_m)
        return accepted

    def forecast(self, *, epoch=0):
        return _forecast_on_original_buffers(self, epoch=epoch)


@wp.kernel
def record_control_contacts(
    nacon: wp.array[int],
    geom: wp.array[wp.vec2i],
    dist: wp.array[float],
    robot_labels: wp.array[int],
    scene_labels: wp.array[int],
    tick: wp.array[int],
    history: wp.array[int],
):
    """Combine contacts before and after integration, including transients between actions."""
    i = wp.tid()
    if i < wp.min(nacon[0], geom.shape[0]) and dist[i] <= INFLUENCE_CLEARANCE_M:
        a, b = geom[i][0], geom[i][1]
        if a >= 0 and b >= 0:
            bits = (robot_labels[a] & scene_labels[b]) | (robot_labels[b] & scene_labels[a])
            if bits != 0:
                # Bit 0 marks clearance, bit 1 contact, higher bits identify task pairs.
                flags = 1
                if dist[i] <= CONTACT_TOLERANCE_M:
                    flags = flags | bits
                wp.atomic_or(history, tick[0] % history.shape[0], flags)


class ContactHistoryBatch(FutureMJWarpBatch):
    """A single CUDA world retaining task contact evidence for every real substep."""

    def __init__(self, env, program, *, device, binding, labels):
        with wp.ScopedDevice(device):
            self.robot_labels, self.scene_labels = (wp.array(values, dtype=int) for values in labels)
            self.control_contacts = wp.zeros(env._control_steps, dtype=int)
        super().__init__(env, program, device=device, binding=binding)

    def _after_contacts(self):
        super()._after_contacts()
        if not self.passive_hold:
            self._launch(
                record_control_contacts,
                [
                    self.data.nacon,
                    self.data.contact.geom,
                    self.data.contact.dist,
                    self.robot_labels,
                    self.scene_labels,
                    self.tick,
                    self.control_contacts,
                ],
                self.data.naconmax,
            )

    def step(self, actions):
        self.control_contacts.zero_()
        return super().step(actions)

    def finish_interval(self, start_tick, executed):
        self.contact_history = self.control_contacts.numpy()
        return super().finish_interval(start_tick, executed)


def make_future_batch(task, env, program, device):
    """Bind the live contact audit to the geometry used by each task's forecast gate."""
    from shakebench.oracles.future.passive import PassiveBinding

    if task == "pick_place":
        return FutureMJWarpBatch(env, program, device=device)
    if task == "stack_bridge":
        from shakebench.oracles.future.bridge_future_oracle import BridgeBinding

        binding = BridgeBinding(env)
    elif task == "push_t":
        from shakebench.oracles.future.push_t_future_oracle import PushTBinding

        binding = PushTBinding(env)
    else:
        binding = PassiveBinding(env)

    # A shared bit identifies a robot/scene contact pair independent of geom order.
    robot_labels = binding.robot_geoms.astype(np.int32) * 2
    scene_labels = binding.dynamic_geoms.astype(np.int32) * 2
    model = env.sim.model._model
    if task == "push_t":
        robot_labels[list(binding.pusher_geoms)] |= 4
        scene_labels[list(binding.tee_geoms)] |= 4
    elif task == "stack_bridge":
        robot_labels[binding.pusher_geoms] |= 4
        scene_labels[binding.movable_geoms] |= 4
        robot_labels[binding.robot_geoms] |= 8
        scene_labels[binding.other_scene_geoms] |= 8
    elif task == "edge_rescue":
        robot_labels[list(env.robot_geom_ids)] |= 4
        scene_labels[list(env.object_geom_ids)] |= 4
    elif task == "wine_rack":
        from shakebench.oracles.future.wine_rack_future_oracle import rack_binding

        rack = rack_binding(env)
        robot_labels[rack.robot_geoms] |= 4
        scene_labels[rack.dynamic_geoms] |= 4
    elif task == "stack_blocks":
        names = env.robots[0].gripper["right"].important_geoms
        fingers = [model.geom(n).id for side in ("left_finger", "right_finger") for n in names[side]]
        for i, name in enumerate(env.get_policy_task_context()["order"]):
            bit = 4 << i
            robot_labels[fingers] |= bit
            scene_labels[list(env.block_geom_ids[name])] |= bit
    elif task in ("upright", "cup_trap"):
        from shakebench.oracles.ordinary.grasp import finger_geom_groups

        robot_labels[binding.robot_geoms] |= 16
        object_geoms = env.cup_geom_ids if task == "cup_trap" else env.object_geom_ids
        scene_labels[list(object_geoms)] |= 4 | 8 | 16
        for index, fingers in enumerate(finger_geom_groups(model)):
            robot_labels[list(fingers)] |= 4 << index
    elif task not in ("panel_operation", "rail_return", "ring_on_peg", "peg_pull", "peg_push"):
        raise ValueError(f"no CUDA future batch for {task}")
    return ContactHistoryBatch(env, program, device=device, binding=binding, labels=(robot_labels, scene_labels))
