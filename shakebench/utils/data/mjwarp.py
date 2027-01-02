"""Device-resident ShakeBench substeps; CPU oracle and canonical IMU delivery.

This is a collection backend, not a scoreable replacement for classic MuJoCo.
Requires the versions in requirements-gpu.txt. Private MJWarp kernel helpers are
intentionally version-pinned rather than reimplementing contact force decoding.
"""

import copy
import hashlib

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5
from scipy.spatial.transform import Rotation

from shakebench.controllers.osc_warp import Kinematics, PandaOSC, control, point_acceleration, set_goals
from shakebench.environments.registry import require_active_task, task_type
from shakebench.utils.core.rotations import wxyz_to_matrix
from shakebench.utils.data.sampling import DeviceSampler
from shakebench.utils.simulation.geometry import GEOMETRY_PROFILES
from shakebench.utils.simulation.sampling import contact_calibration

wp.set_module_options({"enable_backward": False})


class CapacityOverflow(RuntimeError):
    """Stop a run if the solver or a sample buffer cannot hold the whole interval."""


@wp.struct
class RuntimeBuffers:
    table_body: int
    object_geoms: wp.array[int]
    support_geoms: wp.array[int]
    finger_mask: wp.array[int]
    aggregate: wp.array2d[float]  # penetration, support force, support contact, finger contact
    invalid: wp.array[int]
    overflow: wp.array2d[int]
    imu: wp.array3d[float]
    imu_body: int
    imu_position: wp.vec3
    imu_rotation: wp.mat33


@wp.kernel
def write_mocap(
    poses: wp.array3d[float],
    pos: wp.array2d[wp.vec3],
    quat: wp.array2d[wp.quat],
    times: wp.array[float],
    tick: wp.array[int],
    mocap_id: int,
    steps: int,
    right: int,
    dt: float,
):
    w = wp.tid()
    t = tick[0] % steps + right
    pos[w, mocap_id] = wp.vec3(poses[w, t, 0], poses[w, t, 1], poses[w, t, 2])
    # MJWarp stores wxyz even though the Warp quaternion type normally uses xyzw.
    quat[w, mocap_id] = wp.quat(poses[w, t, 3], poses[w, t, 4], poses[w, t, 5], poses[w, t, 6])
    times[w] = float(wp.float64(tick[0] + right) * wp.float64(dt))


@wp.kernel
def clear_contacts(
    e: RuntimeBuffers, nacon: wp.array[int], ncollision: wp.array[int], nefc: wp.array[int], capacity: int, njmax: int
):
    w = wp.tid()
    for j in range(4):
        e.aggregate[w, j] = 0.0
    if nacon[0] > capacity or ncollision[0] > capacity or nefc[w] > njmax:
        e.overflow[w, 0] = wp.max(e.overflow[w, 0], nacon[0])
        e.overflow[w, 1] = wp.max(e.overflow[w, 1], ncollision[0])
        e.overflow[w, 2] = wp.max(e.overflow[w, 2], nefc[w])
        e.invalid[w] = 1


@wp.kernel
def reduce_contacts(
    k: Kinematics,
    e: RuntimeBuffers,
    cone: int,
    nacon: wp.array[int],
    world: wp.array[int],
    geoms: wp.array[wp.vec2i],
    dist: wp.array[float],
    frame: wp.array[wp.mat33],
    friction: wp.array[vec5],
    dim: wp.array[int],
    address: wp.array2d[int],
    force: wp.array2d[float],
    njmax: int,
):
    i = wp.tid()
    if i >= nacon[0]:
        return
    w = world[i]
    if w < 0 or w >= e.aggregate.shape[0]:
        return
    g = geoms[i]
    if g[0] < 0 or g[1] < 0:
        return
    first = e.object_geoms[g[0]] != 0
    second = e.object_geoms[g[1]] != 0
    if first == second:
        return
    other = g[0]
    sign = float(1.0)
    if first:
        other = g[1]
        sign = -1.0
    wp.atomic_max(e.aggregate, w, 0, wp.max(0.0, -dist[i]))
    if e.finger_mask[other] != 0:
        wp.atomic_max(e.aggregate, w, 3, 1.0)
    if e.support_geoms[other] != 0:
        wp.atomic_max(e.aggregate, w, 2, 1.0)
        f = contact_force_fn(cone, frame, friction, dim, address, force, njmax, nacon, w, i, True)
        f_table = wp.transpose(k.xmat[w, e.table_body]) @ (sign * wp.spatial_top(f))
        wp.atomic_add(e.aggregate, w, 1, wp.max(0.0, f_table[2]))


@wp.kernel
def sample_imu(k: Kinematics, e: RuntimeBuffers, tick: wp.array[int], stride: int, steps: int):
    w = wp.tid()
    if (tick[0] + 1) % stride != 0:
        return
    body = e.imu_body
    point = k.xpos[w, body] + k.xmat[w, body] @ e.imu_position
    sensor_from_world = wp.transpose(k.xmat[w, body] @ e.imu_rotation)
    # Gravity-inclusive object acceleration already equals specific force here.
    acceleration = sensor_from_world @ point_acceleration(k, w, body, point)
    angular = sensor_from_world @ wp.spatial_top(k.cvel[w, body])
    slot = (tick[0] % steps + 1) / stride - 1
    for j in range(3):
        e.imu[w, slot, j] = acceleration[j]
        e.imu[w, slot, j + 3] = angular[j]


@wp.kernel
def advance_tick(tick: wp.array[int]):
    tick[0] += 1


def verify_authored_physics(model, raw_model):
    """Reject any device-side mutation of passive task physical parameters."""
    fields = (
        "geom_friction",
        "geom_solref",
        "geom_solimp",
        "pair_friction",
        "pair_solref",
        "pair_solimp",
        "body_mass",
        "body_inertia",
        "dof_damping",
    )
    for name in fields:
        actual = getattr(model, name).numpy()
        expected = np.asarray(getattr(raw_model, name), dtype=actual.dtype)
        if not np.array_equal(actual, np.broadcast_to(expected, actual.shape)):
            raise RuntimeError(f"passive uploaded physics differs from authored model: {name}")
    return list(fields)


def bind_passive_imus(envs, imus):
    """Bind task replay acquisition and recorder to the same independent IMU objects."""
    if len(envs) != len(imus) or len({id(imu) for imu in imus}) != len(imus):
        raise ValueError("each passive world requires its own IMU stream")
    for env, imu in zip(envs, imus):
        env.table_imu_provider.imu = imu


@wp.kernel
def audit_robot_object(
    nacon: wp.array[int],
    world_ids: wp.array[int],
    geoms: wp.array[wp.vec2i],
    dist: wp.array[float],
    object_mask: wp.array[int],
    robot_mask: wp.array[int],
    violated: wp.array[int],
):
    i = wp.tid()
    if i < nacon[0]:
        world = world_ids[i]
        g = geoms[i]
        if world >= 0 and world < violated.shape[0] and g[0] >= 0 and g[1] >= 0 and dist[i] <= 0.0:
            if (object_mask[g[0]] != 0 and robot_mask[g[1]] != 0) or (object_mask[g[1]] != 0 and robot_mask[g[0]] != 0):
                wp.atomic_max(violated, world, 1)


class QuietProgram:
    """Shift the native ramp to after a recorded quiet interval, without resetting physics/IMU."""

    def __init__(self, program, quiet_s):
        self.program, self.quiet_s = program, quiet_s

    def evaluate(self, time):
        return self.program.evaluate(np.maximum(np.asarray(time) - self.quiet_s, 0.0))


class _StepArrays:
    """Cache the full arrays that MuJoCo Warp 3.9 get_data_into requests for every slot."""

    def __init__(self, source):
        self.source = source

    def __getattr__(self, name):
        value = getattr(self.source, name)
        if name in ("efc", "contact") or hasattr(value, "numpy"):
            value = _StepArrays(value)
        setattr(self, name, value)
        return value

    def numpy(self):
        if "host" not in self.__dict__:
            self.host = self.source.numpy()
        return self.host


class MJWarpBatch:
    """One homogeneous device batch; task semantics are owned by the environments."""

    def __init__(
        self,
        envs,
        programs,
        *,
        device="cuda:0",
        nconmax=128,
        njmax=512,
        capture=True,
        experimental=False,
        limits=None,
        control_mode="policy",
        contact_profile="calibrated",
    ):
        if not envs or len(envs) != len(programs):
            raise ValueError("one excitation program is required per environment")
        if (mujoco.__version__, mjw.__version__, wp.__version__) != ("3.9.0", "3.9.0", "1.13.0"):
            raise ValueError("MJWarp collection requires the pinned versions in requirements-gpu.txt")
        if (
            isinstance(nconmax, bool)
            or isinstance(njmax, bool)
            or int(nconmax) != nconmax
            or nconmax < 1
            or int(njmax) != njmax
            or njmax < 1
        ):
            raise ValueError("contact and constraint capacities must be positive integers")
        if control_mode not in {"policy", "hold"}:
            raise ValueError("control_mode must be policy or hold")
        if contact_profile not in {"authored", "calibrated"}:
            raise ValueError("contact_profile must be authored or calibrated")
        self.control_mode, self.contact_profile = control_mode, contact_profile
        for env in envs:
            state = env.task_state
            require_active_task(state, consumer="MJWarp batch")
        wp.init()
        self.device = wp.get_device(device)
        if str(device).startswith("cuda") and not self.device.is_cuda:
            raise RuntimeError("CUDA requested but unavailable; use --device cpu only for debugging")
        self.envs = list(envs)
        self.programs = list(programs)
        self.nworld = len(envs)
        env = envs[0]
        self.task_type = task_type(env.task_state)
        self.spec = env.runtime_spec
        nconmax = max(nconmax, self.spec.contact_capacity)
        njmax = max(njmax, self.spec.constraint_capacity)
        if limits is not None:
            if not experimental or len(limits) != 2 or any(type(n) is not int or n <= 0 for n in limits):
                raise ValueError("measured capacities require positive integers and experimental mode")
            nconmax, njmax = limits
        self.capacity = (nconmax, njmax)
        if any(other.runtime_spec != self.spec for other in envs):
            raise ValueError("batch sampling plans and physical configurations must match")
        self.raw_model = env.sim.model._model
        self.dt = float(self.raw_model.opt.timestep)
        self.steps = env._control_steps
        self.imu_stride = round(0.005 / self.dt)
        if self.steps != 250 or not np.isclose(self.dt, 0.0002) or self.imu_stride != 25:
            raise ValueError("collector requires the current 5 kHz physics / 20 Hz policy scheduler")
        if env.geometry_profile["profile_id"] not in GEOMETRY_PROFILES:
            raise ValueError("collector requires the migrated world-fixed scene observation contract")
        self.experimental = experimental
        signature = self._signature(env)
        if any(self._signature(other) != signature for other in envs):
            raise ValueError("batch models, controller configurations, and observation tiers must match")
        if any(abs(float(other.sim.data.time)) > 1e-12 for other in envs):
            raise ValueError("environments must be freshly reset")
        self.model_sha256 = signature[0]
        self.arm = env.robots[0].part_controllers["right"]
        arm = self.arm
        if not (
            arm.name == "OSC_POSE"
            and arm.input_type == "delta"
            and arm.input_ref_frame == "base"
            and arm.impedance_mode == "fixed"
            and arm._goal_update_mode == "achieved"
            and arm.interpolator_pos is None
            and arm.interpolator_ori is None
            and arm.position_limits is None
            and arm.orientation_limits is None
        ):
            raise ValueError("only default fixed Panda OSC_POSE is supported")
        if not (
            np.all(arm.input_max == 1)
            and np.all(arm.input_min == -1)
            and np.array_equal(arm.output_min, -arm.output_max)
        ):
            raise ValueError("collector requires symmetric normalized OSC action scaling")
        self.initial_observations = [other.device_observation() for other in envs]
        self.initial_imus = [copy.deepcopy(other.table_imu_provider.imu) for other in envs]
        self.robots = env.robots[0]
        self.initial_arrays = {
            name: np.stack([np.array(getattr(other.sim.data._data, name)) for other in envs])
            for name in ("qpos", "qvel", "ctrl", "act", "mocap_pos", "mocap_quat", "qacc_warmstart")
        }
        with wp.ScopedDevice(self.device):
            jacobian = self.raw_model.opt.jacobian
            # Panda OSC consumes a dense inertia matrix for every task.
            self.raw_model.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
            try:
                self.model = mjw.put_model(self.raw_model)
            finally:
                self.raw_model.opt.jacobian = jacobian
            # MJWarp raises tolerance to 1e-6 on upload. On this stiff loaded
            # support it terminates early and creates spurious IMU impulses;
            # retain the authored tolerance (state arithmetic is still float32).
            self.model.opt.tolerance.fill_(float(self.raw_model.opt.tolerance))
            if self.model.opt.graph_conditional and not wp.is_conditional_graph_supported():
                # CUDA driver < 12.4 cannot capture the solver's conditional while-node;
                # fall back to the plain iteration path so capture still works.
                self.model.opt.graph_conditional = False
            if self.model.is_sparse:
                raise ValueError("Panda collector currently requires dense MJWarp inertia storage")
            if self.experimental:
                self._upload_layouts()
            self._calibrate_contacts()
            self.raw_model.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
            try:
                self.data = mjw.make_data(self.raw_model, nworld=self.nworld, nconmax=nconmax, njmax=njmax)
            finally:
                self.raw_model.opt.jacobian = jacobian
            self.k = self._kinematics()
            self.c = self._controller()
            self.e = self._runtime_buffers()
            self.sampler = DeviceSampler(self, nconmax)
            self.robot_mask = self._array(self._robot_geom_mask(), int)
            object_mask = np.zeros(self.raw_model.ngeom, dtype=np.int32)
            object_mask[list(self.spec.object_geoms)] = 1
            self.object_mask = self._array(object_mask, int)
            self.robot_object_violation = wp.zeros(self.nworld, dtype=int)
            self.tick = wp.zeros(1, dtype=int)
            self.poses = wp.empty((self.nworld, self.steps + 1, 7), dtype=float)
            self.graph = None
            self.render_buffers = None
            self.reset()
            if capture and self.device.is_cuda and self.control_mode == "policy":
                # Warm compilation first. Capture a 5 ms block and replay it ten
                # times without a host read; this keeps graph construction small.
                self._upload_poses()
                self._block()
                self.reset()
                with wp.ScopedCapture(device=self.device) as captured:
                    self._block()
                self.graph = captured.graph
                self.reset()

    def _upload_layouts(self):
        if self.nworld == 1 or self.task_type not in {"rail_return", "ring_on_peg"}:
            return
        fields = ["body_pos", "body_quat"]
        if self.task_type == "rail_return":
            self.model.stat.meaninertia = self._array([env.sim.model._model.stat.meaninertia for env in self.envs])
            # Vehicle heading changes the travel axes, end stop and detent. Preserve
            # the compiler's per-world inertial offsets and derived inverse weights.
            fields.extend(
                (
                    "body_ipos",
                    "body_iquat",
                    "body_invweight0",
                    "jnt_axis",
                    "dof_invweight0",
                    "geom_dataid",
                    "geom_size",
                    "geom_aabb",
                    "geom_rbound",
                    "geom_pos",
                    "geom_quat",
                    "site_pos",
                    "tendon_length0",
                    "tendon_invweight0",
                )
            )
        for name in fields:
            target = getattr(self.model, name)
            ref = target.numpy()
            values = np.stack([getattr(env.sim.model._model, name) for env in self.envs])
            values = values.reshape((self.nworld, *ref.shape[1:])).astype(ref.dtype)
            if not np.array_equal(values[0], ref[0]):
                raise ValueError(f"Unexpected MJWarp conversion for {name}")
            if self.task_type == "ring_on_peg":
                # Preserve the original free joint and qpos. Its parent is the world.
                for i, env in enumerate(self.envs):
                    if env.free_peg:
                        j = env.sim.model._model.joint("ring_peg_free_joint").qposadr[0]
                        start = self.initial_arrays["qpos"][i, j : j + 7]
                        values[i, env.peg_body_id] = start[:3] if name == "body_pos" else start[3:]
            setattr(self.model, name, self._array(values, target.dtype))

    def _calibrate_contacts(self):
        if self.contact_profile == "authored":
            return
        pairs, geoms = contact_calibration(self.raw_model, self.spec)
        self.model.pair_solref.assign(np.broadcast_to(pairs, self.model.pair_solref.numpy().shape).copy())
        self.model.geom_solref.assign(np.broadcast_to(geoms, self.model.geom_solref.numpy().shape).copy())

    def _signature(self, env):
        import json

        xml = (
            env.layout_batch_xml() if self.experimental and self.task_type == "rail_return" else env.device_batch_xml()
        )
        return (
            hashlib.sha256(xml.encode()).hexdigest(),
            json.dumps(env.robots[0].composite_controller_config, sort_keys=True),
        )

    def _array(self, data, dtype=float):
        return wp.array(np.asarray(data), dtype=dtype, device=self.device)

    def _kinematics(self):
        k = Kinematics()
        fields = {
            "bias": "qfrc_bias",
            "mass": "M",
            "site_pos": "site_xpos",
            "site_mat": "site_xmat",
            "geom_pos": "geom_xpos",
            "com": "subtree_com",
            "sensor": "sensordata",
        }
        for name in (
            "qpos",
            "qvel",
            "ctrl",
            "bias",
            "mass",
            "xpos",
            "xmat",
            "site_pos",
            "site_mat",
            "geom_pos",
            "com",
            "cvel",
            "cacc",
            "cdof",
            "sensor",
        ):
            setattr(k, name, getattr(self.data, fields.get(name, name)))
        k.root = self.model.body_rootid
        k.site_body = self.model.site_bodyid
        k.ancestor = self.model.body_isdofancestor
        return k

    def _controller(self):
        arm = self.arm
        c = PandaOSC()
        c.qpos_ids = self._array(arm.qpos_index, int)
        c.dof_ids = self._array(arm.qvel_index, int)
        ids = self.robots._ref_actuators_indexes_dict
        c.actuator_ids = self._array(list(ids["right"]) + list(ids["right_gripper"]), int)
        c.ctrl_range = self._array(self.raw_model.actuator_ctrlrange)
        c.kp, c.kd, c.scale = (self._array(v) for v in (arm.kp, arm.kd, arm.output_max))
        c.initial = self._array([e.robots[0].part_controllers["right"].initial_joint for e in self.envs])
        c.uncoupling = self._array([int(e.robots[0].part_controllers["right"].uncoupling) for e in self.envs], int)
        c.actions = wp.zeros((self.nworld, 7), dtype=float)
        c.goal_pos = wp.zeros(self.nworld, dtype=wp.vec3)
        c.goal_mat = wp.zeros(self.nworld, dtype=wp.mat33)
        c.gripper = wp.zeros((self.nworld, 2), dtype=float)
        c.eef_site = self.envs[0].sim.model.site_name2id(arm.ref_name)
        c.origin_site = self.envs[0].sim.model.site_name2id("robot0_right_center")
        return c

    def _runtime_buffers(self):
        env, model = self.envs[0], self.raw_model
        e = RuntimeBuffers()
        e.table_body = model.body(env.worktable_body_name).id
        pads = env.robots[0].gripper["right"].important_geoms
        fingers = [model.geom(n).id for n in pads["left_fingerpad"] + pads["right_fingerpad"]]
        if len(fingers) != 2:
            raise ValueError("expected two Panda finger pads")
        for field, ids in (
            ("object_geoms", self.spec.object_geoms),
            ("support_geoms", self.spec.support_geoms),
            ("finger_mask", fingers),
        ):
            mask = np.zeros(model.ngeom, dtype=np.int32)
            mask[list(ids)] = 1
            setattr(e, field, self._array(mask, int))
        e.aggregate = wp.zeros((self.nworld, 4), dtype=float)
        e.invalid = wp.zeros(self.nworld, dtype=int)
        e.overflow = wp.zeros((self.nworld, 4), dtype=int)
        e.imu = wp.zeros((self.nworld, self.steps // self.imu_stride, 6), dtype=float)
        mount = env.table_imu_provider.audit_compiled_mount(env.sim)
        site = model.site(mount["sensor_site_name"]).id
        e.imu_body = int(model.site_bodyid[site])
        e.imu_position = wp.vec3(*model.site_pos[site])
        e.imu_rotation = wp.mat33(wxyz_to_matrix(model.site_quat[site]).flatten())
        return e

    def _robot_geom_mask(self):
        model = self.raw_model
        roots = {
            model.body(self.robots.robot_model.root_body).id,
            model.body(self.robots.gripper["right"].root_body).id,
        }
        for body in range(model.nbody):
            if int(model.body_parentid[body]) in roots:
                roots.add(body)
        return np.asarray([int(body in roots) for body in model.geom_bodyid], dtype=np.int32)

    def reset(self):
        """Restore the complete episode, including samples, components and task history."""
        with wp.ScopedDevice(self.device):
            mjw.reset_data(self.model, self.data)
            for name, values in self.initial_arrays.items():
                target = getattr(self.data, name)
                if target.size:
                    wp.copy(target, self._array(values, target.dtype))
            for value in (
                self.tick,
                self.c.actions,
                self.c.goal_pos,
                self.c.goal_mat,
                self.c.gripper,
                self.e.invalid,
                self.e.overflow,
                self.e.aggregate,
                self.e.imu,
                self.robot_object_violation,
            ):
                value.zero_()
            self.policy_step = 0
            self._hold_initialized = False
            self.imus = copy.deepcopy(self.initial_imus)
            self.sampler.reset()
            for world, env in enumerate(self.envs):
                for name, values in self.initial_arrays.items():
                    target = getattr(env.sim.data._data, name)
                    if target.size:
                        target[:] = values[world]
                env.sim.data._data.time = 0.0
                env.cur_time = 0.0
                env.timestep = env._physics_step_index = 0
                env.done = False
                env._last_physics_sample = None
                env._success = False
                env.table_imu_provider.imu = self.imus[world]
                mujoco.mj_forward(env.sim.model._model, env.sim.data._data)
                env._reset_task_metrics()
                env.sync_device_visuals()
            mjw.forward(self.model, self.data)
            if self.control_mode == "hold":
                ids = self.robots._ref_gripper_joint_pos_indexes["right"]
                actuator_ids = self.robots._ref_actuators_indexes_dict["right_gripper"]
                ranges = self.raw_model.actuator_ctrlrange[actuator_ids]
                positions = self.initial_arrays["qpos"][:, ids]
                normalized = np.clip(
                    (2 * positions - ranges[None, :, 0] - ranges[None, :, 1])
                    / (ranges[None, :, 1] - ranges[None, :, 0]),
                    -1,
                    1,
                )
                wp.copy(self.c.gripper, self._array(normalized))
        return copy.deepcopy(self.initial_observations)

    def enable_rendering(
        self, cameras, *, resolution=(256, 256), use_shadows=True, render_skybox=True, geom_groups=(1,), supersampling=4
    ):
        """Create a device render context for named model cameras; no EGL or OpenGL involved.

        Only plane and mesh geoms get texture coordinates here, so textured boxes render as
        a flat colour. Dataset and evaluation images therefore use the host MuJoCo camera
        path; this renderer serves qualitative previews.

        Resolution is (width, height). geom_groups mirrors the CPU collector visibility
        setting geomgroup[0] = 0, geomgroup[1] = 1.
        Supersampling reduces texture minification aliasing and silhouette jaggies.
        """
        names = [cameras] if isinstance(cameras, str) else list(cameras)
        model = self.raw_model
        available = {model.camera(i).name for i in range(model.ncam)}
        if not names or len(set(names)) != len(names) or any(name not in available for name in names):
            raise ValueError(f"unknown or duplicate render cameras {names}; available: {sorted(available)}")
        active = [model.camera(i).name in names for i in range(model.ncam)]
        if not isinstance(supersampling, int) or supersampling < 1:
            raise ValueError("supersampling must be a positive integer")
        self.render_cameras = names
        self.render_resolution = (int(resolution[0]), int(resolution[1]))
        self.render_supersampling = supersampling
        render_size = tuple(size * supersampling for size in self.render_resolution)
        with wp.ScopedDevice(self.device):
            # MJWarp 3.9 multiplies explicit mesh UVs by texrepeat; MuJoCo does not.
            # Keep the correction in the rendering model, leaving physics/assets intact.
            self.render_model = copy.copy(self.model)
            repeats = self.model.mat_texrepeat.numpy().copy()
            for material in np.unique(model.geom_matid[model.geom_type == mujoco.mjtGeom.mjGEOM_MESH]):
                if material < 0 or np.all(repeats[..., material, :] == 1):
                    continue
                if np.any((model.geom_matid == material) & (model.geom_type != mujoco.mjtGeom.mjGEOM_MESH)):
                    raise ValueError("repeated mesh textures must not share a material with primitive geoms")
                repeats[..., material, :] = 1
            self.render_model.mat_texrepeat = self._array(repeats, self.model.mat_texrepeat.dtype)
            self.render_context = mjw.create_render_context(
                model,
                nworld=self.nworld,
                cam_res=render_size,
                render_rgb=True,
                use_textures=True,
                use_shadows=use_shadows,
                enabled_geom_groups=list(geom_groups),
                cam_active=active,
                render_skybox=render_skybox,
            )
            self.render_buffers = {
                name: wp.empty((self.nworld, render_size[1], render_size[0]), dtype=wp.vec3)
                for name in self.render_cameras
            }

    def render_rgb(self):
        """Render the current device state; returns {camera: uint8 (nworld, height, width, 3)}."""
        if getattr(self, "render_context", None) is None:
            raise RuntimeError("call enable_rendering() before render_rgb()")
        with wp.ScopedDevice(self.device):
            # Reset and stepping move geoms beyond the render context's initial bounds.
            mjw.refit_bvh(self.model, self.data, self.render_context)
            mjw.render(self.render_model, self.data, self.render_context)
            frames = {}
            for index, name in enumerate(self.render_cameras):
                buffer = self.render_buffers[name]
                mjw.get_rgb(self.render_context, index, buffer)
                width, height = self.render_resolution
                scale = self.render_supersampling
                pixels = buffer.numpy().reshape(self.nworld, height, scale, width, scale, 3).mean(axis=(2, 4))
                frames[name] = (np.clip(pixels, 0.0, 1.0) * 255.0).astype(np.uint8)
        return frames

    def _upload_poses(self):
        times = (self.policy_step * self.steps + np.arange(self.steps + 1)) * self.dt
        config = self.envs[0].deck_driver.config
        base = Rotation.from_quat(np.asarray(config.deck_quat_wxyz)[[1, 2, 3, 0]])
        poses = []
        for program in self.programs:
            q = program.evaluate(times).q.copy()  # SciPy's rotation bindings require writable inputs.
            quaternion = (base * Rotation.from_rotvec(q[:, 3:])).as_quat()[:, [3, 0, 1, 2]]
            poses.append(np.concatenate((base.apply(q[:, :3]) + config.deck_pos_m, quaternion), axis=1))
        wp.copy(self.poses, self._array(poses))

    def _launch(self, kernel, args, dim=None):
        wp.launch(kernel, dim=self.nworld if dim is None else dim, inputs=args, device=self.device)

    def _physics_stage(self, stage):
        """Execute an unchanged MJWarp stage; subclasses may cache its dispatch."""
        getattr(mjw, stage)(self.model, self.data)

    def _after_contacts(self):
        """Optional forecast audit after each solver contact refresh."""

    def download_world(self, world, *, snapshot=None):
        """Decode dense device storage while preserving the host's Jacobian layout."""
        env = self.envs[world]
        model, data = env.sim.model._model, env.sim.data._data
        jacobian = model.opt.jacobian
        sparse = mujoco.mj_isSparse(model)
        model.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
        try:
            mjw.get_data_into(data, model, self.data if snapshot is None else snapshot, world_id=world)
            # MJWarp updates geom; MuJoCo's legacy fields use separate storage.
            data.contact.geom1[:] = data.contact.geom[:, 0]
            data.contact.geom2[:] = data.contact.geom[:, 1]
        finally:
            model.opt.jacobian = jacobian
        if sparse and data.nefc:
            dense = data.efc_J[: data.nefc * model.nv].reshape(data.nefc, model.nv).copy()
            mujoco.mju_dense2sparse(data.efc_J, dense, data.efc_J_rownnz, data.efc_J_rowadr, data.efc_J_colind)

    def _substep(self):
        d, e = self.data, self.e
        mocap = int(
            self.raw_model.body_mocapid[self.raw_model.body(self.envs[0].deck_driver.config.driver_body_name).id]
        )
        args = [self.poses, d.mocap_pos, d.mocap_quat, d.time, self.tick, mocap, self.steps]
        self._launch(write_mocap, args + [0, self.dt])
        self._physics_stage("step1")
        self._launch(clear_contacts, [e, d.nacon, d.ncollision, d.nefc, d.naconmax, d.njmax])
        self._after_contacts()
        if self.control_mode == "policy" or not self._hold_initialized:
            self._launch(set_goals, [self.k, self.c, self.tick, self.steps])
            self._hold_initialized = True
        self._launch(control, [self.k, self.c])
        self._physics_stage("step2")
        self.sampler.update()
        self._launch(write_mocap, args + [1, self.dt])
        self._physics_stage("forward")
        self._launch(clear_contacts, [e, d.nacon, d.ncollision, d.nefc, d.naconmax, d.njmax])
        self._after_contacts()
        self.sampler.record()
        self._launch(
            reduce_contacts,
            [
                self.k,
                e,
                int(self.raw_model.opt.cone),
                d.nacon,
                d.contact.worldid,
                d.contact.geom,
                d.contact.dist,
                d.contact.frame,
                d.contact.friction,
                d.contact.dim,
                d.contact.efc_address,
                d.efc.force,
                d.njmax,
            ],
            d.naconmax,
        )
        self._launch(sample_imu, [self.k, e, self.tick, self.imu_stride, self.steps])
        if self.control_mode == "hold":
            self._launch(
                audit_robot_object,
                [
                    d.nacon,
                    d.contact.worldid,
                    d.contact.geom,
                    d.contact.dist,
                    self.object_mask,
                    self.robot_mask,
                    self.robot_object_violation,
                ],
                d.naconmax,
            )
        self._launch(advance_tick, [self.tick], 1)

    def _block(self):
        for _ in range(self.imu_stride):
            self._substep()

    def step(self, actions, *, active=None):
        actions = np.asarray(actions, dtype=float)
        if actions.shape != (self.nworld, 7) or not np.isfinite(actions).all():
            raise ValueError("actions must be finite with shape (nworld, 7)")
        if self.control_mode == "hold" and np.any(actions != 0):
            raise ValueError("passive response requires zero command and a fixed OSC target")
        actions = np.clip(actions, -1, 1)
        if active is not None:
            if not self.experimental:
                raise ValueError("active masks require experimental mode")
            active = np.asarray(active)
            if active.dtype != bool or active.shape != (self.nworld,):
                raise ValueError("active must be a boolean vector with one entry per world")
        for w, (env, action) in enumerate(zip(self.envs, actions)):
            if active is None or active[w]:
                env._before_task_action(action)
        with wp.ScopedDevice(self.device):
            if active is None:
                if self.experimental:
                    self.sampler.buffers.active.fill_(1)
            else:
                self.sampler.buffers.active.assign(active.astype(np.int32))
            wp.copy(self.c.actions, self._array(actions))
            wp.copy(
                self.c.initial,
                self._array([env.robots[0].part_controllers["right"].initial_joint for env in self.envs]),
            )
            wp.copy(
                self.c.uncoupling,
                self._array([int(env.robots[0].part_controllers["right"].uncoupling) for env in self.envs], int),
            )
            self._upload_poses()
            start_tick = self.policy_step * self.steps
            for _ in range(self.steps // self.imu_stride):
                if self.graph is None:
                    self._block()
                else:
                    wp.capture_launch(self.graph)
        if active is None:
            return self.finish_interval(start_tick, self.steps)
        return self.finish_interval(start_tick, self.steps, active=active)

    def finish_interval(self, start_tick, executed, *, active=None):
        """Deliver solver samples, sensors, observations and metrics exactly once."""
        if type(executed) is not int or not 0 < executed <= self.steps:
            raise ValueError("executed must be a positive substep count within this policy interval")
        if active is None:
            active = np.ones(self.nworld, dtype=bool)
        elif np.shape(active) != (self.nworld,) or np.asarray(active).dtype != bool:
            raise ValueError("invalid active mask")
        with wp.ScopedDevice(self.device):
            if executed % self.spec.sampling.period_steps:
                self.sampler.record(final=True)
            state = {name: getattr(self.data, name).numpy() for name in ("qpos", "qvel", "ctrl", "actuator_force")}
            if self.experimental:
                traces = self.sampler.download_active(start_tick, executed, active)
            else:
                traces = self.sampler.download(start_tick, executed)
            imus = self.e.imu.numpy()[:, : executed // self.imu_stride]
            invalid = self.e.invalid.numpy().astype(bool)
            if self.experimental and invalid.any():
                exceeded = self.e.overflow.numpy()
                bad = np.flatnonzero(exceeded.any(axis=1))
                if len(bad):
                    raise CapacityOverflow(
                        f"{self.task_type} at control step {self.policy_step+1}, slots {bad.tolist()}: "
                        f"peak [total contacts, pairs, constraints, sample contacts] "
                        f"{exceeded.max(0).tolist()}, configured {self.capacity} per world for {self.nworld} worlds"
                    )
            for values in state.values():
                invalid |= ~np.isfinite(values).all(axis=1)
            invalid |= ~np.isfinite(imus).all(axis=(1, 2))
            contacts = self.e.aggregate.numpy()
            controller = {name: getattr(self.c, name).numpy() for name in ("goal_pos", "goal_mat", "gripper")}
            snapshot = _StepArrays(self.data) if self.experimental and np.count_nonzero(active) > 1 else None
            for world, env in enumerate(self.envs):
                if active[world] and not invalid[world]:
                    self.download_world(world, snapshot=snapshot)
        # The worker touches only this lane's host copies. No device or EGL calls on its thread.
        score_pool = getattr(self, "score_pool", None)
        if score_pool is not None:
            return score_pool.submit(
                self._score_interval, start_tick, executed, active, state, traces, imus, invalid, contacts, controller
            )
        return self._score_interval(start_tick, executed, active, state, traces, imus, invalid, contacts, controller)

    def _score_interval(self, start_tick, executed, active, state, traces, imus, invalid, contacts, controller):
        end_time = (start_tick + executed) * self.dt
        self.policy_step += 1
        observations, success, violations, task_metrics = [], [], [], []
        sample_observer = getattr(self, "sample_observer", None)
        for world, env in enumerate(self.envs):
            if not active[world]:
                observations.append(None)
                success.append(False)
                violations.append(False)
                task_metrics.append({})
                continue
            if invalid[world]:
                observations.append(copy.deepcopy(self.initial_observations[world]))
                success.append(False)
                violations.append(False)
                task_metrics.append({"invalid_execution": True})
                continue
            env.cur_time = end_time
            env.timestep = self.policy_step
            env._physics_step_index = start_tick + executed
            env.done = env.timestep >= env.horizon and not env.ignore_done
            arm = env.robots[0].part_controllers["right"]
            arm.goal_pos = controller["goal_pos"][world].copy()
            arm.goal_ori = controller["goal_mat"][world].copy()
            arm.update_origin(
                env.sim.data.site_xpos[self.c.origin_site].copy(),
                env.sim.data.site_xmat[self.c.origin_site].reshape(3, 3).copy(),
            )
            arm.new_update = True
            env.robots[0].gripper["right"].current_action = controller["gripper"][world].copy()
            events = [(sample.time, 0, index, sample) for index, sample in enumerate(traces[world])]
            events.extend(
                ((start_tick + (index + 1) * self.imu_stride) * self.dt, 1, index, value)
                for index, value in enumerate(imus[world])
            )
            # Equal timestamps preserve native task-before-IMU callback order.
            for time_s, sensor, index, value in sorted(events, key=lambda event: event[:2]):
                if sensor:
                    self.imus[world].acquire(value, timestamp_s=time_s)
                else:
                    boundary = index == len(traces[world]) - 1
                    if boundary or not self.experimental or world not in self.sampler.skip_intermediate:
                        env.consume_physics_sample(value, policy_step=boundary)
                    if sample_observer is not None:
                        sample_observer(world, value)
            env.sync_device_visuals()
            metrics = env.get_metrics()
            invalid[world] |= bool(metrics.get("invalid_execution", False))
            success.append(bool(metrics["success"]["passed"]))
            violations.append(bool(metrics.get("task_rule_violation", False)))
            task_metrics.append(metrics)
            observations.append(env.device_observation())
        return observations, {
            "contacts": contacts,
            "success": np.asarray(success),
            "invalid": invalid,
            "task_rule_violation": np.asarray(violations),
            "task_metrics": task_metrics,
            **state,
        }


class PassiveBatch(MJWarpBatch):
    """Convenience constructor for the shared fixed-target, authored-physics mode."""

    def __init__(self, envs, programs=None, *, device="cuda:0"):
        envs = list(envs) if isinstance(envs, (list, tuple)) else [envs]
        programs = list(programs) if isinstance(programs, (list, tuple)) else [programs]
        if not envs or len(envs) != len(programs) or any(program is None for program in programs):
            raise ValueError("one environment and excitation program are required per passive world")
        super().__init__(envs, programs, device=device, capture=False, control_mode="hold", contact_profile="authored")
        self.authored_physics_verified = verify_authored_physics(self.model, self.raw_model)
