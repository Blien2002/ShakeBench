"""Task-independent device recording of solver samples and mechanical components."""

import mujoco_warp as mjw
import numpy as np
import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5

from shakebench.controllers.osc_warp import Kinematics, point_acceleration, point_velocity
from shakebench.utils.simulation.sampling import Contacts, IndexedArray, PhysicsSample

wp.set_module_options({"enable_backward": False})


@wp.struct
class SampleBuffers:
    body_ids: wp.array[int]
    site_ids: wp.array[int]
    geom_ids: wp.array[int]
    body_ipos: wp.array2d[wp.vec3]
    contact_mask: wp.array[int]
    body: wp.array3d[float]
    site: wp.array3d[float]
    geom: wp.array3d[float]
    qpos: wp.array3d[float]
    qvel: wp.array3d[float]
    qacc: wp.array3d[float]
    ctrl: wp.array3d[float]
    contacts: wp.array4d[float]
    counts: wp.array2d[int]
    constraints: wp.array2d[int]
    invalid: wp.array[int]
    overflow: wp.array2d[int]
    active: wp.array[int]
    component_ids: wp.array[int]
    component_toggle: wp.array[int]
    component_parameters: wp.array2d[float]
    component_state: wp.array3d[int]
    component_trace: wp.array3d[int]
    chain_rank: wp.array[int]
    support_force_sum: wp.array3d[float]
    period: int
    steps: int


@wp.kernel
def update_components(p: SampleBuffers, qpos: wp.array2d[float], springs: wp.array2d[float]):
    w, i = wp.tid()
    q = qpos[w, p.component_ids[i]]
    on = int(p.component_state[w, i, 0])
    armed = int(p.component_state[w, i, 1])
    flips = int(p.component_state[w, i, 2])
    low, high = p.component_parameters[i, 0], p.component_parameters[i, 1]
    if p.component_toggle[i] != 0:
        if armed == 0 and q < low:
            on, armed, flips = 1 - on, 1, flips + 1
        elif armed != 0 and q > high:
            armed = 0
        spring = wp.where(on != 0, p.component_parameters[i, 2], p.component_parameters[i, 3])
    else:
        if q >= high:
            on = 1
        elif q <= low:
            on = 0
        spring = wp.where(q >= p.component_parameters[i, 4], p.component_parameters[i, 2], p.component_parameters[i, 3])
    p.component_state[w, i, 0] = on
    p.component_state[w, i, 1] = armed
    p.component_state[w, i, 2] = flips
    springs[w, p.component_ids[i]] = spring


@wp.kernel
def record_state(
    p: SampleBuffers,
    k: Kinematics,
    qacc: wp.array2d[float],
    geom_mat: wp.array2d[wp.mat33],
    nefc: wp.array[int],
    tick: wp.array[int],
    final: int,
):
    w = wp.tid()
    if not p.active[w]:
        return
    step = (tick[0] - final) % p.steps
    if final == 0 and (step + 1) % p.period != 0 and step != p.steps - 1:
        return
    t = step // p.period
    p.constraints[w, t] = nefc[w]
    for i in range(p.body_ids.shape[0]):
        body = p.body_ids[i]
        position, rotation = k.xpos[w, body], k.xmat[w, body]
        center = position + rotation * p.body_ipos[w, body]
        linear = point_velocity(k, w, body, center)
        angular = wp.spatial_top(k.cvel[w, body])
        acceleration = point_acceleration(k, w, body, center)
        alpha = wp.spatial_top(k.cacc[w, body])
        for j in range(3):
            p.body[w, t, i * 24 + j] = position[j]
            p.body[w, t, i * 24 + 12 + j] = angular[j]
            p.body[w, t, i * 24 + 15 + j] = linear[j]
            p.body[w, t, i * 24 + 18 + j] = alpha[j]
            p.body[w, t, i * 24 + 21 + j] = acceleration[j]
            for h in range(3):
                p.body[w, t, i * 24 + 3 + 3 * j + h] = rotation[j, h]
    for i in range(p.site_ids.shape[0]):
        for j in range(3):
            p.site[w, t, 3 * i + j] = k.site_pos[w, p.site_ids[i]][j]
    for i in range(p.geom_ids.shape[0]):
        for j in range(3):
            p.geom[w, t, 12 * i + j] = k.geom_pos[w, p.geom_ids[i]][j]
            for h in range(3):
                p.geom[w, t, 12 * i + 3 + 3 * j + h] = geom_mat[w, p.geom_ids[i]][j, h]
    for i in range(k.qpos.shape[1]):
        value = k.qpos[w, i]
        p.qpos[w, t, i] = value
        if not wp.isfinite(value):
            p.invalid[w] = 1
    for i in range(k.qvel.shape[1]):
        p.qvel[w, t, i] = k.qvel[w, i]
        p.qacc[w, t, i] = qacc[w, i]
        if not wp.isfinite(k.qvel[w, i]) or not wp.isfinite(qacc[w, i]):
            p.invalid[w] = 1
    for i in range(k.ctrl.shape[1]):
        p.ctrl[w, t, i] = k.ctrl[w, i]
    for i in range(p.component_ids.shape[0]):
        for j in range(3):
            p.component_trace[w, t, 3 * i + j] = p.component_state[w, i, j]


@wp.kernel
def record_contacts(
    p: SampleBuffers,
    tick: wp.array[int],
    final: int,
    cone: int,
    nacon: wp.array[int],
    world: wp.array[int],
    geom: wp.array[wp.vec2i],
    dist: wp.array[float],
    pos: wp.array[wp.vec3],
    frame: wp.array[wp.mat33],
    friction: wp.array[vec5],
    dim: wp.array[int],
    address: wp.array2d[int],
    force: wp.array2d[float],
    njmax: int,
):
    w = wp.tid()
    if not p.active[w]:
        return
    step = (tick[0] - final) % p.steps
    if final == 0 and (step + 1) % p.period != 0 and step != p.steps - 1:
        return
    t, count = step // p.period, int(0)
    for i in range(wp.min(nacon[0], geom.shape[0])):
        if world[i] != w:
            continue
        g = geom[i]
        if g[0] < 0 or g[1] < 0 or (p.contact_mask[g[0]] == 0 and p.contact_mask[g[1]] == 0):
            continue
        if count >= p.contacts.shape[2]:
            p.overflow[w, 3] = wp.max(p.overflow[w, 3], count + 1)
            p.invalid[w] = 1
            continue
        p.contacts[w, t, count, 0] = float(g[0])
        p.contacts[w, t, count, 1] = float(g[1])
        p.contacts[w, t, count, 2] = dist[i]
        wrench = contact_force_fn(cone, frame, friction, dim, address, force, njmax, nacon, w, i, False)
        for j in range(3):
            p.contacts[w, t, count, 3 + j] = pos[i][j]
            p.contacts[w, t, count, 15 + j] = wp.spatial_top(wrench)[j]
            p.contacts[w, t, count, 18 + j] = wp.spatial_bottom(wrench)[j]
            for h in range(3):
                p.contacts[w, t, count, 6 + 3 * j + h] = frame[i][j, h]
        count += 1
    p.counts[w, t] = count


@wp.kernel
def accumulate_support_forces(
    p: SampleBuffers,
    tick: wp.array[int],
    xmat: wp.array2d[wp.mat33],
    up_body: int,
    cone: int,
    nacon: wp.array[int],
    world: wp.array[int],
    geom: wp.array[wp.vec2i],
    frame: wp.array[wp.mat33],
    friction: wp.array[vec5],
    dim: wp.array[int],
    address: wp.array2d[int],
    force: wp.array2d[float],
    njmax: int,
):
    w = wp.tid()
    if not p.active[w]:
        return
    step = tick[0] % p.steps
    row = step // p.period
    if step % p.period == 0:
        for pair in range(p.support_force_sum.shape[2]):
            p.support_force_sum[w, row, pair] = 0.0
    up = xmat[w, up_body] * wp.vec3(0.0, 0.0, 1.0)
    for i in range(wp.min(nacon[0], geom.shape[0])):
        g = geom[i]
        if world[i] != w or g[0] < 0 or g[1] < 0:
            continue
        a, b = p.chain_rank[g[0]], p.chain_rank[g[1]]
        if a < 0 or b < 0 or wp.abs(a - b) != 1:
            continue
        wrench = contact_force_fn(cone, frame, friction, dim, address, force, njmax, nacon, w, i, False)
        projection = float(b - a) * wp.dot(frame[i][0], up)
        p.support_force_sum[w, row, wp.min(a, b)] += wp.max(0.0, wp.spatial_top(wrench)[0]) * wp.max(0.0, projection)


class DeviceSampler:
    """One capture/download implementation for every registered task."""

    def __init__(self, batch, contact_capacity):
        self.batch = batch
        spec, model = batch.spec, batch.raw_model
        self.plan = plan = spec.sampling
        plan.validate(model)
        if batch.steps % plan.period_steps:
            raise ValueError("task sampling period must divide the policy interval")
        p = self.buffers = SampleBuffers()
        p.period, p.steps = plan.period_steps, batch.steps
        frames = (batch.steps + plan.period_steps - 1) // plan.period_steps
        chain = spec.normal_force_chain
        ranks = np.full(model.ngeom, -1, dtype=np.int32)
        for rank, group in enumerate(chain):
            ranks[list(group)] = rank
        p.chain_rank = batch._array(ranks if chain else [], int)
        p.support_force_sum = wp.zeros((batch.nworld, frames, max(0, len(chain) - 1)), dtype=float, device=batch.device)
        for field, ids in (("body_ids", plan.bodies), ("site_ids", plan.sites), ("geom_ids", plan.geoms)):
            setattr(p, field, batch._array(ids, int))
        self.body_ipos = np.stack([env.sim.model._model.body_ipos for env in batch.envs])
        p.body_ipos = batch._array(self.body_ipos, wp.vec3)
        mask = np.ones(model.ngeom, dtype=np.int32)
        if plan.contact_geoms:
            mask[:] = 0
            mask[list(plan.contact_geoms)] = 1
        p.contact_mask = batch._array(mask, int)
        for name, width in (
            ("body", len(plan.bodies) * 24),
            ("site", len(plan.sites) * 3),
            ("geom", len(plan.geoms) * 12),
            ("qpos", model.nq),
            ("qvel", model.nv),
            ("qacc", model.nv),
            ("ctrl", model.nu),
        ):
            setattr(p, name, wp.zeros((batch.nworld, frames, width), dtype=float, device=batch.device))
        p.contacts = wp.zeros((batch.nworld, frames, contact_capacity, 21), dtype=float, device=batch.device)
        p.counts = wp.zeros((batch.nworld, frames), dtype=int, device=batch.device)
        p.constraints = wp.zeros_like(p.counts)
        p.invalid = batch.e.invalid
        p.overflow = batch.e.overflow
        p.active = wp.ones(batch.nworld, dtype=int, device=batch.device)
        components = spec.components
        p.component_ids = batch._array([c.qpos_id for c in components], int)
        p.component_toggle = batch._array([int(c.toggle) for c in components], int)
        p.component_parameters = batch._array(
            np.asarray([(c.low, c.high, c.spring_on, c.spring_off, c.spring_split) for c in components]).reshape(-1, 5)
        )
        self.initial_components = np.asarray([env._component_state() for env in batch.envs], dtype=np.int32).reshape(
            batch.nworld, len(components), 3
        )
        p.component_state = batch._array(self.initial_components, int)
        p.component_trace = wp.zeros((batch.nworld, frames, len(components) * 3), dtype=int, device=batch.device)
        self.initial_springs = np.stack([env.sim.model._model.qpos_spring for env in batch.envs])
        if components:
            batch.model.qpos_spring = batch._array(self.initial_springs)

    def reset(self):
        self.buffers.active.fill_(1)
        b, p = self.batch, self.buffers
        p.counts.zero_()
        wp.copy(p.component_state, b._array(self.initial_components, int))
        if b.spec.components:
            wp.copy(b.model.qpos_spring, b._array(self.initial_springs))
        for env, state in zip(b.envs, self.initial_components):
            env._restore_component_state(state)

    def update(self):
        b = self.batch
        if b.spec.components:
            b._launch(
                update_components, [self.buffers, b.data.qpos, b.model.qpos_spring], (b.nworld, len(b.spec.components))
            )

    def record(self, *, final=False):
        b, p = self.batch, self.buffers
        d = b.data
        if b.spec.normal_force_chain and not final:
            b._launch(
                accumulate_support_forces,
                [
                    p,
                    b.tick,
                    b.k.xmat,
                    b.spec.normal_force_up_body,
                    int(b.raw_model.opt.cone),
                    d.nacon,
                    d.contact.worldid,
                    d.contact.geom,
                    d.contact.frame,
                    d.contact.friction,
                    d.contact.dim,
                    d.contact.efc_address,
                    d.efc.force,
                    d.njmax,
                ],
            )
        if not b.model.sensor_rne_postconstraint:
            mjw.rne_postconstraint(b.model, d)
        b._launch(record_state, [p, b.k, d.qacc, d.geom_xmat, d.nefc, b.tick, int(final)])
        b._launch(
            record_contacts,
            [
                p,
                b.tick,
                int(final),
                int(b.raw_model.opt.cone),
                d.nacon,
                d.contact.worldid,
                d.contact.geom,
                d.contact.dist,
                d.contact.pos,
                d.contact.frame,
                d.contact.friction,
                d.contact.dim,
                d.contact.efc_address,
                d.efc.force,
                d.njmax,
            ],
        )

    def download(self, start_tick, executed=None):
        b, p, plan = self.batch, self.buffers, self.plan
        model = b.raw_model
        executed = b.steps if executed is None else executed
        arrays = {
            name: getattr(p, name).numpy()
            for name in (
                "body",
                "site",
                "geom",
                "qpos",
                "qvel",
                "qacc",
                "ctrl",
                "contacts",
                "counts",
                "constraints",
                "component_trace",
            )
        }
        invalid = p.invalid.numpy()
        force_sums = p.support_force_sum.numpy() if b.spec.normal_force_chain else None
        worlds = []
        for world in range(b.nworld):
            samples = []
            for step in range(executed):
                if (step + 1) % plan.period_steps and step != executed - 1:
                    continue
                row = step // plan.period_steps
                body = arrays["body"][world, row].reshape(-1, 24).astype(float)
                geom = arrays["geom"][world, row].reshape(-1, 12).astype(float)
                contacts = arrays["contacts"][world, row, : arrays["counts"][world, row]].astype(float)
                centers = body[:, :3] + np.einsum(
                    "bij,bj->bi", body[:, 3:12].reshape(-1, 3, 3), model.body_ipos[list(plan.bodies)]
                )
                mean_forces = None
                if force_sums is not None and (step + 1) % plan.period_steps == 0:
                    mean_forces = force_sums[world, row].astype(float) / plan.period_steps
                samples.append(
                    PhysicsSample(
                        model,
                        (start_tick + step + 1) * b.dt,
                        *(arrays[name][world, row].astype(float) for name in ("qpos", "qvel", "qacc", "ctrl")),
                        IndexedArray(plan.bodies, body[:, :3], model.nbody),
                        IndexedArray(plan.bodies, body[:, 3:12], model.nbody),
                        IndexedArray(plan.bodies, centers, model.nbody),
                        IndexedArray(plan.bodies, body[:, 12:18], model.nbody),
                        IndexedArray(plan.bodies, body[:, 18:24], model.nbody),
                        IndexedArray(plan.sites, arrays["site"][world, row].reshape(-1, 3).astype(float), model.nsite),
                        IndexedArray(plan.geoms, geom[:, :3], model.ngeom),
                        IndexedArray(plan.geoms, geom[:, 3:12], model.ngeom),
                        Contacts(
                            contacts[:, :2], contacts[:, 2], contacts[:, 3:6], contacts[:, 6:15], contacts[:, 15:21]
                        ),
                        int(arrays["constraints"][world, row]),
                        bool(invalid[world]),
                        arrays["component_trace"][world, row].reshape(-1, 3),
                        mean_forces,
                    )
                )
            worlds.append(samples)
        return worlds

    def download_active(self, start_tick, executed, active):
        b, p, plan = self.batch, self.buffers, self.plan
        self.skip_intermediate = set()
        model = b.raw_model
        executed = b.steps if executed is None else executed
        arrays = {
            name: getattr(p, name).numpy()
            for name in (
                "body",
                "site",
                "geom",
                "qpos",
                "qvel",
                "qacc",
                "ctrl",
                "counts",
                "constraints",
                "component_trace",
            )
        }
        invalid = p.invalid.numpy()
        force_sums = p.support_force_sum.numpy() if b.spec.normal_force_chain else None
        worlds = [[] for _ in range(b.nworld)]
        ids = np.flatnonzero(active)
        n = len(ids)
        if not n:
            return worlds
        selected = slice(None) if n == b.nworld else ids
        period = plan.period_steps
        rows = (executed + period - 1) // period
        # Transform each active block once, including a final partial period.
        max_contacts = int(arrays["counts"][selected, :rows].max())
        if max_contacts:
            arrays["contacts"] = p.contacts[:, :rows, :max_contacts].contiguous().numpy()
        else:
            arrays["contacts"] = np.empty((b.nworld, rows, 0, 21), dtype=np.float32)
        for name in ("qpos", "qvel", "qacc", "ctrl", "body", "geom", "site", "contacts"):
            arrays[name] = arrays[name][selected, :rows].astype(float)
        bodies = arrays["body"].reshape(n, rows, -1, 24)
        geoms = arrays["geom"].reshape(n, rows, -1, 12)
        sites = arrays["site"].reshape(n, rows, -1, 3)
        all_centers = bodies[..., :3] + np.einsum(
            "wtbij,wbj->wtbi",
            bodies[..., 3:12].reshape(n, rows, -1, 3, 3),
            self.body_ipos[selected][:, list(plan.bodies)],
        )
        contact_ids = arrays["contacts"][..., :2].astype(int)
        if force_sums is not None:
            force_sums = force_sums[selected, :rows].astype(float) / period
        for local, world in enumerate(ids):
            samples = worlds[world]
            check = getattr(b.envs[world], "can_skip_intermediate_scores", None)
            if (
                check is not None
                and not invalid[world]
                and period == 1
                and executed == b.steps
                and check(bodies[local], plan.bodies, arrays["qpos"][local], arrays["ctrl"][local])
            ):
                self.skip_intermediate.add(world)
            # Diagnostics may still need every contact even when no success is possible.
            first = rows - 1 if world in self.skip_intermediate and getattr(b, "sample_observer", None) is None else 0
            for row in range(first, rows):
                tick = min((row + 1) * period, executed)
                body, geom = bodies[local, row], geoms[local, row]
                count = arrays["counts"][world, row]
                contacts = arrays["contacts"][local, row, :count]
                mean_forces = force_sums[local, row] if force_sums is not None and tick % period == 0 else None
                samples.append(
                    PhysicsSample(
                        b.envs[world].sim.model._model,
                        (start_tick + tick) * b.dt,
                        *(arrays[name][local, row] for name in ("qpos", "qvel", "qacc", "ctrl")),
                        IndexedArray(plan.bodies, body[:, :3], model.nbody),
                        IndexedArray(plan.bodies, body[:, 3:12], model.nbody),
                        IndexedArray(plan.bodies, all_centers[local, row], model.nbody),
                        IndexedArray(plan.bodies, body[:, 12:18], model.nbody),
                        IndexedArray(plan.bodies, body[:, 18:24], model.nbody),
                        IndexedArray(plan.sites, sites[local, row], model.nsite),
                        IndexedArray(plan.geoms, geom[:, :3], model.ngeom),
                        IndexedArray(plan.geoms, geom[:, 3:12], model.ngeom),
                        Contacts(
                            contact_ids[local, row, :count],
                            contacts[:, 2],
                            contacts[:, 3:6],
                            contacts[:, 6:15],
                            contacts[:, 15:21],
                        ),
                        int(arrays["constraints"][world, row]),
                        bool(invalid[world]),
                        arrays["component_trace"][world, row].reshape(-1, 3),
                        mean_forces,
                    )
                )
        return worlds
