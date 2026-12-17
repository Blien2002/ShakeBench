"""Backend-independent physics samples and explicit task sampling requirements.

Samples contain solver results, never a live simulator. Body velocities and
accelerations use MuJoCo's world-frame, angular/linear COM convention. Contact
wrenches are expressed in the contact frame and act on the second geom.
"""

from dataclasses import dataclass, field
from types import SimpleNamespace

import mujoco
import numpy as np


@dataclass(frozen=True)
class SamplingPlan:
    bodies: tuple[int, ...]
    sites: tuple[int, ...] = ()
    geoms: tuple[int, ...] = ()
    contact_geoms: tuple[int, ...] = ()
    period_steps: int = 1

    def __post_init__(self):
        for name in ("bodies", "sites", "geoms", "contact_geoms"):
            ids = tuple(sorted(set(int(i) for i in getattr(self, name))))
            if any(i < 0 for i in ids):
                raise ValueError(f"negative {name} index")
            object.__setattr__(self, name, ids)
        if type(self.period_steps) is not int or self.period_steps < 1:
            raise ValueError("sampling period must be a positive integer number of physics steps")

    def validate(self, model):
        for name, size in (
            ("bodies", model.nbody),
            ("sites", model.nsite),
            ("geoms", model.ngeom),
            ("contact_geoms", model.ngeom),
        ):
            if any(i >= size for i in getattr(self, name)):
                raise ValueError(f"{name} index exceeds compiled model")


@dataclass(frozen=True)
class ContactCalibration:
    """Ordered contact-class overrides; the last matching rule wins."""

    objects: tuple[int, ...]
    partners: tuple[int, ...]
    solref: tuple[float, float]
    require_all: bool = False


@dataclass(frozen=True)
class TaskRuntimeSpec:
    sampling: SamplingPlan
    primary_body: int
    object_geoms: tuple[int, ...]
    contact_rules: tuple[ContactCalibration, ...] = ()
    geom_solref: tuple[tuple[tuple[int, ...], tuple[float, float]], ...] = ()
    components: tuple = ()
    support_geoms: tuple[int, ...] = ()
    contact_capacity: int = 128
    constraint_capacity: int = 512
    # Ordered groups of collision geoms. Measure the upward load on each group from the group beneath it.
    normal_force_chain: tuple[tuple[int, ...], ...] = ()
    normal_force_up_body: int = -1


class IndexedArray:
    """Compact storage addressed by compiled model IDs; missing fields fail loudly."""

    def __init__(self, ids, values, size):
        self.values = np.asarray(values)
        self.index = np.full(size, -1, dtype=int)
        self.index[np.asarray(ids, dtype=int)] = np.arange(len(ids))

    def __getitem__(self, key):
        first, rest = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        selected = self.index[first]
        if np.any(selected < 0):
            raise KeyError("physics sample does not contain the requested model ID")
        return self.values[(selected, *rest)]


class Contacts:
    """Named contact arrays with scalar records and vectorized access."""

    def __init__(self, geom, dist, pos, frame, force):
        self.geom = np.asarray(geom, dtype=int).reshape(-1, 2)
        self.dist = np.asarray(dist)
        self.pos = np.asarray(pos).reshape(-1, 3)
        self.frame = np.asarray(frame).reshape(-1, 9)
        self.force = np.asarray(force).reshape(-1, 6)

    def __len__(self):
        return len(self.geom)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        return SimpleNamespace(
            geom=self.geom[index],
            geom1=int(self.geom[index, 0]),
            geom2=int(self.geom[index, 1]),
            dist=self.dist[index],
            pos=self.pos[index],
            frame=self.frame[index],
        )


@dataclass(frozen=True)
class PhysicsSample:
    model: object
    time: float
    qpos: np.ndarray
    qvel: np.ndarray
    qacc: np.ndarray
    ctrl: np.ndarray
    xpos: IndexedArray
    xmat: IndexedArray
    xipos: IndexedArray
    velocity: IndexedArray
    acceleration: IndexedArray
    site_xpos: IndexedArray
    geom_xpos: IndexedArray
    geom_xmat: IndexedArray
    contact: Contacts
    nefc: int = 0
    invalid: bool = False
    components: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=int))
    mean_support_forces: np.ndarray | None = None

    @property
    def ncon(self):
        return len(self.contact)

    @property
    def view(self):
        return SimpleNamespace(model=self.model, data=self)


def capture_sample(model, data, plan, *, time_s=None, components=(), warning_baseline=None):
    """Take an owned CPU sample using the same field and contact selection as GPU."""
    plan.validate(model)
    bodies, sites, geoms = map(lambda x: np.asarray(x, dtype=int), (plan.bodies, plan.sites, plan.geoms))
    velocities, accelerations = [], []
    mujoco.mj_rnePostConstraint(model, data)
    for body in bodies:
        velocity, acceleration = np.zeros(6), np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, int(body), velocity, 0)
        mujoco.mj_objectAcceleration(model, data, mujoco.mjtObj.mjOBJ_BODY, int(body), acceleration, 0)
        velocities.append(velocity)
        accelerations.append(acceleration)
    contacts = data.contact
    ids = range(data.ncon)
    if plan.contact_geoms:
        ids = np.flatnonzero(np.isin(contacts.geom[: data.ncon], plan.contact_geoms).any(axis=1))
    forces = np.zeros((len(ids), 6))
    for row, i in enumerate(ids):
        mujoco.mj_contactForce(model, data, i, forces[row])
    warning_ids = [int(getattr(mujoco.mjtWarning, name)) for name in ("mjWARN_CONTACTFULL", "mjWARN_CNSTRFULL")]
    warning = any(
        data.warning[i].number > (0 if warning_baseline is None else warning_baseline[i]) for i in warning_ids
    )
    return PhysicsSample(
        model,
        float(data.time if time_s is None else time_s),
        *(np.array(getattr(data, name), copy=True) for name in ("qpos", "qvel", "qacc", "ctrl")),
        IndexedArray(bodies, data.xpos[bodies].copy(), model.nbody),
        IndexedArray(bodies, data.xmat[bodies].copy(), model.nbody),
        IndexedArray(bodies, data.xipos[bodies].copy(), model.nbody),
        IndexedArray(bodies, np.asarray(velocities), model.nbody),
        IndexedArray(bodies, np.asarray(accelerations), model.nbody),
        IndexedArray(sites, data.site_xpos[sites].copy(), model.nsite),
        IndexedArray(geoms, data.geom_xpos[geoms].copy(), model.ngeom),
        IndexedArray(geoms, data.geom_xmat[geoms].copy(), model.ngeom),
        Contacts(
            contacts.geom[ids].copy(),
            contacts.dist[ids].copy(),
            contacts.pos[ids].copy(),
            contacts.frame[ids].copy(),
            forces,
        ),
        int(data.nefc),
        bool(warning or not all(np.isfinite(getattr(data, n)).all() for n in ("qpos", "qvel", "qacc"))),
        np.asarray(components, dtype=int).reshape(-1, 3).copy(),
    )


def contact_force(model, data, index, output):
    if isinstance(data, PhysicsSample):
        output[:] = data.contact.force[index]
    else:
        mujoco.mj_contactForce(model, data, index, output)


def body_velocity(model, data, body, output):
    if isinstance(data, PhysicsSample):
        output[:] = data.velocity[body]
    else:
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, int(body), output, 0)


def body_acceleration(model, data, body, output):
    if isinstance(data, PhysicsSample):
        output[:] = data.acceleration[body]
    else:
        mujoco.mj_rnePostConstraint(model, data)
        mujoco.mj_objectAcceleration(model, data, mujoco.mjtObj.mjOBJ_BODY, int(body), output, 0)


def contact_calibration(model, spec):
    """Resolve task-owned contact classes without mutating the authored model."""
    pairs, geoms = model.pair_solref.copy(), model.geom_solref.copy()
    for rule in spec.contact_rules:
        objects, partners = set(rule.objects), set(rule.partners)
        matched = set()
        for i, (a, b) in enumerate(zip(model.pair_geom1, model.pair_geom2)):
            if (a in objects and b in partners) or (b in objects and a in partners):
                pairs[i] = rule.solref
                matched.add(frozenset((int(a), int(b))))
        expected = {frozenset((a, b)) for a in objects for b in partners if a != b}
        if rule.require_all and not expected <= matched:
            raise ValueError(f"missing calibrated contact pairs: {expected - matched}")
    for ids, solref in spec.geom_solref:
        geoms[list(ids)] = solref
    return pairs, geoms
