"""Pinned physics processes sharing one inference service per GPU."""

import multiprocessing as mp
import os
import queue
from contextlib import contextmanager
from multiprocessing.connection import wait
from pathlib import Path


def physical_cores():
    """Return one allowed logical CPU per physical core, honoring Linux cpusets."""
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        cores.setdefault(path.read_text().strip(), cpu)
    return list(cores.values())


def worker_layout(devices, count):
    if not devices or len(set(devices)) != len(devices) or count not in range(1, 5):
        raise ValueError("expected distinct devices and one to four workers per GPU")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not set(devices).issubset(visible.split(",")):
        raise ValueError("--devices must use IDs in CUDA_VISIBLE_DEVICES")
    cpus = physical_cores()
    if len(devices) * count > len(cpus):
        raise ValueError("not enough distinct physical cores for all simulation workers")
    return [(device, cpus[i :: len(devices)][:count]) for i, device in enumerate(devices)]


@contextmanager
def placement(device, core=None):
    """Set affinity and visibility before spawn so imported libraries inherit both."""
    old = os.environ.get("CUDA_VISIBLE_DEVICES")
    affinity = os.sched_getaffinity(0)
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = device
        if core is not None:
            os.sched_setaffinity(0, {core})
        yield
    finally:
        os.sched_setaffinity(0, affinity)
        if old is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = old


class _Client:
    def __init__(self, pipe):
        self.pipe = pipe
        self.chunk_size = pipe.recv()

    def set_episode_seeds(self, seeds):
        self.pipe.send(("start", seeds))

    def predict_batch(self, observations, *, world_ids):
        self.pipe.send(("predict", (observations, world_ids)))
        return self.pipe.recv()


def _serve(args, pipes):
    from shakebench.utils.evaluation import policy
    from shakebench.utils.evaluation.accelerated import BatchView, check_policy

    model = policy.build_policy(
        policy.load_policy_factory(args.policy),
        arguments=policy.parse_policy_args(args.policy_arg),
        inference_timeout_s=None,
    )
    clients = {}
    try:
        check_policy(model, args.num_worlds, True)
        if model.chunk_size < args.action_horizon:
            raise ValueError("policy chunk is too short")
        for pipe in pipes:
            pipe.send(model.chunk_size)
        while pipes:
            for pipe in wait(pipes):
                op, data = pipe.recv()
                if op == "close":
                    clients.pop(pipe, None)
                    pipes.remove(pipe)
                    pipe.close()
                elif op == "start":
                    if callable(getattr(model, "for_batch", None)):
                        clients[pipe] = model.for_batch(data)
                    elif callable(getattr(model, "predict_batch", None)):
                        clients[pipe] = BatchView(model)
                        clients[pipe].set_episode_seeds(data)
                    elif hasattr(model, "set_episode_seeds"):
                        raise ValueError("seeded multi-process policies need predict_batch")
                    else:
                        clients[pipe] = model
                else:
                    inputs, active = data
                    client = clients[pipe]
                    if callable(getattr(client, "predict_batch", None)):
                        pipe.send(client.predict_batch(inputs, world_ids=active))
                    else:
                        pipe.send([client.predict(obs) for obs in inputs])
    finally:
        if callable(getattr(model, "close", None)):
            model.close()


def _worker(pipe, work, results, core):
    from shakebench.utils.evaluation import policy
    from shakebench.utils.evaluation.device import configure_device

    if os.sched_getaffinity(0) != {core}:
        raise RuntimeError("worker affinity changed")
    client = _Client(pipe)
    device, egl = configure_device("cuda:0")
    try:
        while True:
            item = work.get()
            if item is None:
                break
            index, states, args = item
            args.device = "cuda:0"
            rows = policy.run_batch(client, states, args=args, policy_id=args.policy)
            for row in rows:
                row.update(cuda_uuid=str(device.uuid), egl_device_id=egl, worker_cpu=core, worker_pid=os.getpid())
            results.put((index, rows))
    finally:
        pipe.send(("close", None))
        pipe.close()


def distribute(args, jobs):
    """Run longest batches first, with the parent as sole writer of the result file."""
    jobs = list(jobs)
    layout = worker_layout(args.devices, args.processes_per_device)
    ctx = mp.get_context("spawn")
    work, results = ctx.Queue(), ctx.Queue()
    processes = []

    def start(target, *params):
        child = ctx.Process(target=target, args=params)
        child.start()
        processes.append(child)

    try:
        for device, cores in layout:
            pairs = [ctx.Pipe() for _ in cores]
            with placement(device):
                start(_serve, args, [p[0] for p in pairs])
            for core, (parent, client) in zip(cores, pairs, strict=True):
                with placement(device, core):
                    start(_worker, client, work, results, core)
                parent.close()
                client.close()
        for i in sorted(range(len(jobs)), key=lambda i: -jobs[i][3].horizon_steps):
            _, _, states, opts = jobs[i]
            work.put((i, states, opts))
        for _ in range(len(layout) * args.processes_per_device):
            work.put(None)
        pending = set(range(len(jobs)))
        while pending:
            for p in processes:
                if p.exitcode not in (None, 0):
                    raise RuntimeError(f"evaluation subprocess {p.pid} exited {p.exitcode}")
            try:
                i, rows = results.get(timeout=2)
            except queue.Empty:
                if not any(p.is_alive() for p in processes):
                    raise RuntimeError("workers exited without all results")
                continue
            pending.remove(i)
            scene, task, states, _ = jobs[i]
            yield scene, task, states, rows
        for p in processes:
            p.join(timeout=60)
            if p.exitcode != 0:
                raise RuntimeError(f"evaluation subprocess {p.pid} failed to exit cleanly")
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
        for p in processes:
            p.join(timeout=10)
        for q in (work, results):
            q.cancel_join_thread()
            q.close()
