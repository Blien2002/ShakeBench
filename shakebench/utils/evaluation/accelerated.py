"""Opt-in scheduling for unscored policy diagnostics. Keep all CUDA and EGL simulation calls on the main thread."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from itertools import islice


def check_policy(policy, width, overlap):
    capacity = getattr(policy, "capacity", width)
    if not isinstance(capacity, int) or capacity < 1:
        raise ValueError("policy.capacity must be a positive integer")
    if capacity < width and not callable(getattr(policy, "predict_batch", None)):
        raise ValueError("splitting a policy batch requires predict_batch")
    if overlap or capacity < width:
        if not getattr(policy, "pipeline_safe", False) or any(
            callable(getattr(policy, method, None)) for method in ("reset", "reset_batch")
        ):
            raise ValueError("overlap and capacity splitting require pipeline_safe=True and a stateless policy")


class BatchView:
    """Retain the original slot and seed of each world within a fixed-size model request."""

    def __init__(self, policy):
        self.policy = policy
        self.chunk_size = policy.chunk_size

    def set_episode_seeds(self, seeds):
        self.seeds = seeds

    def predict_batch(self, observations, *, world_ids):
        width = getattr(self.policy, "capacity", len(self.seeds))
        groups = {}
        for i, world in enumerate(world_ids):
            groups.setdefault(world // width, []).append(i)
        outputs = [None] * len(world_ids)
        seed = getattr(self.policy, "set_episode_seeds", None)
        for group, indices in groups.items():
            start = group * width
            if callable(seed):
                seed(self.seeds[start : start + width])
            result = self.policy.predict_batch(
                [observations[i] for i in indices], world_ids=[world_ids[i] - start for i in indices]
            )
            for i, chunk in zip(indices, result, strict=True):
                outputs[i] = chunk
        return outputs


def run_jobs(jobs, policy, *, overlap):
    """Interleave at most two independent simulations. Only one worker uses the policy transport."""
    from shakebench.utils.evaluation.policy import batch_steps, run_batch

    jobs = iter(jobs)
    with ExitStack() as pools:
        if overlap:
            predictor = pools.enter_context(ThreadPoolExecutor(1, thread_name_prefix="policy"))
            scorer = pools.enter_context(ThreadPoolExecutor(1, thread_name_prefix="score"))
        while pair := list(islice(jobs, 2 if overlap else 1)):
            # Two simultaneous sets of cameras can exhaust a 24 GiB card.
            parallel = len(pair) == 2 and sum(len(s) for _, _, s, _ in pair) <= 16
            with ExitStack() as streams:
                pending = []
                for scenario, task, states, args in pair:
                    client = policy
                    if callable(getattr(policy, "predict_batch", None)) and (
                        parallel or getattr(policy, "capacity", len(states)) < len(states)
                    ):
                        client = BatchView(policy)
                    if not parallel:
                        yield scenario, task, states, run_batch(client, states, args=args, policy_id=args.policy)
                        continue
                    stream = batch_steps(client, states, args=args, policy_id=args.policy, pools=(predictor, scorer))
                    pending.append((scenario, task, states, streams.enter_context(closing(stream))))
                while pending:
                    scenario, task, states, stream = pending.pop(0)
                    try:
                        next(stream)
                    except StopIteration as done:
                        yield scenario, task, states, done.value
                    else:
                        pending.append((scenario, task, states, stream))
