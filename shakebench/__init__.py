"""Evaluation tools for robot manipulation on a moving worktable."""

from importlib import import_module

__version__ = "2.0.0rc1"
_TASKS = {
    "CupTrap": "cup_trap",
    "EdgeRescue": "edge_rescue",
    "PanelOperation": "panel_operation",
    "PegPull": "peg_pull",
    "PegPush": "peg_push",
    "PickPlace": "pick_place",
    "PushT": "push_t",
    "RailReturn": "rail_return",
    "RingOnPeg": "ring_on_peg",
    "StackBlocks": "stack_blocks",
    "StackBridge": "stack_bridge",
    "Upright": "upright",
    "WineRack": "wine_rack",
}
__all__ = ["make", "ShakeBenchTaskEnv", "ShakeBenchArena", *_TASKS]


def __getattr__(name):
    if name in _TASKS:
        return getattr(import_module(f"shakebench.environments.{_TASKS[name]}"), name)
    if name == "ShakeBenchTaskEnv":
        from shakebench.utils.evaluation.rollout import ShakeBenchTaskEnv

        return ShakeBenchTaskEnv
    if name == "ShakeBenchArena":
        from shakebench.models.arenas import ShakeBenchArena

        return ShakeBenchArena
    raise AttributeError(name)


def make(env_name, *args, **kwargs):
    """Construct a ShakeBench task by class name, e.g. StackBridge."""
    if env_name in _TASKS:
        return __getattr__(env_name)(*args, **kwargs)
    from robosuite.environments.base import make as upstream_make

    return upstream_make(env_name, *args, **kwargs)
