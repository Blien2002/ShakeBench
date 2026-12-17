from robosuite.environments.base import REGISTERED_ENVS

from .base import ShakeBenchEnv
from .cup_trap import CupTrap
from .peg_pull import PegPull
from .panel_operation import PanelOperation
from .peg_push import PegPush
from .rail_return import RailReturn
from .stack_bridge import StackBridge

# Upstream registers subclasses by name. Keep its own PickPlace accessible.
_pick_place = REGISTERED_ENVS["PickPlace"]
from .pick_place import PickPlace

REGISTERED_ENVS["PickPlace"] = _pick_place
REGISTERED_ENVS.pop("ShakeBenchEnv", None)


__all__ = ["ShakeBenchEnv", "CupTrap", "PegPull", "PegPush", "PanelOperation", "RailReturn", "StackBridge", "PickPlace"]
