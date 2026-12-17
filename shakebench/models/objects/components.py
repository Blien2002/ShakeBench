"""Backend-neutral state and parameters for reusable mechanical switches."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SwitchComponent:
    qpos_id: int
    toggle: bool
    low: float
    high: float
    spring_on: float
    spring_off: float
    spring_split: float = 0.0


def advance_switch(component, position, state):
    """Return (on, armed, flips) and spring target after one integration step."""
    on, armed, flips = map(int, state)
    if component.toggle:
        if not armed and position < component.low:
            on, armed, flips = 1 - on, 1, flips + 1
        elif armed and position > component.high:
            armed = 0
        spring = component.spring_on if on else component.spring_off
    else:
        if position >= component.high:
            on = 1
        elif position <= component.low:
            on = 0
        spring = component.spring_on if position >= component.spring_split else component.spring_off
    return (on, armed, flips), spring
