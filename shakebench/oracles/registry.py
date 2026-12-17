"""Built-in privileged controllers, loaded only for the selected task."""

from importlib import import_module

ORDINARY = {
    "pick_place": "pick_place_oracle.PickPlaceOracle",
    "ring_on_peg": "ring_oracle.RingStackOracle",
    "push_t": "push_t_oracle.PushTOracle",
    "upright": "upright_oracle.UprightOracle",
    "panel_operation": "panel_oracle.PanelOracle",
    "stack_blocks": "stack_oracle.BlockStackOracle",
    "stack_bridge": "bridge_oracle.BridgeOracle",
    "cup_trap": "cup_trap_oracle.CupTrapOracle",
    "peg_pull": "peg_pull_oracle.PegPullOracle",
    "peg_push": "peg_push_oracle.PegPushOracle",
    "rail_return": "rail_return_oracle.RailReturnOracle",
    "edge_rescue": "edge_rescue_oracle.EdgeRescueOracle",
    "wine_rack": "wine_rack_oracle.WineRackOracle",
}
CUDA_FUTURE = {
    "peg_pull": "peg_pull_future_oracle.MJWarpPegPullFutureOracle",
    "peg_push": "peg_push_future_oracle.MJWarpPegPushFutureOracle",
    "panel_operation": "panel_future_oracle.MJWarpPanelFutureOracle",
    "cup_trap": "cup_trap_future_oracle.MJWarpCupTrapFutureOracle",
    "rail_return": "rail_return_future_oracle.MJWarpRailReturnFutureOracle",
    "edge_rescue": "edge_rescue_future_oracle.MJWarpEdgeRescueFutureOracle",
    "ring_on_peg": "ring_on_peg_future_oracle.MJWarpRingOnPegFutureOracle",
    "pick_place": "pick_place_future_oracle.ArrivalPickPlaceOracle",
    "push_t": "push_t_future_oracle.CudaPushTOracle",
    "upright": "upright_future_oracle.MJWarpUprightFutureOracle",
    "stack_blocks": "stack_blocks_future_oracle.MJWarpStackBlocksFutureOracle",
    "stack_bridge": "bridge_future_oracle.MJWarpBridgeFutureOracle",
    "wine_rack": "wine_rack_future_oracle.MJWarpWineRackFutureOracle",
}
ORACLES = {"ordinary": ORDINARY, "future": CUDA_FUTURE}


def oracle_class(kind, task):
    from shakebench.environments.registry import canonical_task_name

    module, name = ORACLES[kind][canonical_task_name(task)].split(".")
    return getattr(import_module(f"shakebench.oracles.{kind}.{module}"), name)
