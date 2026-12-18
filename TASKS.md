# ShakeBench task gallery

[Overview](README.md) · [Evaluation](README.md#evaluation) · [Scoring](README.md#scoring)

Each image shows a frozen S1 start through the policy's main camera. Click a task name for its environment and success checks. Use the task ID with `--task`. In the results, the task ID and variant form a single key such as `pick_place/apple`.

## Grasp and place

| Main camera | Task and ID | Goal and scoring variants |
|:---:|---|---|
| <img src="media/tasks/pick_place.png" width="148" alt="Apple and target crate"> | [PickPlace](shakebench/environments/pick_place.py)<br>`pick_place` | Pick up the object, move it into the crate and release it.<br><br>`mug` · `apple` · `can` |
| <img src="media/tasks/upright.png" width="148" alt="Tall serum box lying on its side"> | [Upright](shakebench/environments/upright.py)<br>`upright` | Stand the fallen object upright. The tall serum box uses the ID `boxed_drink`.<br><br>`mug` · `wine_bottle` · `boxed_drink` · `tomato_soup_can` |
| <img src="media/tasks/wine_rack.png" width="148" alt="Bottle beside the rack"> | [WineRack](shakebench/environments/wine_rack.py)<br>`wine_rack` | Place the bottle in the requested slot with its neck pointing away from the robot base.<br><br>`wine_3` |

## Sustained contact

| Main camera | Task and ID | Goal and scoring variants |
|:---:|---|---|
| <img src="media/tasks/push_t.png" width="148" alt="Wooden T and dark T-shaped target"> | [Push-T](shakebench/environments/push_t.py)<br>`push_t` | Push the wooden T onto the target without lifting it. Both target poses share one score.<br><br>`default` |
| <img src="media/tasks/peg_pull.png" width="148" alt="Hook and wooden pedestal"> | [PegPull](shakebench/environments/peg_pull.py)<br>`peg_pull` | Pull the pedestal into the green circle with the hook. Disengage the hook and leave the pedestal upright.<br><br>`default` |
| <img src="media/tasks/peg_push.png" width="148" alt="Pusher and upright peg"> | [PegPush](shakebench/environments/peg_push.py)<br>`peg_push` | Grasp the pusher by its handle and push the peg until its entire base sits inside the far circle.<br><br>`default` |
| <img src="media/tasks/rail_return.png" width="148" alt="Red locomotive and blue wagon on a track"> | [RailReturn](shakebench/environments/rail_return.py)<br>`rail_return` | Tow the wagon to its station using the locomotive. Keep the train on the rails and avoid direct contact with the wagon.<br><br>`default` |

## Assembly

| Main camera | Task and ID | Goal and scoring variants |
|:---:|---|---|
| <img src="media/tasks/stack_bridge.png" width="148" alt="Green support, blue support and yellow arch"> | [StackBridge](shakebench/environments/stack_bridge.py)<br>`stack_bridge` | Move the loose green support to the marked square. Place the arch across both supports and release it. Each foot must stay aligned with its own support as the table moves.<br><br>`default` |
| <img src="media/tasks/stack_blocks.png" width="148" alt="Three colored blocks"> | [StackBlocks](shakebench/environments/stack_blocks.py)<br>`stack_blocks` | Stack the green block on the blue one, then place the yellow block on top.<br><br>`plain` |
| <img src="media/tasks/ring_on_peg.png" width="148" alt="Two rings and a wooden peg"> | [RingOnPeg](shakebench/environments/ring_on_peg.py)<br>`ring_on_peg` | Fit the large blue ring onto the peg first, followed by the small yellow ring.<br><br>`default` |

## Interception

| Main camera | Task and ID | Goal and scoring variants |
|:---:|---|---|
| <img src="media/tasks/edge_rescue.png" width="148" alt="Tennis ball near the edge and a green safe zone"> | [EdgeRescue](shakebench/environments/edge_rescue.py)<br>`edge_rescue` | Push the object back into the green safe zone and keep it there.<br><br>`tennis_ball` · `tomato_soup_can` · `apple` |
| <img src="media/tasks/cup_trap.png" width="148" alt="Inverted cup and a tennis ball"> | [CupTrap](shakebench/environments/cup_trap.py)<br>`cup_trap` | Cover the moving object with the inverted cup, release the cup and withdraw the arm.<br><br>`ping_pong` · `tennis_ball` · `walnut_7` |

## Sequential control

| Main camera | Task and ID | Goal and scoring variants |
|:---:|---|---|
| <img src="media/tasks/panel_operation.png" width="148" alt="Control panel with a button, lever and knob"> | [PanelOperation](shakebench/environments/panel_operation.py)<br>`panel_operation` | Follow two instructions in order without changing a non-target control. The second instruction appears after the first succeeds. The pair of controls defines the variant.<br><br>`button_lever` · `button_knob` · `lever_knob` |

[Back to evaluation](README.md#evaluation) · [Frozen state manifest](shakebench/models/assets/eval_states/manifest.json)
