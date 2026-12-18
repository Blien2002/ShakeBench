<div align="center">

# ShakeBench

**Can a robot finish the job while the work surface keeps moving?**

[Quick start](#quick-start) · [Task gallery](TASKS.md) · [Evaluation](#evaluation) · [Scoring](#scoring) · [Benchmark v1](https://github.com/Blien2002/ShakeBench/releases/tag/v1.0.0)

![A fixed Panda beside the moving StackBridge table. Five seconds of commanded roll, vertical acceleration, horizontal displacement and horizontal acceleration illustrate S1 through S4.](media/shakebench.png)

**13 environments** · **24 scoring variants** · **4 motion scenarios**

</div>

In **StackBridge**, the robot moves a loose support into place, reaches for the arch, and sets it across two supports. While the gripper is away, the loose support can slide. Even after a precise placement, the bridge has to stand on its own as the table keeps moving.

ShakeBench tests manipulation under persistent external motion. The Panda base stays fixed. A driven table transmits motion to objects through contact, so they can slide, roll, tip or lose support. At **20 Hz**, the policy receives two RGB views, proprioception, the current instruction and a window of **200 Hz** table IMU measurements.

<sub>The illustration uses the StackBridge scene with simplified surroundings and studio lighting. The curves show one commanded axis per scenario at seed 17. [Compare motion traces](media/scenarios.svg) · [See the policy camera](TASKS.md#assembly)</sub>

> **Instruction set v2** uses the v1 physics, states and scoring rules with revised English prompts. Use this branch with demonstrations labeled `shakebench.instructions.v2`. Report the instruction set alongside policy scores. For the original prompts, use [v1.0.0](https://github.com/Blien2002/ShakeBench/tree/v1.0.0).

## Quick start

Use Linux with Python 3.10, an NVIDIA GPU, CUDA drivers and NVIDIA EGL. The commands below create an environment, install ShakeBench and check both cameras and the IMU.

```bash
git clone --branch instructions-v2 https://github.com/Blien2002/ShakeBench.git
cd ShakeBench
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[gpu]'

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
python tools/check_cuda.py
```

Look for `OK: RGB policy`. This check runs a zero-action policy on a frozen StackBridge start. It needs no weights or training data.

## Tasks

| Skill | Environments | What can go wrong? |
|---|---|---|
| [Grasp and place](TASKS.md#grasp-and-place) | PickPlace, Upright, WineRack | The object shifts during the approach or tips after release. |
| [Sustained contact](TASKS.md#sustained-contact) | Push-T, PegPull, PegPush, RailReturn | The tool loses contact or the load drifts past its target. |
| [Assembly](TASKS.md#assembly) | StackBlocks, StackBridge, RingOnPeg | A part moves while the robot reaches for the next one. |
| [Interception](TASKS.md#interception) | EdgeRescue, CupTrap | A rolling object escapes the gripper's reach. |
| [Sequential control](TASKS.md#sequential-control) | PanelOperation | Reaching for one control changes another. |

[Browse all 24 variants](TASKS.md) with camera views, task IDs and goals. The skill groups above are for navigation. Each variant is scored under all four [motion scenarios](shakebench/utils/vibration/vibration_scenarios.py).

- **S1 · Rocking** couples two-axis tilt with horizontal sway.
- **S2 · Vibration** combines multiple frequencies along three translation axes.
- **S3 · Orbit** moves the table along a horizontal ellipse.
- **S4 · Impacts** alternates horizontal kicks with vertical shocks.

## Evaluation

Use `--policy` for your model or `--oracle` for a privileged reference. Both run on the same frozen suite with MuJoCo Warp on CUDA. Simulation pauses during inference.

**Try the built-in controller** on StackBridge from the repository root.

```bash
python -m shakebench.scripts.evaluate suite --oracle ordinary \
  --task stack_bridge --output out/bridge-oracle.json
```

The [ordinary oracle](shakebench/oracles/ordinary/) reads simulator state. Use `--oracle future` for a [controller](shakebench/oracles/future/) that can also forecast passive object motion. Both produce `privileged_reference` results. Report these separately from policy scores.

**Connect your policy.** Save this adapter as `my_policy.py` in the repository root. Replace the zero action with your model's prediction.

```python
import numpy as np


class Policy:
    chunk_size = 1

    def reset(self):
        pass

    def predict(self, observation):
        return np.zeros(7, dtype=np.float32)


def make_policy():
    return Policy()
```

<details>
<summary><strong>Observation fields and action convention</strong></summary>

| Field | Shape and type | Contents |
|---|---|---|
| `observation.images.main`, `observation.images.wrist` | each `[256, 256, 3]` uint8 | RGB, height × width × channels |
| `observation.state` | `[8]` float32 | Gripper position (m) and rotation vector (rad) in the robot base frame, then two finger joint positions (m) |
| `observation.table_imu_window` | `[10, 6]` float32 | XYZ specific force (m/s²) followed by XYZ angular velocity (rad/s) |
| `observation.table_imu_timestamps_s`, `observation.table_imu_dt_s` | `[10]` float64, `[1]` float32 | Sample times and spacing (s) |
| `task`, `timestamp` | string, `[1]` float32 | Current instruction and simulation time (s) |

Return a finite `[7]` action or a nonempty `[K, 7]` chunk in **[−1, 1]**. The first six values are normalized position and rotation deltas in the robot base frame. The last value closes the gripper when positive and opens it when negative. The evaluator executes the first action and queries the policy again after 50 ms of simulated time.

Use `reset()` to clear history at each new start. In PanelOperation, read `task` on every call because the instruction changes during the run. See the [policy interface](shakebench/utils/evaluation/policy.py) for factory arguments and batched inference.

</details>

Run the same task with your adapter, then omit `--task` for a full evaluation. Choose a new output file for each run.

```bash
python -m shakebench.scripts.evaluate suite --policy my_policy:make_policy \
  --task stack_bridge --output out/bridge-policy.json

python -m shakebench.scripts.evaluate suite --policy my_policy:make_policy \
  --output out/policy.json
```

## Scoring

Success counts as 1. A timeout, task violation or policy error counts as 0. Each scenario score is the mean of its **24 variant success rates**. The overall score is the mean of the four scenario scores. For example, each Upright object contributes as much as Push-T, even though Push-T has two target poses. [Scoring code](shakebench/utils/evaluation/benchmark.py) · [Frozen states](shakebench/models/assets/eval_states/manifest.json)

Use a full result with `track == "policy"`, `complete == true` and `scoreable == true`. A task subset is useful for development. An invalid simulation prevents an official score.

```python
import json
from pathlib import Path

run = json.loads(Path("out/policy.json").read_text())
assert run["instruction_set"] == "shakebench.instructions.v2"
assert run["track"] == "policy" and run["complete"] and run["scoreable"]
for scenario, result in run["metrics"]["scenarios"].items():
    print(scenario, result["mean_success_rate"])
print("Overall", run["metrics"]["mean_success_rate"])
```

Report the [release](https://github.com/Blien2002/ShakeBench/releases/tag/v1.0.0), manifest hash, checkpoint, input modalities and hardware alongside the four scenario scores and the overall score.

## Attribution

Cite [ShakeBench](https://github.com/Blien2002/ShakeBench) with the release tag and commit used for evaluation. ShakeBench builds on [robosuite](https://github.com/ARISE-Initiative/robosuite) and [MuJoCo](https://github.com/google-deepmind/mujoco). See the [code license](LICENSE).

<details>
<summary>Third-party asset licenses and sources</summary>

[RoboCasa](shakebench/models/assets/objects/robocasa/LICENSE.md) · [YCB](shakebench/models/assets/objects/ycb_sim/LICENSE.md) · [Google Scanned Objects](shakebench/models/assets/objects/gso/serum_box/LICENSE.md) · [dm_control](shakebench/models/assets/objects/dm_control/tennis_ball/LICENSE) · [Control panel](shakebench/models/assets/objects/shakebench/control_panel/SOURCES.md) · [Laboratory materials](shakebench/models/assets/textures/shakebench_lab_materials.md)

</details>
