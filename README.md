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

> **Benchmark v2 release candidate · 2.0.0rc1.** This branch uses paired starts, new time budgets, English instruction set v2 and five executed actions per query. Report v1 and v2 results separately. The [original release](https://github.com/Blien2002/ShakeBench/releases/tag/v1.0.0) remains available.

## Quick start

Use Linux with Python 3.10, an NVIDIA GPU, CUDA drivers and NVIDIA EGL. The commands below create an environment, install ShakeBench and check both cameras and the IMU.

```bash
git clone --branch codex/benchmark-v2-paired https://github.com/Blien2002/ShakeBench.git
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

## Paired starts

Run these commands to check the installed state files and print episode counts and step limits without starting a simulation.

```bash
python -m shakebench.scripts.inspect_suite
python -m shakebench.scripts.inspect_suite --static
```

Each of 622 initial states appears once in every scenario with the same state ID, object and robot poses, and seeds. The official dynamic suite has 2,488 episodes across S1–S4. S0 runs the same 622 starts with zero excitation amplitude and is reported separately. Within a run, identify an episode by both scenario and state ID.

**Selection.** The [state manifest](shakebench/models/assets/eval_states_v3/manifest.json) uses schema version 3. Its SHA-256 is `8d63f060948b2455fe6bb158b5dfc8195232669c02e96b9df85219abb71ae2d6`. It keeps 523 starts from the [paired parent bank](shakebench/models/assets/eval_states/manifest.json) and replaces 99 in their original variant slots. The [exclusion log](shakebench/models/assets/eval_states_v3/excluded.json) records 80 expert failures, 14 cases needing extra steps and 8 leaning bottles. Reasons can overlap. Expert screening may favor starts that existing controllers can solve. WineRack has 12 upright and 13 lying bottles. The loader checks the parent, the [replacement log](shakebench/models/assets/eval_states_v3/replacements.json) and all five conditions.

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
    chunk_size = 5

    def reset(self):
        pass

    def predict(self, observation):
        return np.zeros((self.chunk_size, 7), dtype=np.float32)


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

Return a finite `[H, 7]` chunk with H at least K in **[−1, 1]**. The first six values are normalized position and rotation deltas in the robot base frame. The last value closes the gripper when positive and opens it when negative. The evaluator executes the first K actions in order, checking termination every 50 ms. With the default K = 5, the policy receives a fresh observation every 250 ms of simulated time. Panel instruction changes are visible at the next query. An optional `set_episode_seeds(seeds)` callback receives one integer per world based on the state ID and shared across conditions.

Use `reset()` to clear history at each new start. In PanelOperation, read `task` on every call because the instruction changes during the run. See the [policy interface](shakebench/utils/evaluation/policy.py) for factory arguments and batched inference.

</details>

Run the same task with your adapter, then omit `--task` for a full evaluation. Choose a new output file for each run.

```bash
python -m shakebench.scripts.evaluate suite --policy my_policy:make_policy \
  --task stack_bridge --output out/bridge-policy.json

python -m shakebench.scripts.evaluate suite --policy my_policy:make_policy \
  --output out/policy.json
```

### Static controls and diagnostics

```bash
python -m shakebench.scripts.evaluate suite --static --policy my_policy:make_policy \
  --task stack_bridge --record out/bridge-traces --output out/bridge-s0.json
```

Choose a fresh recording directory. The optional `--record` policy flag saves one NPZ per episode under the scenario name. Each file includes the initial state and the state after every action, with gripper poses in the base frame, finger joint positions in metres, and named rigid-body poses in world coordinates. `query_step` is zero-based. `predicted_prefix` holds the first K predicted actions at each valid query. `executed_action` holds the commands actually applied. Treat simulator poses as offline diagnostics only. Result rows also count gripper command sign changes.

Video recording is off by default. Add `--record-video` alongside `--record DIR` to save MP4s of failed episodes with the main and wrist views side by side at each policy query.

### Compact policy logs

Use `--eval-info FILE` to track progress without recording trajectories. With `--record DIR`, the default is `DIR/eval_info.json`. Use a fresh path separate from the full `--output` checkpoint. Both files refresh after each completed batch.

```bash
python -m shakebench.scripts.evaluate suite --policy my_policy:make_policy \
  --output out/run/result.json --eval-info out/run/eval_info.json
```

The report follows the [LeRobot evaluation](https://github.com/huggingface/lerobot/blob/main/src/lerobot/scripts/lerobot_eval.py) grouping convention with ShakeBench-specific fields.

- `overall` includes the dynamic scenarios on mixed runs. `per_group` reports each scenario separately, including S0 when present.
- `per_task` contains one entry per scenario and task. Under `metrics.per_episode`, match runs by `task_group` and `state_id`. The episode seed identifies the excitation. `run.policy_seed` is separate. Panel reports completed steps, first-step successes and both-step successes.
- `n_episodes` counts valid outcomes. `pc_success` is their success percentage (0–100). Invalid simulations have null success and a separate count. `n_pending` counts planned starts without a recorded outcome. `overall.eval_s` measures elapsed batch processing time, including setup in parallel workers.
- Use `official_mean_success_rate` (0–1) only for scoreable runs. It copies the existing variant-weighted score from the full result and is null otherwise.

External policies can use `--num-worlds` for compatible batches. Single-action models can use `--action-horizon 1` and return `[7]`. A delay of `--delay-ms 100` inserts two zero-action steps before the action stream. Delays must be nonnegative multiples of 50 ms. Nonstandard K, nonzero delay, S0 and subsets are unscored. The stepwise reference controllers support `--workers` and `--resume`. To resume, repeat the same oracle command with the original output path and append `--resume`. Completed failures are preserved.

### Experimental policy throughput

Use `--experimental-fast` for **unscored** diagnostics. The default suite still uses one world per batch. Fast mode defaults to 25 and groups compatible RailReturn layouts, with independent compiled transforms, inertial properties and cameras. Reduce `--num-worlds` if camera contexts or policy buffers exceed GPU memory.

```bash
python -m shakebench.scripts.evaluate suite --static --policy my_policy:make_policy \
  --task rail_return --experimental-fast --num-worlds 25 --output out/rail-fast.json
```

Fast mode skips host decoding, task samples and scoring for completed worlds. Those slots still participate in the shared physics launch. The output records the selected options in `experimental_fast` and always sets `scoreable` to `false`. The state bank, time limits, controller frequency and task success criteria stay fixed.

- `--merge-ring` also batches RingOnPeg layouts. Leave it off for separate ring worlds. In a 10-episode fixed-action test of the development snapshot, one RingOnPeg outcome changed. The discrepancy also occurred with a single world. Use the regular suite for comparisons.
- `--overlap` interleaves two independent batches when they fit within 16 combined worlds. Inference and host scoring run on separate workers while simulation and rendering stay on the main thread. Each batch waits for its own actions and scoring before advancing. This option can slow down some workloads.

Overlap and splitting requests above a policy's declared integer `capacity` require a stateless policy with `pipeline_safe = True` and no reset methods. When a policy implements `predict_batch`, the adapter keeps each active world's slot and episode seed within its capacity group. Implement `set_episode_seeds` for per-episode randomness. Run `python tools/check_cuda.py --experimental-fast` for a short CUDA check.

For a paired throughput study, the following command assigns three simulation workers to each of two GPUs. Each worker uses one distinct physical CPU core on Linux. A separate policy service on each GPU serializes inference requests from its workers. Device IDs must be visible to the parent process. Use a pipeline-safe policy and leave `--overlap` off.

```bash
python -m shakebench.scripts.evaluate suite --policy shakebench.policies.zero:make_policy \
  --experimental-fast --mixed-scenarios --devices 0 1 --processes-per-device 3 \
  --num-worlds 25 --task pick_place --output out/mixed-pick.json
```

`--mixed-scenarios` packs compatible S0–S4 conditions in start order. Each world retains its own excitation recipe and time budget. Static metrics are reported separately in `static_metrics`. Ring layouts remain separate unless explicitly merged. Each batch shares one offscreen renderer and uses each world's model to prepare its scene.

PickPlace can omit intermediate scoring only when a full control interval rules out released entry. The final sample is always evaluated. Other tasks retain their substep checks. Fast mode sizes contact and constraint buffers per task at 1.5 times measured peaks, rounded up. The contact limit also covers broad-phase pairs. A measured peak cannot guarantee a bound on unseen trajectories. A capacity overflow raises an error and requires a new run.

## Scoring

Success counts as 1. A timeout, task violation or policy error counts as 0. Each scenario score is the mean of its **24 variant success rates**. The overall score is the mean of the four scenario scores. For example, each Upright object contributes as much as Push-T, even though Push-T has two target poses. [Scoring code](shakebench/utils/evaluation/benchmark.py) · [Frozen states](shakebench/models/assets/eval_states_v3/manifest.json)

Use a full result with `track == "policy"`, `complete == true` and `scoreable == true`. A task subset is useful for development. An invalid simulation prevents an official score.

```python
import json
from pathlib import Path

run = json.loads(Path("out/policy.json").read_text())
assert run["benchmark_version"] == "2.0.0rc1"
assert run["action_horizon"] == 5 and run["delay_ms"] == 0
assert run["instruction_set"] == "shakebench.instructions.v2"
assert run["track"] == "policy" and run["complete"] and run["scoreable"]
for scenario, result in run["metrics"]["scenarios"].items():
    print(scenario, result["mean_success_rate"])
print("Overall", run["metrics"]["mean_success_rate"])
```

Report the package version, commit, manifest hash, instruction set, K, delay, checkpoint, input modalities and hardware alongside the four scenario scores and the overall score.

## Attribution

Cite [ShakeBench](https://github.com/Blien2002/ShakeBench) with the release tag and commit used for evaluation. ShakeBench builds on [robosuite](https://github.com/ARISE-Initiative/robosuite) and [MuJoCo](https://github.com/google-deepmind/mujoco). See the [code license](LICENSE).

<details>
<summary>Third-party asset licenses and sources</summary>

[RoboCasa](shakebench/models/assets/objects/robocasa/LICENSE.md) · [YCB](shakebench/models/assets/objects/ycb_sim/LICENSE.md) · [Google Scanned Objects](shakebench/models/assets/objects/gso/serum_box/LICENSE.md) · [dm_control](shakebench/models/assets/objects/dm_control/tennis_ball/LICENSE) · [Control panel](shakebench/models/assets/objects/shakebench/control_panel/SOURCES.md) · [Laboratory materials](shakebench/models/assets/textures/shakebench_lab_materials.md)

</details>
