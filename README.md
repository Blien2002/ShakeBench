<div align="center">

# ShakeBench

**Can a robot finish the job while the work surface keeps moving?**

[Quick start](#quick-start) · [Tasks](#tasks) · [Motion](#motion) · [Evaluate a policy](#evaluate-a-policy) · [Scoring](#scoring) · [Reference controllers](#reference-controllers)

![ShakeBench v1 — a fixed Panda beside a driven worktable, with two supports and an arch for StackBridge](media/stack-bridge.jpg)

**13 environments** · **24 scoring variants** · **4 motion scenarios** · **2,488 frozen episodes**

</div>

ShakeBench evaluates tabletop manipulation under persistent external motion. A Panda is fixed to the foundation beside a driven platform. The table moves beneath the gripper, and objects can slide, roll, tip or lose contact with their supports. A placement that looked right at release can fail while the robot is reaching for the next piece.

The policy gets two RGB views, proprioception, a task instruction and a time-stamped table IMU stream. It acts at **20 Hz**. Physics runs at **5 kHz**. The same task definitions serve a synchronous CUDA benchmark and two CPU diagnostics.

| Push-T | Ring on Peg | Panel Operation | Wine Rack |
|:--:|:--:|:--:|:--:|
| ![T block and target](media/push_t-default.jpg) | ![Two rings and a peg](media/ring_on_peg-default.jpg) | ![Button, lever and knob](media/panel_operation-button_knob.jpg) | ![Bottle and wooden rack](media/wine_rack-wine_3.jpg) |
| Maintain contact | Assemble in order | Follow two instructions | Reorient and place |

These images are MuJoCo renders of packaged starting states. The wide scene view above shows the physical setup. The official policy receives square images from the task and wrist cameras.

## Quick start

Use Linux and Python 3.10 for the tested setup. You need Git and access to this repository. The installation pins [upstream robosuite](https://github.com/ARISE-Initiative/robosuite/tree/5ce6643f3092639d08f7b0f90ed1c6a84f50552c) and MuJoCo 3.9.0. A clean virtual environment avoids conflicts with other robosuite installations.

```bash
git clone --branch v1.0.0 https://github.com/Blien2002/ShakeBench.git
cd ShakeBench
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

**Check the release without a GPU or model.** The first command validates all state files, their hashes, IDs, scenarios and variant membership. The second runs two control steps with a zero-action policy.

```bash
MUJOCO_GL=disable python -m shakebench.scripts.inspect_suite
MUJOCO_GL=disable python -m shakebench.scripts.diagnose \
  --task stack_bridge --scenario S1 --index 0 --steps 2
```

Expect **13 tasks, 24 variants, 2488 episodes**. The diagnostic normally stops with `horizon_exhausted` and `scoreable: false`. It checks the installation and does not measure policy skill. No demonstrations or model weights are needed.

<details>
<summary>Install from the release wheel</summary>

Download the wheel from [Benchmark v1](https://github.com/Blien2002/ShakeBench/releases/tag/v1.0.0). Run the following inside a fresh environment. Git is still required to install the pinned upstream dependency.

```bash
python -m pip install ./shakebench-1.0.0-py3-none-any.whl
```

For GPU dependencies, use `python -m pip install './shakebench-1.0.0-py3-none-any.whl[gpu]'`. The commands under `tools/` are available from the source checkout.

</details>

## Choose a protocol

| Entry point | Physics | Inference and observations | Use |
|---|---|---|---|
| `evaluate suite --policy` | MJWarp on NVIDIA CUDA | Physics pauses during inference. Two RGB cameras, state, instruction and IMU. One new action per tick. | **Official policy track** |
| `evaluate suite --oracle` | MJWarp on NVIDIA CUDA | Privileged simulator information. Optional headless mode. | Separate expert reference |
| `diagnose` | CPU MuJoCo | Synchronous. Contract fields or cameras. | Single-state debugging and static controls |
| `evaluate_async` | CPU MuJoCo | A spawned process predicts chunks while physics advances. | Latency and queue diagnostics |

Keep results from different protocols separate. CPU and GPU contact solvers can produce different manipulation outcomes from the same start. EGL supplies offscreen rendering. The official camera path uses MuJoCo rendering with the state of each MJWarp world.

## Tasks

Each row gives the full count **across all four motion scenarios**. Step limits are measured at 20 Hz. Equivalent orientations, contact constraints and release conditions are defined by the linked task code. The [budget table](shakebench/utils/evaluation/benchmark.py) is shared across controllers.

| Task ID | Goal | Scoring variants and step limits | Episodes |
|---|---|---|---:|
| [`pick_place`](shakebench/environments/pick_place.py) | Lift the object into the crate and release it | mug 380 · apple 380 · can 370 | 300 |
| [`ring_on_peg`](shakebench/environments/ring_on_peg.py) | Place the large ring before the small one | default 540 | 100 |
| [`push_t`](shakebench/environments/push_t.py) | Push the T onto its target without lifting it | default 1,020 · two target poses | 200 |
| [`cup_trap`](shakebench/environments/cup_trap.py) | Cover the moving object with an inverted cup and withdraw | ping_pong 380 · tennis_ball 380 · walnut_7 390 | 300 |
| [`rail_return`](shakebench/environments/rail_return.py) | Tow the wagon to its station using the locomotive | default 580 | 100 |
| [`stack_blocks`](shakebench/environments/stack_blocks.py) | Stack green on blue, then yellow on green | plain 560 | 100 |
| [`edge_rescue`](shakebench/environments/edge_rescue.py) | Move an object away from the edge into the safe zone | tennis_ball 350 · tomato_soup_can 460 · apple 390 | 300 |
| [`stack_bridge`](shakebench/environments/stack_bridge.py) | Adjust the loose support, then seat and release the arch | default 500 | 100 |
| [`peg_pull`](shakebench/environments/peg_pull.py) | Use the hook to pull the pedestal into the circle | default 500 | 100 |
| [`peg_push`](shakebench/environments/peg_push.py) | Use the pusher to move the peg to the far circle | default 570 | 100 |
| [`panel_operation`](shakebench/environments/panel_operation.py) | Complete both instructions without changing another control | button_lever 360 · button_knob 580 · lever_knob 650 | 288 |
| [`upright`](shakebench/environments/upright.py) | Stand the fallen object upright | mug 370 · wine_bottle 540 · boxed_drink 390 · tomato_soup_can 320 | 400 |
| [`wine_rack`](shakebench/environments/wine_rack.py) | Place a glass bottle in the assigned rack slot | wine_3 440 | 100 |
| **Total** | **13 environments** | **24 scoring variants** | **2,488** |

- **Panel Operation** shows only the current instruction. The episode continues when the second instruction appears. Both steps must succeed. The report also includes first-step success and non-target violations.
- **StackBridge** requires a 0.5 s released hold with fixed foot-to-support pairing. Each foot must touch its own support at least once in every complete 100 ms window. The [full predicate](shakebench/environments/stack_bridge.py) also checks the target region, foot positions, tilt and clearance.
- **Upright** retains the ID `boxed_drink` for the tall serum box. The asset and the state file together specify the object.

## Motion

![Five seconds of commanded platform motion. S1 shows two-axis rotation, S2 three-axis acceleration, S3 horizontal displacement, and S4 alternating acceleration pulses.](media/scenarios.svg)

Example drive commands for seed 17, start time 0 and amplitude multiplier 1. Each plot has its own units and scale. The underside IMU measures the simulated table response with filtering, delay and noise.

| Scenario | Driving motion | What to look for |
|---|---|---|
| **S1** | Slow two-axis rocking with coordinated horizontal sway | Grasp alignment as the surface tilts |
| **S2** | Multi-frequency translation along three axes | Relative slip and drift between subgoals |
| **S3** | Horizontal orbital motion with seeded semi-axes | Phase error during sustained contact |
| **S4** | Alternating horizontal kicks with vertical shocks | Lost support and instability after release |

The [scenario recipes](shakebench/utils/vibration/vibration_scenarios.py) use synthetic line spectra. The worktable is [rigidly mounted](shakebench/models/assets/geometry.json) to the driven platform. The compliant mount parameters in the physics profile do not add an isolation stage in this scene.

Each scenario has 622 separately sampled starts. The same numeric index across scenarios can refer to different layouts. To compare a moving table with a stationary one, reuse the **same task, scenario and state ID** in CPU diagnostics and change only `--gamma`. For these scenarios, gamma scales amplitude. The official suite fixes it at 1.

## Evaluate a policy

### 1. Check CUDA and rendering

Use an NVIDIA CUDA driver and a working NVIDIA EGL installation. Run from the checkout after completing the quick start.

```bash
python -m pip install -e '.[gpu]'
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
python tools/check_cuda.py
```

The check executes two steps and validates both RGB views and the IMU window. It does not start a full benchmark run. The GPU extra pins MuJoCo Warp 3.9.0 and Warp 1.13.0 because the runner depends on version-specific kernels.

### 2. Implement the policy boundary

Save this minimal adapter as `my_policy.py` in the working directory. Replace the zero action with your model's prediction.

```python
import numpy as np


class Policy:
    chunk_size = 1

    def reset(self):
        pass

    def predict(self, observation):
        assert observation["observation.images.main"].shape == (256, 256, 3)
        assert observation["observation.table_imu_window"].shape == (10, 6)
        return np.zeros(7, dtype=np.float32)


def make_policy():
    return Policy()
```

| Field | Shape and type | Meaning |
|---|---|---|
| `observation.images.main`, `observation.images.wrist` | each `[256,256,3]` uint8 | RGB in height, width, channel order |
| `observation.state` | `[8]` float32 | Gripper position in the robot base frame (m), rotation vector (rad), two finger joint positions (m) |
| `observation.table_imu_window` | `[10,6]` float32 | 200 Hz specific force (m/s²) and angular velocity (rad/s), XYZ for each |
| `observation.table_imu_timestamps_s`, `observation.table_imu_dt_s` | `[10]` float64, `[1]` float32 | Sample times and spacing, in seconds |
| `task`, `timestamp` | string, `[1]` float32 | Current instruction and simulation time |

Return a finite `[7]` action or a nonempty `[K,7]` chunk in **[−1, 1]**. The first six values are normalized Cartesian position and rotation deltas for the robot-base operational-space controller. The seventh controls the gripper, with positive values closing and negative values opening. The official runner applies the first action only, then queries again after 50 ms of simulated time.

### 3. Run a subset, then the full suite

```bash
# All 100 StackBridge episodes. A subset is diagnostic.
python -m shakebench.scripts.evaluate suite --policy my_policy:make_policy \
  --task stack_bridge --output out/bridge.json

# All 2,488 episodes. Choose a fresh output path.
python -m shakebench.scripts.evaluate suite --policy my_policy:make_policy \
  --output out/policy.json
```

Use repeated `--policy-arg name=value` arguments for factory options. Arguments are recorded in result metadata, so keep secrets out of the command line. For multiple worlds, implement `predict_batch(observations, *, world_ids)`. Stateful batched policies also need `reset_batch(world_ids=...)` to keep histories independent. Start with the default single world.

[Pretrained checkpoint](shakebench/policies/pretrained.py) and [WebSocket](shakebench/policies/websocket.py) adapters are optional. The latter needs an external StarVLA-compatible client and sends images and language only. Use the Python factory interface for policies consuming the state or IMU.

## Scoring

A successful episode earns 1. Failure, timeout, task violation or policy error earns 0. An invalid simulation has a null score and blocks an official result. The task's own success and violation checks decide the outcome.

1. Compute the success rate of each scoring variant within a scenario.
2. Average the 24 variant rates equally within that scenario.
3. Average the four scenario scores equally.

For example, Push-T has 50 episodes per scenario and each panel pair has 24. Each variant has the same weight. Pooling all 2,488 outcomes would give a different metric.

```python
import json
from pathlib import Path

run = json.loads(Path("out/policy.json").read_text())
assert run["track"] == "policy" and run["complete"] and run["scoreable"]
assert len(run["episodes"]) == run["expected_episodes"] == 2488
for scenario, row in run["metrics"]["scenarios"].items():
    print(scenario, row["mean_success_rate"])
print("Overall", run["metrics"]["mean_success_rate"])
```

Report the tag, manifest digest, policy checkpoint, modalities, hardware, execution protocol, per-scenario scores and invalid counts. A controller-specific subset, missing task, unrendered expert run or incomplete run cannot be reported as the policy benchmark.

## CPU diagnostics

These commands use a single frozen episode. `--index` is zero-based within the selected task and scenario. Use `--state-id` instead to name an exact start. By default the diagnostic uses non-image contract fields, which can differ from the official policy inputs.

```bash
# Same initial layout and seed, with and without motion
MUJOCO_GL=disable python -m shakebench.scripts.diagnose \
  --task push_t --scenario S3 --index 0 --gamma 0 --steps 5
MUJOCO_GL=disable python -m shakebench.scripts.diagnose \
  --task push_t --scenario S3 --index 0 --gamma 1 --steps 5

# Separate inference process with the camera policy defined above
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python -m shakebench.scripts.evaluate_async \
  --task stack_bridge --scenario S4 --index 8 --observation-source cameras \
  --policy my_policy:make_policy --steps 10 --time-scale 20 --output out/async.json
```

The [async runner](shakebench/policies/async_policy.py) warms up on reset, predicts from the latest observation and discards expired actions. When no action is ready, it sends zero deltas. `--time-scale` is wall seconds per simulated second and scales inference delay accordingly. Inspect `timing_valid`, overruns, expired actions and fallback steps before interpreting results. CPU diagnostics never contribute to the official score.

## Reference controllers

[Ordinary and Future Oracles](shakebench/oracles/) cover all 13 tasks. They use privileged state. Future controllers can also query a passive forecast before robot influence and use feedback during interaction. Their control logic differs, so the success-rate gap alone cannot isolate the value of prediction.

```bash
# With the GPU extra installed
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
python tools/check_cuda.py --oracle ordinary
python tools/check_cuda.py --oracle future

# Example rendered reference evaluation
python -m shakebench.scripts.evaluate suite --oracle future \
  --task stack_bridge --output out/bridge-future.json
```

Oracle runs support `--resume` with a matching checkpoint. Use `--no-render` for an unscored CUDA diagnostic. Reference results carry the `privileged_reference` track. The policy path does not import the expert package.

## Reproducibility

| Frozen component | Source |
|---|---|
| Edition | [Benchmark v1 · v1.0.0](https://github.com/Blien2002/ShakeBench/releases/tag/v1.0.0) |
| Initial conditions | [52 state files and manifest](shakebench/models/assets/eval_states/) |
| Manifest SHA-256 | `41a698c6360f68a5cb86ae4b7a107b1fbfa0cc3a29a354f86bccfe63ee0ce2c8` |
| Physics | [Official profile](shakebench/models/assets/shakebench_official_physics.yaml) · [dependency pins](pyproject.toml) |
| Metrics | [Episode outcomes](shakebench/utils/evaluation/outcomes.py) · [variant weighting](shakebench/utils/evaluation/benchmark.py) |

To check the source distribution locally, install `.[dev,gym]` and run the following.

```bash
python tools/check_package.py cli
MUJOCO_GL=disable python tools/check_package.py imports
MUJOCO_GL=disable python -m shakebench.utils.core.runtime_verifier
python -m build --wheel
python tools/check_package.py wheel --wheel dist/shakebench-1.0.0-py3-none-any.whl
```

The [rollout comparison tool](tools/compare_rollouts.py) records short seeded CPU traces for one start per variant. It checks state, IMU and metrics. These checks do not establish identical trajectories across CPU and GPU backends.

### Migrating from the earlier evaluation snapshot

Use the v1 manifest, task IDs and CLI together. The active tool tasks are `peg_pull` and `peg_push`. Ring on Rail is outside this suite. The old task banks, calibration grid and scoring checkpoints are incompatible with v1. [Earlier training demonstrations](https://huggingface.co/datasets/Blien2002/ShakeBench) are separate from this evaluation release. Verify object assets, action units and split independence before reusing them.

### Attribution

If you use ShakeBench, cite [this repository](https://github.com/Blien2002/ShakeBench), the release tag and exact commit. The [code license](LICENSE) retains upstream attribution. Third-party assets have separate terms. See the source and license records for [RoboCasa](shakebench/models/assets/objects/robocasa/LICENSE.md), [YCB](shakebench/models/assets/objects/ycb_sim/LICENSE.md), [Google Scanned Objects](shakebench/models/assets/objects/gso/serum_box/LICENSE.md), [dm_control](shakebench/models/assets/objects/dm_control/tennis_ball/LICENSE), [control panel](shakebench/models/assets/objects/shakebench/control_panel/SOURCES.md) and [laboratory materials](shakebench/models/assets/textures/shakebench_lab_materials.md).
