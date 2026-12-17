# Repository guidelines

ShakeBench is the evaluation distribution. Keep benchmark tasks, licensed assets, the frozen state bank,
policy adapters, evaluation entry points and the two privileged reference controllers. Keep training,
teleoperation, data collection, local experiments, videos and datasets outside this repository.

## Boundaries

- Keep robosuite pinned and unmodified. Worktable timing and visibility hooks belong in
  `shakebench/environments/runtime.py`. New environments extend `ShakeBenchEnv`.
- `shakebench/oracles/` contains privileged reference agents. Normal policy evaluation must work without
  importing these modules. Only policy-safe observations may cross the external policy boundary.
- Shared behavior belongs in library modules, not scripts. Keep CLI help independent of simulation imports.
- The CUDA suite is the comparison protocol. CPU and asynchronous diagnostics are unscored.
  Do not mix reference controllers with learned policy results.
- Do not change the frozen manifest, physical assets, time budgets or task scoring under an existing version.
  Work on future releases in the development repository. Preserve attribution and source notices.

## Validation

Install with `python -m pip install -e ".[dev,gym]"`. Run the checks in the README and CI. For a refactor,
record the old and new revisions separately with `python tools/compare_rollouts.py record --out FILE`,
then `python tools/compare_rollouts.py diff BEFORE AFTER`. Test GPU changes on an NVIDIA device.
Use Python 3.10+, Black and isort. Full regression tests and audit reports stay in the local validation
workspace. Keep package smoke checks under `tools/`. Use short imperative commit subjects.
