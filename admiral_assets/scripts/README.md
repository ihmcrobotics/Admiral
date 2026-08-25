# Scripts

Isaac Sim standalone scripts for running Spot, bridged to ROS2.

## Structure

- `core`/
    - `boot.py` (SimulationApp + ros2.bridge extension enable, must be
  imported first in any scenario)
    - `world.py` (generic World/ground-plane
  setup)
    - `spot.py` (`Spot` class: robot prim, locomotion policy, joint init,
  camera + ROS2 wiring)
- `plugins/` — attachable capabilities
    - `cameras.py`
    - `ros2.py`
    - `grasp.py`
- `spot_utils/` — general helpers
    - `transforms.py` (quaternion math)

## Setting Up a Sim

Scenario scripts accept CLI args (see below) to pick the Spot model and policy — no source edits needed for the common cases.

| Arg | Type | Default | Description |
|---|---|---|---|
| `--policy` | `ihmc` \| `default` \| `arm` | `ihmc` | Which locomotion policy/env files to load. `ihmc` — IHMC's ship deck policy; `default` — the default trained Spot policy (both trained on the `legs` model); `arm` — the mschweig arm policy (trained on the `arm` model). Ignored entirely when `--floating` is set, since no policy gets loaded. |
| `--model` | `legs` \| `arm` | derived from `--policy` | Which Spot USD model to load. Defaults to whichever model `--policy` was trained against, so you normally don't need to pass it. `arm` isn't a single fixed USD path — it only loads `admiral_assets/robots/spot/spot_arm.usd` (the mschweig model) when `--policy arm` is actually driving the robot (i.e. `--floating` is *not* set); every other case (any other policy, or `--floating` at all, even with `--policy arm`) loads Isaac Sim's included `spot_with_arm.usd` instead, since the mschweig model's pose is only valid under its own policy's active control — held statically (floating, or under a mismatched policy) it collapses into an invalid pose. Model/policy mismatches (e.g. `--model legs --policy arm`) are only rejected when the locomotion policy is actually active — under `--floating` any combo is allowed. |
| `--floating` | flag | `False` | Disables the RL locomotion policy; Spot becomes a floating articulation driven by a fake base command instead of walking. With no policy to hold balance, the base is pinned in place every physics step after an initial settle — otherwise arm motion (e.g. from live joint commands) has nothing to react against and can flip the robot. |

The name→path mappings live in `core/spot.py` as `_model_usd_path()`, `POLICY_PATHS`, and `POLICY_MODEL` (which model each policy expects) if you need to add a new pairing. Passing `usd_path=` directly to `Spot(...)` still overrides the model lookup entirely, for one-off experiments.

## Running a scenario

Scenario scripts (this directory) — combine `core` + `plugins` into a sim world. Currently:
- `spot_empty_world.py` Spot alone at the origin
- `spot_wrench_world.py` Spot + table + wrench, with the grasp plugin wired up

```
python3 path/to/scenario.py [--policy {ihmc,default,arm}] [--model {legs,arm}] [--floating]
```
NOTE: `--model arm --policy arm` is not yet implemented and cannot be run

e.g.

```
# legs-only Spot, walking via IHMC's ship deck policy (all defaults)
python3 admiral_assets/scripts/spot_empty_world.py

# legs-only Spot, walking via the default trained policy
python3 admiral_assets/scripts/spot_empty_world.py --policy default

# arm-equipped Spot + wrench/table, walking + grasping via the mschweig policy
python3 admiral_assets/scripts/spot_wrench_world.py --policy arm

# legs-only Spot, floating (no locomotion policy, driven by cmd_vel)
python3 admiral_assets/scripts/spot_empty_world.py --floating

# arm-equipped Spot, floating -- always loads Isaac Sim's generic spot_with_arm.usd,
# even with --policy arm, since the mschweig model needs its own policy actively driving it
python3 admiral_assets/scripts/spot_empty_world.py --floating --model arm
```
