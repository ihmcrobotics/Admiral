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

Make changes in `core/spot.py` to change which spot model, and which policy is used

- **`SPOT_URL`** — which Spot USD model to load. Uncomment one of the three in the "ROBOT SELECTION" block.
    - `spot.usd` - legs only, included in Isaac Sim (default)
    - `spot_with_arm.usd` - Isaac's included armed robot
    - `/workspace/isaaclab/admiral_assets/robots/spot/spot_arm.usd` - the mschweig arm model but the materials are outdated so the robot appears white. Can be experimented with the armed policy. Also the DEFAULT_JOINTS (also in `spot.py`) needs to be uncommented.
- **`USE_LOCOMOTION_POLICY`** — default `True`. `True` drives Spot with the RL locomotion policy; `False` uses a fake base command and floats to goals.
- **Policy files** — not a separate setting. `Spot.initialize()` picks `policy_file_path`/`policy_env_path` automatically from `SPOT_URL` / whether it has an arm (legs-only → spot/ship_deck policy, arm → spot_with_arm/mschweig policy). Paths are hardcoded under `/workspace/isaaclab/admiral_assets/policies/`.

## Running a scenario

Scenario scripts (this directory) — combine `core` + `plugins` into a sim world. Currently:
- `spot_empty_world.py` Spot alone at the origin
- `spot_wrench_world.py` Spot + table + wrench, with the grasp plugin wired up

```
python3 path/to/scenario.py
```

e.g.

```
python3 admiral_assets/scripts/spot_empty_world.py
python3 admiral_assets/scripts/spot_wrench_world.py
```
