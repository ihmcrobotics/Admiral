# Velocity Environment Configuration

This directory defines the manager-based velocity-tracking locomotion tasks. The main shared config is
`velocity_env_cfg.py`; robot-specific variants live under `config/<robot>/`.

## Run The Tasks

Run commands from the repository root.

Train Spot on the ship-deck terrain:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-ShipDeck-Spot-v0
```

Play a trained Spot ship-deck policy:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Velocity-ShipDeck-Spot-Play-v0
```

Run a smaller local smoke test:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-ShipDeck-Spot-v0 --num_envs 64
```

Other velocity task IDs include `Isaac-Velocity-Flat-Spot-v0`, `Isaac-Velocity-Rough-Unitree-Go2-v0`,
`Isaac-Velocity-Flat-Anymal-C-v0`, and `Isaac-Velocity-Rough-H1-v0`. Most training IDs have a matching `-Play-v0`
variant.

## Ship-Deck Simulation

`Isaac-Velocity-ShipDeck-Spot-v0` mixes normal locomotion terrain with moving ship-deck cells.

In `config/spot/flat_env_cfg.py`, `SPOT_SHIP_DECK_TERRAINS_CFG` generates an 8 m by 8 m grid of sub-terrains. The
grid contains flat ground, stairs, inverted stairs, boxes, rough height fields, slopes, and `ship_deck` cells. The
`ship_deck` cells are the final 20 percent of the terrain-type columns.

The `ship_deck` sub-terrain uses `MeshEmptyTerrainCfg`. That terrain still creates a valid mesh tile, but places it at
`floor_height=-10.0`, leaving the playable area empty. A separate kinematic `RigidObjectCfg` named `ship_deck` is placed
there instead.

The deck object is a collision-enabled 6 m by 6 m by 0.08 m cuboid at `{ENV_REGEX_NS}/ShipDeck`. It is scripted by the
`animate_ship_deck` event, which runs on reset and continuously during the episode:

- roll: `0.12` rad at `0.35` Hz
- pitch: `0.10` rad at `0.27` Hz
- yaw: `0.08` rad at `0.18` Hz
- phase offset: `0.23` per environment

Deck motion scales with terrain curriculum level, so harder rows rock more. Environments that are not assigned to a
ship-deck terrain type move their deck object down to `inactive_z=-100.0`.

## Main Config Pieces

`LocomotionVelocityRoughEnvCfg` combines the shared scene, commands, actions, observations, events, rewards,
terminations, and terrain curriculum.

Key defaults:

- `num_envs`: 4096
- `episode_length_s`: 20.0
- `sim.dt`: 0.005
- `decimation`: 4
- control interval: 0.02 s

Robot-specific configs typically override the robot asset, terrain, contact body patterns, reward weights, and Gym
registration.

## What Was Added

The ship-deck version adds three main pieces:

- a Spot task registration for `Isaac-Velocity-ShipDeck-Spot-v0` and `Isaac-Velocity-ShipDeck-Spot-Play-v0`;
- a mixed terrain config with `ship_deck` cells that reserve space for a moving platform;
- an `animate_ship_deck` event that drives the platform with scripted roll, pitch, and yaw.

For significant changes, start in these files:

- [config/spot/__init__.py](config/spot/__init__.py): change Gym task IDs or entry-point wiring.
- [config/spot/flat_env_cfg.py](config/spot/flat_env_cfg.py): change terrain proportions, deck dimensions, friction, curriculum behavior, or the
  roll/pitch/yaw amplitudes and frequencies passed to `animate_ship_deck`.
- [mdp/events.py](mdp/events.py): change how the deck motion is computed or how inactive decks are hidden.
- [source/isaaclab/isaaclab/terrains/trimesh/mesh_terrains.py](../../../../../../source/isaaclab/isaaclab/terrains/trimesh/mesh_terrains.py): change how `MeshEmptyTerrainCfg` creates the hidden
  placeholder terrain tile.
- [source/isaaclab/isaaclab/terrains/trimesh/mesh_terrains_cfg.py](../../../../../../source/isaaclab/isaaclab/terrains/trimesh/mesh_terrains_cfg.py): change the config fields exposed by
  `MeshEmptyTerrainCfg`, such as `floor_height`.
