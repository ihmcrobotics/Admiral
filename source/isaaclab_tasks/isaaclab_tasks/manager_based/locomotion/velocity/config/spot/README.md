# Acknowledgment

We would like to acknowledge [The AI Institute](https://theaiinstitute.com/)'s efforts in developing
the Spot RL environment from the specifications provided by Boston Dynamics.
The team at The AI Institute trained, verified, and deployed the resulting policy on the Spot hardware.
They demonstrated its capability and reliability out in the real world.

The accompanying deployment code and access to Spot's low-level API is available with the [Spot RL
Researcher Kit](https://bostondynamics.com/reinforcement-learning-researcher-kit/).

# Spot Ship-Deck Teacher-Student Pipeline

This package provides Spot velocity-tracking tasks and a two-stage teacher-student training pipeline for the mixed
terrain and moving ship-deck environment. The first stage trains a privileged teacher with PPO. The second stage uses
online policy distillation to train a student from observations that include simulated sensor noise.

Run all commands below from the Isaac Lab repository root. Checkpoints under `logs/` are local training outputs and
are ignored by Git. Curated checkpoints intended for sharing belong under `pretrained_policies/`.

## Environments

- `Isaac-Velocity-Flat-Spot-v0`: Baseline Spot velocity task on flat and lightly rough generated terrain.
- `Isaac-Velocity-Flat-Spot-Play-v0`: Smaller play/debug variant of the flat task.
- `Isaac-Velocity-ShipDeck-Spot-v0`: PPO teacher task containing flat terrain, stairs, boxes, rough terrain, slopes,
  pillar hallways, trip hazards, and animated ship-deck tiles.
- `Isaac-Velocity-ShipDeck-Spot-Play-v0`: Smaller evaluation variant of the teacher task.
- `Isaac-Velocity-ShipDeck-Spot-Distill-v0`: Student-teacher distillation task with separate noisy student and clean
  teacher observation groups.
- `Isaac-Velocity-ShipDeck-Spot-Distill-Play-v0`: Smaller student evaluation variant with observation corruption and
  external pushes disabled.
- `Isaac-Velocity-Pillars-Spot-v0`: Dedicated pillar-hallway training task.
- `Isaac-Velocity-Pillars-Spot-Play-v0`: Smaller play/debug variant of the pillar task.

## Observation Modes

This document uses the following terms:

- **Perfect observations**: observation corruption is disabled. The policy receives exact simulator values.
- **Imperfect observations**: the configured uniform noise is applied to base velocity, projected gravity, joint
  state, and height-scan observations.

The teacher is trained with perfect observations. During distillation, the frozen teacher receives perfect
observations while the student receives imperfect observations. At play time, either checkpoint can be run with
either observation mode to compare sensitivity to sensor noise.

## Training

### 1. Train the PPO teacher

The teacher is trained with RSL-RL PPO on `Isaac-Velocity-ShipDeck-Spot-v0`. Its policy observations contain base
linear and angular velocity, projected gravity, velocity commands, joint positions and velocities, the previous
action, and a terrain height scan. The ship-deck scan combines ray-cast terrain heights with the animated deck surface.

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Velocity-ShipDeck-Spot-v0 \
  --headless
```

Teacher checkpoints are written under:

```text
logs/rsl_rl/spot_ship_deck/<teacher_run>/model_<iteration>.pt
```

Replay a selected teacher checkpoint with:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-ShipDeck-Spot-Play-v0 \
  --observation_mode perfect \
  --checkpoint logs/rsl_rl/spot_ship_deck/<teacher_run>/<teacher_checkpoint>
```

### 2. Distill the teacher into a student

The distillation environment computes two versions of the same observation set:

- `teacher`: clean proprioceptive observations and a clean terrain height scan.
- `student`: the same observation terms, including the height scan, with the configured observation noise enabled.

Both models are MLPs with hidden dimensions `[512, 256, 128]` and ELU activations. The teacher architecture matches
the PPO actor so its weights can be loaded from the PPO checkpoint. The teacher is frozen during distillation.

The student controls the simulated robot. At each student-visited state, the teacher produces a target action from its
clean observation group. The student is optimized using mean-squared action error:

```text
behavior_loss = MSE(student_action, teacher_action)
```

Because states are collected under the student policy and labeled online by the teacher, this is DAgger-style online
distillation. It is not classical persistent-dataset DAgger: RSL-RL clears the rollout storage after each update.

Start a new student from a selected teacher checkpoint:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Velocity-ShipDeck-Spot-Distill-v0 \
  --agent rsl_rl_distillation_cfg_entry_point \
  --teacher_experiment_name spot_ship_deck \
  --teacher_run <teacher_run> \
  --teacher_checkpoint <teacher_checkpoint> \
  --headless
```

The default distillation configuration uses 48 simulation steps per environment per iteration, two learning epochs,
an Adam learning rate of `1e-3`, a gradient sequence length of 24, MSE behavior loss, and gradient clipping at `1.0`.
Student checkpoints are saved every 50 iterations under:

```text
logs/rsl_rl/spot_ship_deck_distill/<student_run>/model_<iteration>.pt
```

### 3. Continue student training

A distillation checkpoint contains the student, teacher, optimizer, and iteration state. When resuming, use only the
student run and checkpoint. The original `--teacher_*` arguments are intentionally ignored because the teacher is
already stored in the distillation checkpoint.

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Velocity-ShipDeck-Spot-Distill-v0 \
  --agent rsl_rl_distillation_cfg_entry_point \
  --resume \
  --load_run <student_run> \
  --checkpoint <student_checkpoint> \
  --headless
```

### 4. Evaluate the student

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-ShipDeck-Spot-Distill-Play-v0 \
  --agent rsl_rl_distillation_cfg_entry_point \
  --observation_mode imperfect \
  --checkpoint logs/rsl_rl/spot_ship_deck_distill/<student_run>/<student_checkpoint>
```

## Evaluation Matrix

Use the play task that matches the checkpoint type. `--observation_mode` changes only the policy input quality; the
ship-deck motion and terrain remain active.

### Teacher with perfect observations

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-ShipDeck-Spot-Play-v0 \
  --checkpoint <teacher_checkpoint> \
  --observation_mode perfect
```

### Teacher with imperfect observations

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-ShipDeck-Spot-Play-v0 \
  --checkpoint <teacher_checkpoint> \
  --observation_mode imperfect
```

### Student with perfect observations

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-ShipDeck-Spot-Distill-Play-v0 \
  --agent rsl_rl_distillation_cfg_entry_point \
  --checkpoint <student_checkpoint> \
  --observation_mode perfect
```

### Student with imperfect observations

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-ShipDeck-Spot-Distill-Play-v0 \
  --agent rsl_rl_distillation_cfg_entry_point \
  --checkpoint <student_checkpoint> \
  --observation_mode imperfect
```

Add `--height_scan_debug_vis` to display the height-scan hits. The older
`--height_scan_noisy_debug_vis` flag remains as shorthand for imperfect observations plus noisy scan visualization.

For repeatable comparisons, use the same `--seed` and `--num_envs` for all four commands. The play configurations
disable external pushes by default; use the training task IDs instead of the `-Play-v0` IDs when evaluating with
training-time pushes and the full training scene.

## Monitoring and Checkpoint Selection

Use TensorBoard to monitor behavior loss, reward, velocity-tracking error, episode length, terrain curriculum, and
termination causes:

```bash
tensorboard --logdir logs/rsl_rl/spot_ship_deck_distill
```

Behavior loss should be interpreted together with closed-loop performance. A low imitation loss does not by itself
establish stable locomotion, obstacle traversal, or robustness to disturbances.

Do not commit an entire `logs/` directory. Select checkpoints using training curves, then replay candidates under all
four observation combinations and across several seeds. Keep the checkpoint, `params/agent.yaml`, `params/env.yaml`,
and a short manifest containing the source run, iteration, selection criteria, and known limitations.

## General Changes Made for This Pipeline

- Added mixed ship-deck terrain containing stairs, boxes, rough surfaces, slopes, pillar hallways, trip hazards, and
  animated deck tiles.
- Added Spot height-scan observations and a ship-deck-aware scan function that accounts for the moving deck surface.
- Added obstacle-aware rewards and penalties for body or leg contacts and commanded motion toward nearby obstacles.
- Added separate clean `teacher` and noise-enabled `student` observation groups while retaining the height scan for
  both policies.
- Added the Spot distillation runner configuration, including matching teacher and student network architectures and
  the MSE behavior-cloning optimizer settings.
- Registered dedicated ship-deck distillation training and play task IDs.
- Extended the RSL-RL training script with explicit teacher experiment, run, and checkpoint arguments and separate
  logic for starting a new distillation run versus resuming an existing student checkpoint.
- Added explicit perfect/imperfect observation modes and optional height-scan debug visualization.
- Increased the ship-deck PhysX GPU collision stack from 64 MiB to 128 MiB to prevent contact data from being dropped
  during large parallel training runs.
- Added smaller play configurations that disable observation corruption and external pushes for deterministic policy
  evaluation.
