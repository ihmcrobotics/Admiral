# Curated Spot Ship-Deck Policies

This directory contains selected checkpoints for the Spot ship-deck teacher-student pipeline. Git LFS stores the
checkpoint binaries.

## Included Checkpoints

| Policy | Checkpoint | Source run | Selection |
| --- | --- | --- | --- |
| PPO teacher | `teacher/model_9500.pt` | `spot_ship_deck/2026-06-04_18-47-26` | Nearest saved checkpoint to the run's peak mean training reward at iteration 9509. |
| Distilled student | `student/model_400.pt` | `spot_ship_deck_distill/2026-06-05_07-42-46_student` | Nearest saved checkpoint to the run's peak mean training reward and episode length at iteration 428. |

These selections are based on TensorBoard training scalars. They have not been established as statistically best by
a multi-seed evaluation suite. Replay both checkpoints with perfect and imperfect observations before deployment or
formal comparison.

## Run the Teacher

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-ShipDeck-Spot-Play-v0 \
  --checkpoint pretrained_policies/spot_ship_deck/teacher/model_9500.pt \
  --observation_mode perfect
```

Change `perfect` to `imperfect` to enable configured observation noise.

## Run the Student

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-ShipDeck-Spot-Distill-Play-v0 \
  --agent rsl_rl_distillation_cfg_entry_point \
  --checkpoint pretrained_policies/spot_ship_deck/student/model_400.pt \
  --observation_mode imperfect
```

Change `imperfect` to `perfect` to disable observation noise. The accompanying YAML files are the exact environment
and agent configurations saved by each source run.
