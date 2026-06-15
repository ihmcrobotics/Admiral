# Unitree GO2 RSL-RL Workflows

This directory provides PPO teacher training and teacher-student distillation for the Unitree GO2 velocity task.

# Tasks

- `Isaac-Velocity-Rough-Unitree-Go2-v0`: Rough-terrain PPO teacher task.
- `Isaac-Velocity-Rough-Unitree-Go2-Play-v0`: Smaller play/debug variant of the rough-terrain teacher task.
- `Isaac-Velocity-Rough-Unitree-Go2-Distill-v0`: Rough-terrain distillation task with separate `teacher` and
  `student` observation groups.
- `Isaac-Velocity-Rough-Unitree-Go2-Distill-Play-v0`: Smaller play/debug variant of the distillation task.

# Observation Split

The distillation task computes both observation groups in the same simulation:

- `teacher`: rough-terrain policy observations, including height scan terrain information.
- `student`: deployable proprioceptive observations without height scan terrain information. Observation corruption is
  enabled during training so the student learns with noisy sensor-like inputs.
- `policy`: same as `student`, so PPO fine-tuning can reuse the distillation environment with student-only
  observations.

The teacher observation group disables corruption so the student learns from clean teacher targets while still seeing
noisy student inputs.

# Commands

Train a new PPO teacher:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Velocity-Rough-Unitree-Go2-v0
```

Continue training an existing PPO teacher:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Velocity-Rough-Unitree-Go2-v0 \
  --resume \
  --load_run <teacher_run> \
  --checkpoint <teacher_checkpoint>
```

Educate a new student from a selected teacher:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Velocity-Rough-Unitree-Go2-Distill-v0 \
  --agent rsl_rl_distillation_cfg_entry_point \
  --teacher_experiment_name unitree_go2_rough \
  --teacher_run <teacher_run> \
  --teacher_checkpoint <teacher_checkpoint>
```

Continue training an existing student:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Velocity-Rough-Unitree-Go2-Distill-v0 \
  --agent rsl_rl_distillation_cfg_entry_point \
  --resume \
  --load_run <student_run> \
  --checkpoint <student_checkpoint>
```

Replay a trained student:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-Rough-Unitree-Go2-Distill-Play-v0 \
  --agent rsl_rl_distillation_cfg_entry_point \
  --checkpoint logs/rsl_rl/unitree_go2_rough_distill/<student_run>/<student_checkpoint>
```

The `--teacher_*` arguments are used when starting a new distillation run. When resuming a student with `--resume`,
the student checkpoint is loaded directly.
