# Evaluating HSR-SmolVLA on our own HSR episodes

This folder tests the published
[PauMontagut/per-group-mse-smolvla](https://huggingface.co/PauMontagut/per-group-mse-smolvla)
checkpoint on Toyota HSR episodes we record with
[LeRobot](https://github.com/huggingface/lerobot). The goal is to see where the
model needs more development before we use it in our environment.

The evaluation is **offline**. It replays recorded observations through the
model and compares the predicted actions with the recorded ones. It does not
control a robot.

## Status

| Part | Status |
|---|---|
| Python environment (`../.venv`) | Installed; CUDA detected |
| Checkpoint download | Incomplete: `model.safetensors` is missing |
| `smoke_test.py` | No completed run yet |
| `evaluate_offline.py` | Never run |
| HSR support for LeRobot recording | Not written; see [Recording](#3-record-an-episode-with-lerobot) |
| Exact meaning of the training actions | Not confirmed; see [Actions](#actions) |

## Workflow

Run all commands in PowerShell from the project root (the parent of `hsr_eval/`).

### 1. Set up

The environment uses Python 3.12, torch 2.10.0+cu128 and LeRobot 0.5.1. The
paper's authors also developed against LeRobot 0.5.1. To rebuild it:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install "lerobot[smolvla]==0.5.1" matplotlib
```

### 2. Download and check the model

```powershell
.\.venv\Scripts\python.exe hsr_eval\download_model.py
.\.venv\Scripts\python.exe hsr_eval\smoke_test.py
```

The first command downloads the checkpoint into `hsr_eval/models/` and the
SmolVLM2 backbone into the Hugging Face cache. Rerun it to complete the
interrupted download.

The second runs the model on random images. Continue once it prints
`SMOKE TEST OK`. This shows that the model loads and returns a 50 x 11 action
chunk. It says nothing about the quality of the predictions.

### 3. Record an episode with LeRobot

LeRobot 0.5.1 has **no built-in HSR robot class**, so `lerobot-record` needs one
of these first:

- **A LeRobot plugin.** Write an HSR `Robot` and a matching teleoperator in
  packages named `lerobot_robot_*` and `lerobot_teleoperator_*`. LeRobot imports
  installed packages with those prefixes automatically. If the HSR runs ROS
  Noetic, the plugin will probably need a network bridge, because LeRobot 0.5.1
  requires Python 3.12.
- **A conversion.** Record on the robot with existing tools (such as a rosbag),
  then build the dataset with `LeRobotDataset.create()`, `add_frame()`,
  `save_episode()` and `finalize()`.

With either route, the result must match the [data contract](#data-contract).

> **Privacy:** `lerobot-record` uploads datasets to the Hugging Face Hub by
> default. Use `--dataset.push_to_hub=false` to keep recordings local.

### 4. Evaluate

For a dataset recorded with `lerobot-record` and cameras named `head` and `hand`:

```powershell
.\.venv\Scripts\python.exe hsr_eval\evaluate_offline.py `
    --dataset-root data\my_hsr_dataset `
    --head-key observation.images.head `
    --hand-key observation.images.hand `
    --out-dir hsr_eval\results\run1
```

The two key options are needed because LeRobot writes `observation.images.*`,
while the script defaults to the training names, `observation.image.*`.

| Option | Default | Purpose |
|---|---|---|
| `--episodes 0 3` | all | Evaluate only these episodes |
| `--stride` | 10 | Evaluate every Nth frame |
| `--max-frames` | none | Limit the total number of frames |
| `--horizon` | 50 | Number of predicted steps to compare |
| `--task-override "..."` | recorded task | Try a different instruction |
| `--seed` | 0 | Change the model's sampling noise |

## Data contract

| Feature | Shape | Content |
|---|---|---|
| Head image | 480 x 640 x 3 | RGB |
| Hand image | 480 x 640 x 3 | RGB |
| `observation.state` | 8 | Arm (5), gripper (1), head (2) |
| `action` | 11 | Arm (5), gripper (1), head (2), base (3) |
| `task` | text | Natural-language instruction |

- **Format:** LeRobot v3.0.
- **Frame rate:** 30 fps. This comes from the public AIRoA MoMa dataset; the rate
  of the private fine-tuning set is not confirmed.
- **Image size:** 640 x 480 is the documented size. The model resizes images itself.
- **Third camera:** do not record one. The model fills that slot with a masked image.

### Joint order

The order must match exactly. A shape check cannot detect swapped joints.

| Index | State and action | Unit |
|---|---|---|
| 0 | `arm_lift_joint` | m |
| 1 | `arm_flex_joint` | rad |
| 2 | `arm_roll_joint` | rad |
| 3 | `wrist_flex_joint` | rad |
| 4 | `wrist_roll_joint` | rad |
| 5 | `hand_motor_joint` (gripper) | Confirm against training data |
| 6 | `head_pan_joint` | rad |
| 7 | `head_tilt_joint` | rad |
| 8-10 | `base_x`, `base_y`, `base_theta` (action only) | Not confirmed |

The config declares a 6-D state, but the saved normalization statistics are 8-D.
LeRobot 0.5.1 pads whatever state it receives to 32 values without cutting it to
6, so use all 8.

### Actions

> **Confirm this section before recording.** If the action definition differs,
> every error reported by the evaluation is misleading.

The checkpoint's `action` statistics match `action.relative` in every value we
compared. They suggest the following:

| Group | Likely meaning | Evidence |
|---|---|---|
| Arm, head | Small changes, not absolute targets | Mean near 0; spread far below the joint's range |
| Gripper | Absolute value | Same mean and spread as the absolute gripper action |
| Base | Velocity or displacement | Mean near 0; 1st and 99th percentiles of y and theta near +-0.3 |

The statistics do not show what the arm and head changes are measured from. Two
candidates are `target[t] - state[t]` and `target[t] - target[t-1]`. To find out:

1. Request access to [airoa-org/airoa-moma](https://huggingface.co/datasets/airoa-org/airoa-moma)
   and compare `action.relative`, `action.absolute` and `observation.state` in
   one episode.
2. Or ask the paper's authors.

Teleoperation usually yields absolute joint targets, and the evaluator
**cannot tell** absolute from relative actions when both have 11 values. Keep
the original targets and states so that actions can be recomputed later.

## Reading the results

| Output | Question it answers |
|---|---|
| `summary.json` | What are the overall errors and data shifts? |
| `per_episode.csv` | Which episodes are worst (by arm error)? |
| `per_frame.csv` | At which moments does the model fail? |
| `plots/group_mse.png` | Which joint group is worst? |
| `plots/horizon_mse.png` | How quickly do predictions degrade? |
| `plots/joint_mae.png` | Which joint is worst, in robot units? |
| `plots/state_shift.png` | Are our robot poses unlike the training poses? |
| `plots/arm_err_vs_ood.png` | Does arm error rise in unfamiliar poses? |
| `plots/episode_*_trajectories.png` | How do the first predicted steps compare with the recording? |

Check in this order:

1. **Action shift.** Look for `CHECK` flags and rule out a wrong action
   definition, unit or joint order. A joint that barely moves in a short episode
   can also be flagged without anything being wrong.
2. **State shift.** `OOD` flags mark poses far from the training data.
3. **Errors.** Interpret these only after the first two checks.

| Pattern | Possible cause | Next step |
|---|---|---|
| Large errors with action flags | Representation mismatch | Fix the data before judging the model |
| Large errors with state flags | Unfamiliar poses | Match the start pose or collect more data |
| Large errors without flags | New scene, objects, cameras or instruction | Try a familiar task, then consider fine-tuning |
| Errors grow along the horizon | Long predictions are unreliable | Re-plan more often |
| Mostly gripper errors | Wrong timing or gripper units | Inspect the trajectory plots |
| Mostly base errors | Base definition mismatch or weak base control | Confirm the definition first |

A normalized MSE near 1 is roughly what you get by always predicting the
training-average action, if the recorded actions vary as much as the training
data. Errors well below that suggest useful predictions.

### Do not compare with the model card directly

The model card reports a total MSE of 0.00161. Those values look like **raw robot
units**, while this evaluator reports **normalized** MSE. The comment in
`evaluate_offline.py` that calls them comparable is wrong. The
`model_card_reference_x1e-3` entry in `summary.json` is only a record of the
published values.

## What one episode can tell us

One episode can show whether:

- our recording is compatible with the model;
- the scene and poses resemble the training data;
- predictions follow the demonstration, and where they diverge.

It cannot give a reliable error estimate, because frames from one episode are
strongly related. It also cannot show whether the model would **complete the
task**. A valid motion that differs from the demonstration counts as an error,
and small errors that build up on a real robot are not visible offline.

For a fair first test:

- Record a **successful pick-and-place (relocation)** episode. The model was
  fine-tuned for relocation; the paper tested a mug and a Cheez-It box.
- Use a short, plain instruction describing that task.
- Start with the head tilted down to about -0.7 rad, as the authors recommend.
- Write down the scene, objects, lighting and start pose.

Then add episodes that change one thing at a time (object, position, lighting or
background), so that failures can be traced to a cause. Keep some episodes out of
any later fine-tuning so they can be used to compare models fairly.

## Known issues

- Comments in `common.py` state the action definition more firmly than the
  evidence supports. This README is the accurate version.
- Comments in `common.py` say the upstream `dataset_stats` argument replaces the
  checkpoint's normalization. In LeRobot 0.5.1 it is ignored when SmolVLA
  processors are loaded from a checkpoint. Our scripts are unaffected.
- The upstream `eval/per_group_mse.py` compares normalized predictions with
  targets taken before normalization, so do not use it as a reference.
- The upstream `inference/policy_server.py` expects a statistics file that is not
  in the Hugging Face release.

## Out of scope

Running the model on a real robot is not covered. Low offline error is not
evidence that closed-loop execution is safe.
