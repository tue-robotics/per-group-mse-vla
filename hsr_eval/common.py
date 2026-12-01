"""
Shared constants and loaders for evaluating PauMontagut/per-group-mse-smolvla
on your own Toyota HSR episodes.

Everything here was derived from the files shipped in the HF checkpoint
(config.json, policy_preprocessor.json and the normalizer safetensors), not
from the GitHub docs, because the docs and the checkpoint disagree in places
(e.g. config.json says state shape 6, but the normalizer stats are 8-D).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

HF_REPO_ID = "PauMontagut/per-group-mse-smolvla"
DEFAULT_LOCAL_DIR = Path(__file__).resolve().parent / "models" / "per-group-mse-smolvla"

# AIRoA MoMa (the training data) is recorded at 30 fps, 640x480, head + hand RGB.
FPS = 30
IMAGE_HW = (480, 640)
CHUNK_SIZE = 50  # the policy emits 50 future actions (~1.67 s at 30 fps)

# HSR joint layout. Order matters: it is the order of the normalization stats.
ARM = ["arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint"]
GRIPPER = ["hand_motor_joint"]
HEAD = ["head_pan_joint", "head_tilt_joint"]
BASE = ["base_x", "base_y", "base_theta"]

STATE_NAMES = ARM + GRIPPER + HEAD           # observation.state, 8-D, absolute robot units
ACTION_NAMES = ARM + GRIPPER + HEAD + BASE   # action, 11-D, see ACTION SEMANTICS below
STATE_DIM, ACTION_DIM = len(STATE_NAMES), len(ACTION_NAMES)

GROUPS = {
    "arm": slice(0, 5),
    "gripper": slice(5, 6),
    "head": slice(6, 8),
    "base": slice(8, 11),
}

# ACTION SEMANTICS (inferred from the checkpoint's normalization stats):
#   The checkpoint's `action` stats are byte-identical to `action.relative`.
#   - arm (5) and head (2): small deltas (std ~0.02 rad, mean ~0)  -> RELATIVE
#     to the current joint state, NOT absolute joint targets.
#   - gripper (1): same stats as the absolute gripper value        -> ABSOLUTE
#   - base (3): clipped at +-0.3, mean ~0                          -> most likely
#     commanded base velocity (vx, vy, vtheta)
# Your recorded `action` must use exactly this representation. See README.md.

# Keys the checkpoint's preprocessor expects for the two real cameras.
# (A third camera slot is filled internally with an empty, masked image.)
POLICY_IMAGE_KEYS = {
    "head": "observation.images.camera1",
    "hand": "observation.images.camera2",
}
# Keys used in the training dataset (and that we recommend you record with).
DATASET_IMAGE_KEYS = {
    "head": "observation.image.head",
    "hand": "observation.image.hand",
}


def resolve_checkpoint(checkpoint: str | None) -> Path:
    """Local directory if it exists, otherwise download from the HF Hub."""
    if checkpoint and Path(checkpoint).is_dir():
        return Path(checkpoint)
    if checkpoint is None and (DEFAULT_LOCAL_DIR / "model.safetensors").exists():
        return DEFAULT_LOCAL_DIR
    from huggingface_hub import snapshot_download

    repo = checkpoint or HF_REPO_ID
    return Path(snapshot_download(repo, local_dir=DEFAULT_LOCAL_DIR if repo == HF_REPO_ID else None))


def load_norm_stats(ckpt_dir: Path) -> dict[str, np.ndarray]:
    """Load the normalizer statistics the checkpoint was trained with."""
    from safetensors.numpy import load_file

    files = sorted(Path(ckpt_dir).glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))
    if not files:
        raise FileNotFoundError(f"No normalizer stats found in {ckpt_dir}")
    return {k: v.astype(np.float64) for k, v in load_file(str(files[0])).items()}


def load_policy(ckpt_dir: Path, device: str = "cuda"):
    """Load policy + the exact pre/post-processing pipeline saved with it.

    We deliberately do NOT pass dataset_stats: the upstream eval script does,
    which overwrites the checkpoint's normalization with the *evaluation*
    dataset's stats. On your own data that would hide distribution shift.
    """
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained(str(ckpt_dir))
    policy.config.device = device
    policy.to(device).eval()
    pre, post = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=str(ckpt_dir),
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    return policy, pre, post


def normalize(x: np.ndarray, stats: dict, key: str, eps: float = 1e-8) -> np.ndarray:
    return (x - stats[f"{key}.mean"]) / (stats[f"{key}.std"] + eps)


def unnormalize(x: np.ndarray, stats: dict, key: str, eps: float = 1e-8) -> np.ndarray:
    return x * (stats[f"{key}.std"] + eps) + stats[f"{key}.mean"]
