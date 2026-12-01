"""
Offline evaluation of the fine-tuned SmolVLA against YOUR recorded HSR episodes
(a LeRobot v3.0 dataset). For sampled frames it feeds the recorded observation
(head + hand image, 8-D state, task text) to the policy and compares the
predicted 50-step action chunk with the 50 actions you actually recorded.

What it reports (all in <out-dir>):
  summary.json        per-group MSE (normalized, paper metric) for step 0 and the
                      whole chunk, per-joint MAE in robot units, OOD stats
  per_frame.csv       one row per evaluated frame: errors + how far the state is
                      from the training distribution (z-scores)
  per_episode.csv     the same aggregated per episode (and task)
  plots/*.png         group errors, error vs horizon, per-joint MAE, state
                      shift vs training data, predicted-vs-recorded trajectories

Normalized errors use the CHECKPOINT's training statistics, so they are
comparable to the model card numbers and to each other across datasets.

    python hsr_eval/evaluate_offline.py --dataset-root data/my_hsr_dataset \
        --out-dir results/run1 --stride 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from common import (ACTION_DIM, ACTION_NAMES, CHUNK_SIZE, FPS, GROUPS, POLICY_IMAGE_KEYS,
                    DATASET_IMAGE_KEYS, STATE_DIM, STATE_NAMES, load_norm_stats, load_policy,
                    normalize, resolve_checkpoint, unnormalize)

STATE_GROUPS = {"arm": slice(0, 5), "gripper": slice(5, 6), "head": slice(6, 8)}


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate per-group-mse-smolvla on your own HSR episodes")
    ap.add_argument("--dataset-root", required=True, help="Local LeRobot v3.0 dataset directory")
    ap.add_argument("--repo-id", default="local/hsr_eval")
    ap.add_argument("--checkpoint", default=None, help="Local dir or HF repo id (default: the HF release)")
    ap.add_argument("--out-dir", default="hsr_eval/results/latest")
    ap.add_argument("--episodes", type=int, nargs="*", default=None, help="Subset of episode indices")
    ap.add_argument("--stride", type=int, default=10, help="Evaluate every N-th frame of each episode")
    ap.add_argument("--max-frames", type=int, default=None, help="Cap on total evaluated frames")
    ap.add_argument("--horizon", type=int, default=CHUNK_SIZE, help="Chunk steps compared (<=50)")
    ap.add_argument("--head-key", default=DATASET_IMAGE_KEYS["head"], help="Your dataset's head camera key")
    ap.add_argument("--hand-key", default=DATASET_IMAGE_KEYS["hand"], help="Your dataset's hand camera key")
    ap.add_argument("--task-override", default=None, help="Use this instruction instead of the recorded task")
    ap.add_argument("--plot-episodes", type=int, default=3, help="Episodes to draw full trajectory plots for")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def load_dataset(args):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(args.repo_id, root=args.dataset_root)
    fps = meta.fps
    if fps != FPS:
        print(f"WARNING: dataset fps={fps}, the model was trained at {FPS} fps. Chunk timing will not match.")
    for key in (args.head_key, args.hand_key):
        if key not in meta.features:
            raise SystemExit(f"Camera key '{key}' not in dataset. Available: "
                             f"{[k for k in meta.features if 'image' in k]}. Use --head-key/--hand-key.")
    for key, dim in (("observation.state", STATE_DIM), ("action", ACTION_DIM)):
        shape = tuple(meta.features.get(key, {}).get("shape", ()))
        if shape != (dim,):
            raise SystemExit(f"'{key}' must have shape ({dim},), dataset has {shape}. See README.md.")

    ds = LeRobotDataset(
        args.repo_id, root=args.dataset_root, episodes=args.episodes,
        delta_timestamps={"action": [i / fps for i in range(args.horizon)]},
        video_backend="pyav",
    )
    return ds, fps


def select_frames(ds, stride, max_frames):
    ep = np.asarray([int(x) for x in ds.hf_dataset["episode_index"]])
    fi = np.asarray([int(x) for x in ds.hf_dataset["frame_index"]])
    idx = np.flatnonzero(fi % stride == 0)
    if max_frames and len(idx) > max_frames:
        idx = idx[np.linspace(0, len(idx) - 1, max_frames).astype(int)]
    return idx, ep, fi


@torch.no_grad()
def run(args):
    out = Path(args.out_dir)
    (out / "plots").mkdir(parents=True, exist_ok=True)
    ckpt = resolve_checkpoint(args.checkpoint)
    stats = load_norm_stats(ckpt)
    ds, fps = load_dataset(args)
    policy, pre, _ = load_policy(ckpt, args.device)

    idx, ep_all, fi_all = select_frames(ds, args.stride, args.max_frames)
    print(f"Evaluating {len(idx)} frames from {len(np.unique(ep_all))} episodes, horizon {args.horizon}")

    H = args.horizon
    sq_norm, abs_raw, masks, preds, gts, states, rows = [], [], [], [], [], [], []
    for i in tqdm(idx):
        item = ds[int(i)]
        task = args.task_override or item["task"]
        obs = {
            POLICY_IMAGE_KEYS["head"]: item[args.head_key],
            POLICY_IMAGE_KEYS["hand"]: item[args.hand_key],
            "observation.state": item["observation.state"][:STATE_DIM],
            "task": task,
        }
        torch.manual_seed(args.seed + int(i))  # flow matching samples noise: fix it per frame
        pred_n = policy.predict_action_chunk(pre(obs))[0, :H, :ACTION_DIM].float().cpu().numpy()
        gt = item["action"][:H, :ACTION_DIM].numpy().astype(np.float64)
        valid = ~item["action_is_pad"][:H].numpy().astype(bool)

        gt_n = normalize(gt, stats, "action")
        pred = unnormalize(pred_n.astype(np.float64), stats, "action")
        sq_norm.append((pred_n - gt_n) ** 2)
        abs_raw.append(np.abs(pred - gt))
        masks.append(valid)
        preds.append(pred)
        gts.append(gt)
        st = item["observation.state"][:STATE_DIM].numpy().astype(np.float64)
        states.append(st)
        rows.append({"index": int(i), "episode": int(ep_all[i]), "frame": int(fi_all[i]), "task": task})

    sq_norm, abs_raw = np.stack(sq_norm), np.stack(abs_raw)        # (N, H, 11)
    mask = np.stack(masks)[..., None].repeat(ACTION_DIM, -1)       # (N, H, 11)
    preds, gts, states = np.stack(preds), np.stack(gts), np.stack(states)
    sq_m = np.where(mask, sq_norm, np.nan)
    abs_m = np.where(mask, abs_raw, np.nan)
    state_z = normalize(states, stats, "observation.state")

    # ---- per-frame table ---------------------------------------------------
    df = pd.DataFrame(rows)
    for g, s in GROUPS.items():
        df[f"mse_{g}_step0"] = sq_norm[:, 0, s].mean(-1)
        df[f"mse_{g}_chunk"] = np.nanmean(sq_m[:, :, s], axis=(1, 2))
    df["mse_total_step0"] = sq_norm[:, 0].mean(-1)
    df["mse_total_chunk"] = np.nanmean(sq_m, axis=(1, 2))
    for j, n in enumerate(ACTION_NAMES):
        df[f"abs_err_step0_{n}"] = abs_raw[:, 0, j]
    for j, n in enumerate(STATE_NAMES):
        df[f"state_z_{n}"] = state_z[:, j]
    for g, s in STATE_GROUPS.items():
        df[f"state_maxabsz_{g}"] = np.abs(state_z[:, s]).max(-1)
    df.to_csv(out / "per_frame.csv", index=False)

    agg_cols = [c for c in df.columns if c.startswith("mse_") or c.startswith("state_maxabsz_")]
    per_ep = df.groupby(["episode", "task"])[agg_cols].mean().reset_index()
    per_ep.insert(2, "n_frames", df.groupby(["episode", "task"]).size().values)
    per_ep.sort_values("mse_arm_chunk", ascending=False).to_csv(out / "per_episode.csv", index=False)

    # ---- summary -------------------------------------------------------------
    smin, smax = stats["observation.state.min"], stats["observation.state.max"]
    summary = {
        "checkpoint": str(ckpt),
        "dataset_root": str(args.dataset_root),
        "n_frames": int(len(df)),
        "n_episodes": int(df["episode"].nunique()),
        "horizon": H,
        "fps": fps,
        "mse_normalized_step0": {g: float(sq_norm[:, 0, s].mean()) for g, s in GROUPS.items()}
        | {"total": float(sq_norm[:, 0].mean())},
        "mse_normalized_chunk": {g: float(np.nanmean(sq_m[:, :, s])) for g, s in GROUPS.items()}
        | {"total": float(np.nanmean(sq_m))},
        "mae_robot_units_step0": {n: float(abs_raw[:, 0, j].mean()) for j, n in enumerate(ACTION_NAMES)},
        "mae_robot_units_chunk": {n: float(np.nanmean(abs_m[:, :, j])) for j, n in enumerate(ACTION_NAMES)},
        "state_shift_vs_training": {
            n: {"mean_z": float(state_z[:, j].mean()), "std_ratio": float(states[:, j].std() / stats["observation.state.std"][j]),
                "frac_outside_train_range": float(((states[:, j] < smin[j]) | (states[:, j] > smax[j])).mean())}
            for j, n in enumerate(STATE_NAMES)
        },
        "action_shift_vs_training": {
            n: {"mean_z": float(normalize(gts[:, 0], stats, "action")[:, j].mean()),
                "std_ratio": float(gts[:, 0, j].std() / stats["action.std"][j])}
            for j, n in enumerate(ACTION_NAMES)
        },
        "model_card_reference_x1e-3": {"arm": 0.88, "gripper": 3.77, "head": 0.01, "base": 3.18, "total": 1.61},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    make_plots(out / "plots", sq_m, abs_m, state_z, df, preds, gts, H, fps, args.plot_episodes)
    print_report(summary)
    print(f"\nWrote {out.resolve()}")


def print_report(s):
    print("\nPer-group MSE, normalized with the checkpoint's training stats")
    print(f"{'':<12}{'step 0':>12}{'full chunk':>12}")
    for g in list(GROUPS) + ["total"]:
        print(f"{g:<12}{s['mse_normalized_step0'][g]:>12.4f}{s['mse_normalized_chunk'][g]:>12.4f}")
    print("\nPer-joint MAE in robot units (step 0 / chunk)")
    for n in ACTION_NAMES:
        print(f"  {n:<18}{s['mae_robot_units_step0'][n]:>10.4f}{s['mae_robot_units_chunk'][n]:>10.4f}")
    print("\nYour recorded actions vs training distribution (|mean_z|>1 or std_ratio far from 1 = mismatch)")
    for n, v in s["action_shift_vs_training"].items():
        flag = "  <-- CHECK" if abs(v["mean_z"]) > 1 or not (0.33 < v["std_ratio"] < 3) else ""
        print(f"  {n:<18} mean_z={v['mean_z']:+7.2f}  std_ratio={v['std_ratio']:7.2f}{flag}")
    print("\nYour states vs training distribution")
    for n, v in s["state_shift_vs_training"].items():
        flag = "  <-- OOD" if abs(v["mean_z"]) > 1 or v["frac_outside_train_range"] > 0.05 else ""
        print(f"  {n:<18} mean_z={v['mean_z']:+7.2f}  outside_range={v['frac_outside_train_range']:5.1%}{flag}")


def make_plots(pdir, sq_m, abs_m, state_z, df, preds, gts, H, fps, n_ep_plots):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = list(GROUPS)
    # 1. per-group MSE, step 0 vs chunk
    fig, ax = plt.subplots(figsize=(6, 3.5))
    x = np.arange(len(groups))
    ax.bar(x - 0.2, [np.nanmean(sq_m[:, 0, GROUPS[g]]) for g in groups], 0.4, label="step 0")
    ax.bar(x + 0.2, [np.nanmean(sq_m[:, :, GROUPS[g]]) for g in groups], 0.4, label=f"chunk (0-{H - 1})")
    ax.set_xticks(x, groups); ax.set_yscale("log"); ax.set_ylabel("MSE (normalized)")
    ax.set_title("Per-group error"); ax.legend(); fig.tight_layout(); fig.savefig(pdir / "group_mse.png", dpi=130)

    # 2. error vs horizon
    fig, ax = plt.subplots(figsize=(6, 3.5))
    t = np.arange(H) / fps
    for g in groups:
        ax.plot(t, np.nanmean(sq_m[:, :, GROUPS[g]], axis=(0, 2)), label=g)
    ax.set_yscale("log"); ax.set_xlabel("seconds into predicted chunk"); ax.set_ylabel("MSE (normalized)")
    ax.set_title("Error vs prediction horizon"); ax.legend(); fig.tight_layout(); fig.savefig(pdir / "horizon_mse.png", dpi=130)

    # 3. per-joint MAE in robot units
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(ACTION_NAMES, np.nanmean(abs_m[:, 0], axis=0), label="step 0")
    ax.set_ylabel("MAE (rad / m / m·s⁻¹)"); ax.set_title("Per-joint error, robot units")
    ax.tick_params(axis="x", rotation=45); fig.tight_layout(); fig.savefig(pdir / "joint_mae.png", dpi=130)

    # 4. state shift vs training (z-scores)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.boxplot([state_z[:, j] for j in range(STATE_DIM)], showfliers=False)
    ax.set_xticks(range(1, STATE_DIM + 1), STATE_NAMES, rotation=45)
    ax.axhspan(-1, 1, alpha=0.15, color="green", label="±1σ of training data")
    ax.set_ylabel("z-score vs training stats"); ax.set_title("Your robot states vs training distribution")
    ax.legend(); fig.tight_layout(); fig.savefig(pdir / "state_shift.png", dpi=130)

    # 5. arm error vs state OOD-ness
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.scatter(df["state_maxabsz_arm"], df["mse_arm_chunk"], s=8, alpha=0.6)
    ax.set_xlabel("max |z| of arm state"); ax.set_ylabel("arm MSE (chunk)"); ax.set_yscale("log")
    ax.set_title("Does error grow off-distribution?"); fig.tight_layout(); fig.savefig(pdir / "arm_err_vs_ood.png", dpi=130)

    # 6. predicted (step 0) vs recorded trajectories for the worst episodes
    worst = df.groupby("episode")["mse_arm_chunk"].mean().sort_values(ascending=False).index[:n_ep_plots]
    for ep in worst:
        sel = (df["episode"] == ep).to_numpy()
        frames = df.loc[sel, "frame"].to_numpy() / fps
        fig, axes = plt.subplots(3, 4, figsize=(14, 7), sharex=True)
        for j, ax in enumerate(axes.flat):
            if j >= ACTION_DIM:
                ax.axis("off"); continue
            ax.plot(frames, gts[sel, 0, j], "k-", lw=1.2, label="recorded")
            ax.plot(frames, preds[sel, 0, j], "r.", ms=3, label="predicted (step 0)")
            ax.set_title(ACTION_NAMES[j], fontsize=9)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle(f"Episode {ep}: {df.loc[sel, 'task'].iloc[0]}"); fig.supxlabel("time (s)")
        fig.tight_layout(); fig.savefig(pdir / f"episode_{ep}_trajectories.png", dpi=110)
    plt.close("all")


if __name__ == "__main__":
    run(parse_args())
