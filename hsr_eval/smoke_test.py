"""
Load the checkpoint with its saved preprocessing pipeline and run it on a
synthetic HSR observation. Run this first: it catches install problems,
missing CUDA, and shape mismatches before you touch real data.

    python hsr_eval/smoke_test.py [--checkpoint DIR] [--device cuda]
"""

import argparse
import time

import numpy as np
import torch

from common import (ACTION_DIM, CHUNK_SIZE, IMAGE_HW, POLICY_IMAGE_KEYS, STATE_DIM,
                    load_norm_stats, load_policy, resolve_checkpoint, unnormalize)


def fake_observation(stats, task: str):
    h, w = IMAGE_HW
    obs = {k: torch.rand(3, h, w) for k in POLICY_IMAGE_KEYS.values()}  # float CHW in [0, 1]
    obs["observation.state"] = torch.tensor(stats["observation.state.mean"], dtype=torch.float32)
    obs["task"] = task
    return obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--task", default="Pick up the mug and put it on the table.")
    args = ap.parse_args()

    ckpt = resolve_checkpoint(args.checkpoint)
    stats = load_norm_stats(ckpt)
    t0 = time.perf_counter()
    policy, pre, post = load_policy(ckpt, args.device)
    print(f"Loaded {ckpt} on {args.device} in {time.perf_counter() - t0:.1f}s "
          f"({sum(p.numel() for p in policy.parameters()) / 1e6:.0f}M params)")

    obs = fake_observation(stats, args.task)
    latencies = []
    with torch.no_grad():
        for i in range(6):
            torch.manual_seed(0)
            if args.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            chunk_norm = policy.predict_action_chunk(pre(dict(obs)))
            if args.device == "cuda":
                torch.cuda.synchronize()
            latencies.append(time.perf_counter() - t0)

    chunk_norm = chunk_norm[0, :, :ACTION_DIM].float().cpu()
    assert chunk_norm.shape == (CHUNK_SIZE, ACTION_DIM), chunk_norm.shape
    assert STATE_DIM == len(stats["observation.state.mean"])
    manual = unnormalize(chunk_norm.numpy().astype(np.float64), stats, "action")
    via_post = post(chunk_norm.clone()).numpy()
    assert np.allclose(manual, via_post, atol=1e-4), "manual unnormalize != checkpoint postprocessor"
    assert np.isfinite(manual).all()

    print(f"Action chunk  : {tuple(manual.shape)}  (horizon x [arm5, gripper, head2, base3])")
    print(f"First action  : {np.round(manual[0], 4)}")
    print(f"Latency       : {np.median(latencies[1:]) * 1000:.0f} ms / chunk (median, after warm-up)")
    if args.device == "cuda":
        print(f"Peak VRAM     : {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print("SMOKE TEST OK")


if __name__ == "__main__":
    main()
