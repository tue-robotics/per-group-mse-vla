"""
Download the fine-tuned checkpoint (and the SmolVLM2 backbone it builds on)
so later runs work offline, then print the I/O contract it expects.

    python hsr_eval/download_model.py
"""

from huggingface_hub import snapshot_download

from common import DEFAULT_LOCAL_DIR, GROUPS, HF_REPO_ID, STATE_NAMES, ACTION_NAMES, load_norm_stats


def main():
    path = snapshot_download(HF_REPO_ID, local_dir=DEFAULT_LOCAL_DIR)
    print(f"Checkpoint   : {path}")
    # SmolVLA instantiates the VLM backbone (and tokenizer) from this repo
    # before loading the fine-tuned weights on top.
    vlm = snapshot_download("HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
    print(f"VLM backbone : {vlm}")

    stats = load_norm_stats(DEFAULT_LOCAL_DIR)
    print("\nTraining-data statistics the policy normalizes with (mean +- std):")
    print("  observation.state (absolute):")
    for i, n in enumerate(STATE_NAMES):
        print(f"    {n:<18} {stats['observation.state.mean'][i]:+.4f} +- {stats['observation.state.std'][i]:.4f}")
    print("  action (arm/head relative, gripper absolute, base velocity):")
    for g, s in GROUPS.items():
        for i in range(s.start, s.stop):
            print(f"    [{g:<7}] {ACTION_NAMES[i]:<18} {stats['action.mean'][i]:+.4f} +- {stats['action.std'][i]:.4f}")


if __name__ == "__main__":
    main()
