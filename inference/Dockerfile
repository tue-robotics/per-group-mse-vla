# Minimal CUDA image to run the SmolVLA policy server.
#
# This is a starting point, not a hardened production image. It is the
# shape of container we used while iterating on the policy server, with
# the workarounds that bit us during deployment baked in as build steps.
#
# Build with
#
#   docker build -f inference/Dockerfile -t smolvla-policy-server .
#
# Run with --runtime=nvidia (or with the nvidia-container-runtime daemon
# set as default), otherwise the container will not see the GPU even
# though the host has one.
#
#   docker run --rm --runtime=nvidia --gpus all \
#       -v /path/to/checkpoint:/checkpoint \
#       -p 8000:8000 \
#       smolvla-policy-server
#
# Python 3.12 is required by LeRobot v0.5.1. The CUDA-enabled PyTorch wheel
# supplies the model runtime; the host NVIDIA driver is exposed at run time.

FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TRANSFORMERS_OFFLINE=0 \
    HF_HOME=/root/.cache/huggingface

# Install the CUDA-enabled PyTorch runtime first, then LeRobot and the small
# set of WebSocket server dependencies.
RUN python -m pip install --upgrade pip \
    && python -m pip install \
        "torch==2.7.*" --index-url https://download.pytorch.org/whl/cu118

RUN python -m pip install \
        --no-deps \
        "lerobot @ https://github.com/huggingface/lerobot/archive/refs/tags/v0.5.1.tar.gz"

RUN python -m pip install \
    accelerate av datasets deepdiff diffusers draccus einops gymnasium \
        huggingface-hub imageio jsonlines mergedeep num2words \
        opencv-python-headless packaging pyserial pyyaml \
        safetensors "transformers==5.3.0" websockets msgpack \
    && python -m pip install \
        "torchvision==0.22.*" --index-url https://download.pytorch.org/whl/cu118

# Pre-cache the SmolVLM-2 processor so the server can boot offline. This
# avoids a first-call stall (and the occasional HF rate-limit) when the
# container starts inside an evaluator without internet.
RUN python -c "__import__('transformers').AutoProcessor.from_pretrained('HuggingFaceTB/SmolVLM2-500M-Video-Instruct')"

WORKDIR /opt/policy
COPY inference/policy_server.py /opt/policy/policy_server.py
COPY inference/local_smoke_test.py /opt/policy/local_smoke_test.py

# The server expects the checkpoint to be mounted at /checkpoint by the
# operator. The startup command reads $POLICY_CHECKPOINT_PATH so a
# different mount point can be used without rebuilding the image.
#
# Action output width is chosen by --action-layout (POLICY_ACTION_LAYOUT):
#   hsr11 -> (T, 11) full body : arm(5) + gripper(1) + head(2) + base(3)
#   arm6  -> (T, 6)  arm only  : arm(5) + gripper(1)  (head/base columns dropped)
# Default is hsr11 so the robot receives the head+base columns. Actuation of
# head/base is still gated client-side by enable_head_motion / enable_base_motion
# in the ROS vla.yaml, so hsr11 is safe even when the robot should stay arm-only.
#
# POLICY_STATE_INDICES selects which robot-state columns feed the checkpoint and
# MUST match the checkpoint's state dim: use 0,1,2,3,4,5 for a 6-D (arm+gripper)
# state checkpoint, or 0,1,2,3,4,5,6,7 for an 8-D (arm+gripper+head) state.
# To serve arm-only instead, set POLICY_ACTION_LAYOUT=arm6.
ENV POLICY_CHECKPOINT_PATH=/checkpoint \
    POLICY_STATE_INDICES=0,1,2,3,4,5 \
    POLICY_ACTION_LAYOUT=hsr11
EXPOSE 8000

CMD ["sh", "-c", "python policy_server.py --checkpoint ${POLICY_CHECKPOINT_PATH} --host 0.0.0.0 --port 8000 --action-layout ${POLICY_ACTION_LAYOUT} --state-indices ${POLICY_STATE_INDICES}"]
