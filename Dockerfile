# Qwen-Image-Edit-2511 as a RunPod Serverless worker, FP8 weight-only.
#
# Route A (user-approved 2026-12-12): official BF16 weights
# (Qwen/Qwen-Image-Edit-2511, ~57.7 GB) are baked into the image and
# quantized to float8 weight-only at load time (transformer + text
# encoder, torchao via diffusers PipelineQuantizationConfig), so the
# pipeline fits a 48 GB GPU (L40 / L40S / RTX 6000 Ada, sm_89) instead
# of an 80 GB H100. Expect a ~64-66 GB image; set the endpoint's
# container disk to >= 100 GB.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    QWEN_EDIT_MODEL_PATH=/models/Qwen-Image-Edit-2511 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HUB_OFFLINE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN python3 -m venv .venv
ENV PATH="/app/.venv/bin:${PATH}"

# Pinned, mutually compatible set (verified 2026-12-12):
# - diffusers 0.38.0: QwenImageEditPlusPipeline + PipelineQuantizationConfig;
#   its TorchAoConfig requires torchao >= 0.15.0 (checked in source).
# - torchao 0.15.0: Float8WeightOnlyConfig (torchao.quantization).
# - transformers 4.57.3: Qwen2.5-VL text encoder + TorchAoConfig.
# - torch 2.9.0 / torchvision 0.24.0: cu128 wheels from PyPI.
RUN pip install --no-cache-dir torch==2.9.0 torchvision==0.24.0
RUN pip install --no-cache-dir \
    diffusers==0.38.0 \
    transformers==4.57.3 \
    accelerate==1.11.0 \
    torchao==0.15.0 \
    huggingface-hub==0.36.0 \
    "safetensors>=0.8.0rc0" \
    Pillow==12.0.0 \
    runpod==1.7.13

# Import smoke check at build time (no GPU on the runner): catches
# version/API mismatches before the ~58 GB weight download below.
RUN python -c "\
from diffusers import QwenImageEditPlusPipeline, TorchAoConfig; \
from diffusers.quantizers import PipelineQuantizationConfig; \
from torchao.quantization import Float8WeightOnlyConfig; \
from transformers import TorchAoConfig as TransformersTorchAoConfig; \
print('imports OK')"

# Bake the official BF16 weights (~57.7 GB: transformer 40.87 GB +
# text encoder 16.58 GB + VAE 0.25 GB). No official FP8 weights exist;
# quantization happens at worker load time, not here.
RUN HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen-Image-Edit-2511', local_dir='/models/Qwen-Image-Edit-2511')"

COPY handler.py /app/handler.py

CMD [".venv/bin/python", "-u", "handler.py"]
