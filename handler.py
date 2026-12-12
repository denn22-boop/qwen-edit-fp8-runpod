#!/usr/bin/env python3
"""RunPod Serverless handler for Qwen-Image-Edit-2511 (FP8 weight-only).

Route A build (user-approved 2026-12-12): the OFFICIAL BF16 weights
(Qwen/Qwen-Image-Edit-2511, ~57.7 GB, baked into the image) are quantized
on the fly at load time with torchao float8 weight-only quantization
applied to both the transformer and the Qwen2.5-VL text encoder, via
diffusers PipelineQuantizationConfig. Quantized weights are ~29 GB, so
the pipeline fits a 48 GB GPU (L40 / L40S / RTX 6000 Ada) instead of
needing an 80 GB H100. There are no official FP8 weights for this model;
this is load-time quantization of the official checkpoint, nothing else.

The job contract mirrors the previous third-party worker
(ghcr.io/conalmullan/video-toolkit-qwen-edit:baked) exactly, so the app
only needs an endpoint-ID swap:

Input:
{
    "input": {
        "operation": "edit",            # optional, only supported value
        "image_base64": str,            # required, data-URI tolerated
        "images_base64": [str],         # optional, max 2 extra (3 total)
        "prompt": str,                  # required
        "negative_prompt": str,         # optional, default ""
        "num_inference_steps": int,     # optional, default 4 (app sends 40)
        "guidance_scale": float,        # optional, default 1.0
        "seed": int,                    # optional, random if omitted
        "use_fp8": bool,                # accepted and ignored (always FP8)
        "auto_resize": bool             # accepted and ignored
    }
}

Output:
{
    "success": true,
    "edited_image_base64": str,         # PNG
    "seed": int,
    "inference_time_ms": int,
    "image_size": [width, height],
    "num_inference_steps": int,
    "use_fp8": true
}
Errors: {"error": "..."}

true_cfg_scale is hardcoded to 4.0, same as the previous worker.
QwenImageEditPlusPipeline has no safety checker; no content filter.
"""

import base64
import io
import os
import random
import sys
import time
from typing import Optional

import runpod
import torch
from PIL import Image

MODEL_PATH = os.environ.get("QWEN_EDIT_MODEL_PATH", "/models/Qwen-Image-Edit-2511")
BUILD_TAG = "fp8wo-b1-20261212"

_pipeline = None


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def decode_base64_image(image_base64: str) -> Optional[Image.Image]:
    try:
        if "," in image_base64:
            image_base64 = image_base64.split(",", 1)[1]
        image_bytes = base64.b64decode(image_base64)
        return Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        log(f"Error decoding base64 image: {e}")
        return None


def encode_image_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def get_pipeline():
    """Load once: official BF16 weights, float8 weight-only at load."""
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    from diffusers import QwenImageEditPlusPipeline, TorchAoConfig as DiffusersTorchAoConfig
    from diffusers.quantizers import PipelineQuantizationConfig
    from torchao.quantization import Float8WeightOnlyConfig
    from transformers import TorchAoConfig as TransformersTorchAoConfig

    quant_config = PipelineQuantizationConfig(
        quant_mapping={
            "transformer": DiffusersTorchAoConfig(Float8WeightOnlyConfig()),
            "text_encoder": TransformersTorchAoConfig(Float8WeightOnlyConfig()),
        }
    )

    log(f"Loading {MODEL_PATH} with float8 weight-only quantization...")
    start = time.time()
    _pipeline = QwenImageEditPlusPipeline.from_pretrained(
        MODEL_PATH,
        quantization_config=quant_config,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        device_map="cuda",
    )
    log(f"Pipeline loaded in {time.time() - start:.1f}s")
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        log(f"CUDA memory after load: allocated {allocated:.1f} GiB, reserved {reserved:.1f} GiB")
    return _pipeline


def handle_edit(job_input: dict) -> dict:
    start_time = time.time()

    image_base64 = job_input.get("image_base64")
    images_base64 = job_input.get("images_base64", []) or []
    prompt = job_input.get("prompt")
    negative_prompt = job_input.get("negative_prompt", "") or ""
    num_inference_steps = job_input.get("num_inference_steps", 4)
    guidance_scale = job_input.get("guidance_scale", 1.0)
    seed = job_input.get("seed")
    # Accepted for contract compatibility, intentionally ignored:
    _ = job_input.get("use_fp8")
    _ = job_input.get("auto_resize")

    if not image_base64:
        return {"error": "Missing required 'image_base64' in input"}
    if not prompt:
        return {"error": "Missing required 'prompt' in input"}

    input_image = decode_base64_image(image_base64)
    if input_image is None:
        return {"error": "Failed to decode input image from base64"}
    log(f"Primary image size: {input_image.size}")

    all_images = [input_image]
    for i, ref_b64 in enumerate(images_base64[:2]):  # max 2 additional
        ref_image = decode_base64_image(ref_b64)
        if ref_image is None:
            return {"error": f"Failed to decode reference image {i + 2} from base64"}
        all_images.append(ref_image)
        log(f"Reference image {i + 2} size: {ref_image.size}")
    log(f"Total images for edit: {len(all_images)}")

    if seed is None:
        seed = random.randint(0, 2**32 - 1)
    log(f"Using seed: {seed}")

    pipe = get_pipeline()
    log(f"Running edit: steps={num_inference_steps}, guidance={guidance_scale}")
    generator = torch.Generator(device="cuda").manual_seed(seed)
    output = pipe(
        image=all_images,
        prompt=prompt,
        negative_prompt=negative_prompt if negative_prompt else " ",
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        true_cfg_scale=4.0,
        generator=generator,
        num_images_per_prompt=1,
    )
    output_image = output.images[0]
    log(f"Generation completed, output size: {output_image.size}")

    return {
        "success": True,
        "edited_image_base64": encode_image_base64(output_image),
        "seed": seed,
        "inference_time_ms": int((time.time() - start_time) * 1000),
        "image_size": list(output_image.size),
        "num_inference_steps": num_inference_steps,
        "use_fp8": True,
        "worker_build": BUILD_TAG,
    }


def handler(job: dict) -> dict:
    job_id = job.get("id", "unknown")
    job_input = job.get("input", {}) or {}
    operation = job_input.get("operation", "edit")
    log(f"Job {job_id}: operation={operation}")
    try:
        if operation == "edit":
            return handle_edit(job_input)
        return {"error": f"Unknown operation: {operation}. Supported: edit"}
    except torch.cuda.OutOfMemoryError as e:
        log(f"CUDA OOM: {e}")
        torch.cuda.empty_cache()
        return {"error": "GPU out of memory. Try with use_fp8=true or smaller image."}
    except Exception as e:
        import traceback

        log(f"Handler exception: {e}")
        log(traceback.format_exc())
        return {"error": f"Internal error: {str(e)}"}


if __name__ == "__main__":
    log(f"Starting RunPod Qwen-Edit FP8 handler ({BUILD_TAG})...")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        log(f"CUDA available: {props.name}, VRAM: {props.total_memory // 1024**3}GB")
    else:
        log("WARNING: CUDA not available!")

    # Pre-load at startup so the first job doesn't pay load+quantize
    # inside its execution window (initialization timeout covers this).
    try:
        get_pipeline()
        log("Pipeline pre-loaded successfully")
    except Exception as e:
        import traceback

        log(f"Warning: Pipeline pre-load failed: {e}")
        log(traceback.format_exc())
        log("Will retry on first request")

    runpod.serverless.start({"handler": handler})
