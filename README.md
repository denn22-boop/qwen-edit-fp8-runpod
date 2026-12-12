# qwen-edit-fp8-runpod

RunPod Serverless worker for **Qwen-Image-Edit-2511** that fits a 48 GB GPU.

Route A (user-approved 2026-12-12): the official BF16 weights
(`Qwen/Qwen-Image-Edit-2511`, ~57.7 GB, baked into the image) are quantized
to **float8 weight-only at load time** (torchao, transformer + Qwen2.5-VL
text encoder) via diffusers `PipelineQuantizationConfig`. There are no
official FP8 weights for this model. Quantized weights are ~29 GB, so the
target is the 48 GB PRO class (L40 / L40S / RTX 6000 Ada, $1.89/hr)
instead of 80 GB H100 ($5.89/hr, capacity unavailable for over a day).

The job contract mirrors the previous third-party worker
(`ghcr.io/conalmullan/video-toolkit-qwen-edit:baked`) exactly — same input
fields (`image_base64`, `images_base64` max 2, `prompt`, `negative_prompt`,
`num_inference_steps`, `guidance_scale`, `seed`; `operation` / `use_fp8` /
`auto_resize` accepted and ignored), same output
(`success`, `edited_image_base64` PNG, `seed`, `inference_time_ms`,
`image_size`, `num_inference_steps`, `use_fp8: true`), `true_cfg_scale`
hardcoded 4.0, errors as `{"error": ...}`. The app only needs an
endpoint-ID swap. No safety checker / content filter.

## Deploy

1. Push this repo to GitHub as `denn22-boop/qwen-edit-fp8-runpod`.
   `.github/workflows/build.yml` builds and pushes
   `ghcr.io/denn22-boop/qwen-edit-fp8-runpod:latest` on push to `main`.
   ⚠️ The image is ~64–66 GB — the workflow frees runner disk first
   (same as the SkyReels worker, whose ~55–60 GB image built fine).
2. Make the GHCR package **Public** (RunPod cannot pull private packages
   without registry credentials).
3. Create the RunPod Serverless endpoint (**price approval required first**):
   - GPU: 48 GB PRO class (L40 / L40S / RTX 6000 Ada), 1 GPU, $1.89/hr
   - Workers: active 0, max 1; FlashBoot on
   - Container disk: 100 GB
   - Idle timeout 5 s, initialization timeout 600 s (load + quantize),
     execution timeout 600 s
   - No network volume, no env vars, no exposed ports
4. Put the new endpoint ID into the app's image-edit settings field.

Estimated cost: $0.09–0.16/edit including cold-start amortization
(unmeasured). Quality / face identity vs the BF16 H100 path is unverified
until a real paid test edit.

Pinned stack: torch 2.9.0, diffusers 0.38.0, transformers 4.57.3,
torchao 0.15.0, accelerate 1.11.0, runpod 1.7.13, CUDA 12.8.1 base.
