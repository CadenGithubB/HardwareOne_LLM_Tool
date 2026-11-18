# Hardware One LLM Tool

This repository contains the trainers, converter, data packages, and example
models. The on-device inference engine is maintained in the separate HardwareOne
firmware repository.

## Shared ESP32-S3 / ESP32-P4 support

- Preserve support for ESP32-S3 and its existing smaller models while adding
  ESP32-P4 support. Use one shared inference engine with chip-specific math
  kernels selected at build time and a portable reference implementation.
- Keep model loading, tokenization, transformer behavior, and sampling shared.
  A model's memory requirements determine whether it fits a device; a small
  compatible model should also work on the P4.
- Preserve existing LLM1 model-file versions and pretrained binaries. Any new
  format feature needs explicit versioning, compatible legacy loading, and
  numerical validation. Hardware acceleration alone must not require changing
  existing model files.
- Verify old S3 models as well as the new P4 model when changing conversion or
  inference. Compare token IDs, numeric outputs, command answers, memory use,
  and timing; successful loading or more parameters does not establish quality.
- Account for actual free PSRAM, contiguous allocations, KV cache, tokenizer,
  activations, and application reserves. File size alone is not a RAM budget.

## Current model work

- Generic preset: `P4_12M`, 8192 vocabulary target, width 256, 12 layers,
  8 heads, FFN 1024, context 256.
- Selected Hardware One run: `--preset P4_12M --n-inner 1280`. The bundled
  corpus produced 3347 tokens, giving 11,975,936 parameters. A 10-step smoke
  test passed; full training and P4 device validation remain outstanding.
- Resolve training/export parity before a production training run: current
  GPT-2 export preserves LayerNorm biases but omits attention/MLP projection
  biases. Keep legacy binaries readable when addressing this difference.
- The current firmware's integer activation scratch limit is 1024, so the
  new FFN=1280 down-projection uses its float fallback. Address this in the
  firmware math implementation without increasing stack requirements on S3
  indiscriminately.
- Keep generated training outputs and virtual environments out of Git.
