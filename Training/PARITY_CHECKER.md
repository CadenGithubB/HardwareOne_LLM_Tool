# Export and device parity checks

This is addition 1 of the agreed project roadmap. It diagnoses conversion and
runtime differences; it does not fix the format or train a replacement model.

## Check a checkpoint against its browser export

Use the same Python environment as the trainers (PyTorch, Transformers, NumPy,
and tokenizers). All model loads are local and CPU-only. Supply exact framed
prompts as a JSON array, for example:

```json
["Q: What is WiFi?\nA:", "Q: How do I check memory?\nDo:"]
```

```sh
python Training/training_scripts/check_export_parity.py \
  --checkpoint out_model --binary model.bin --prompts prompts.json \
  --report parity-report.json
```

Exit codes: **0** passes the selected tolerances; **1** reports a discrepancy;
**2** means invalid/unsupported input or an execution error. Reports must be
outside the checkpoint folder and must not replace inputs.

Supported exports: GPT-2 LLM1 **v1 and v2**, FP32 and INT8, tied or separate
classifier weights. Unsupported architectures/versions fail explicitly. The
reader validates lengths, tensor geometry, finite values, merge IDs, and EOF.
It reads the existing binaries without rewriting them.

The report compares:

- Embedded vocabulary bytes and ordered BPE merges (including the converter's
  synthetic two-character added-token merges).
- Exported tensors against checkpoint tensors, reversing GPT-2 matrix
  transpositions and Q/K/V splitting, and dequantizing INT8 groups.
- Omitted biases, explicitly replaced by zero in the decoded reference model.
  **Any nonzero omitted bias fails**, even with loose numerical tolerances.
- Attention, MLP, and normalization outputs; all prompt-position logits; and
  deterministic greedy token IDs/answers with EOS and atomic `Q:` stopping.

Default tolerances are strict (`atol=1e-5`, `rtol=1e-4`). INT8 normally fails
strict equality: inspect the measured errors, and only change tolerances when
an explicitly chosen error budget warrants it. A tolerance pass alone is not
an answer-quality score. FP32 here is a diagnostic control, not a proposed new
deployment requirement or the deferred quantization comparison feature.

The decoded reference uses PyTorch operations and FP32 activations. It is **not
an emulator of firmware integer kernels**, KV precision, or generation heuristics.
`device_validation: not_run` is intentional. Payload agreement also does not
prove that firmware tokenization matches HuggingFace on every string.

## Capture real device evidence

Install `pyserial` in the environment used for device operations. The scripts
require both the port and its exact USB serial number, and check Espressif's
USB VID/PID **before opening the port**. They never scan/open other boards,
flash firmware, or choose a device automatically. On macOS, opening a native
USB serial port may reset the selected board; allow its console to boot.

The device must already have HardwareOne installed, an admin account, and
local LLM support. Credentials are prompted or supplied through
`HW1_TEST_USER` / `HW1_TEST_PASSWORD`; do not store them in tracked files.

```sh
python Training/training_scripts/device_parity.py \
  --port /dev/cu.YOUR_DEVICE --serial-number YOUR_USB_SERIAL \
  upload --binary model.bin --device-path /sd/llm/parity-model.bin

python Training/training_scripts/device_parity.py \
  --port /dev/cu.YOUR_DEVICE --serial-number YOUR_USB_SERIAL \
  capture --binary model.bin --device-path /sd/llm/parity-model.bin \
  --prompts prompts.json --output device-capture.json

python Training/training_scripts/device_parity.py compare \
  --reference parity-report.json --capture device-capture.json \
  --output device-comparison.json
```

Upload replaces the explicitly named model file. Use a dedicated test filename.
It verifies the uploaded bytes by read-back. Capture also reads back the model
before testing; a local filename/hash alone is not treated as device identity.
The parent model directory must exist. No SD formatting is performed.

Capture enables the local LLM, selects FP32 KV storage, loads the selected model,
and temporarily enables tokenizer/forward/generation diagnostics. Those runtime
debug flags are disabled afterward. It uses per-request zero-temperature,
16-token limits. LLM enablement and KV precision settings remain configured for
testing. Diagnostic logging distorts timing; these are not speed benchmarks.

Existing firmware diagnostics print at most 20 prompt token IDs and top-five
logits at positions 0, 1, and multiples of 8. Device comparison requires all
expected samples and complete prompt IDs; missing evidence fails. Numeric
comparison allows for two-decimal log output (`atol=0.03` by default). It checks
sampled logits and top-token identity, **not full on-device intermediate tensors**.
Answer equality is informational because firmware applies additional generation
and stopping rules. Longer prompts need expanded firmware tracing before they
can pass this capture format.

## Regression tests and tiny hardware fixture

Tests require Node.js on PATH so they can invoke the **actual browser writer,
quantizer, and GPT-2 tensor transforms** from `index.html`.

```sh
python -m unittest discover -s Training/tests -v
python Training/tests/make_device_fixture.py work/parity/fixture
```

The fixture contains a deterministic, randomly initialized tiny GPT-2 checkpoint,
its tokenizer, FP32/INT8 binaries, and framed prompts. It tests the pipeline;
it is not trained to answer questions. Never use its answers as quality evidence.
The generated directory must not already exist.

Shipped S3 binaries are checked for structural readability. Their original
matching training checkpoints are not supplied, so those tests do not claim
training-to-export numerical parity for them. P4 training/export comparisons
can run on the Mac; the larger P4 model must not be loaded onto the S3 if it
exceeds the device's memory budget.
