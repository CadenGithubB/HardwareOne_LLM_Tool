# Parity work status — 2026-11-02

## Accepted scope

Implement additions one at a time, starting with the parity checker. Remaining
accepted additions: S3/P4 memory planner, answer scorecard, leakage-resistant
splits, automated device benchmarks, quantization comparison, experiment history,
and failure-to-data review. Desktop preview and a general command-line converter
were declined. For the later quantization comparison, the user prefers a 16-bit
option; FP16 versus INT16 support remains to be decided.

## Addition 1: implemented and exercised

- `training_scripts/check_export_parity.py`: strict, read-only GPT-2 checkpoint
  versus LLM1 v1/v2 comparisons; FP32/INT8 tensor decoding; omitted biases;
  tokenizer payload; intermediate activations, logits, and greedy answers.
- `training_scripts/device_parity.py`: explicit USB-identity checks, authenticated
  serial model upload with read-back, diagnostic capture, and sampled device
  comparison. No automatic device selection or flashing.
- Production browser writer/quantizer/transpose tests, legacy binary checks,
  negative tests, and a reproducible tiny diagnostic fixture.
- Usage and limitations: [PARITY_CHECKER.md](PARITY_CHECKER.md).

## Test device

XIAO ESP32-S3 Sense, 8 MB PSRAM, USB serial recorded locally (not published);
observed port `/dev/cu.usbmodemXXXX`. Flash was erased and firmware **0.99.99**
installed from clean source commit `138c59fb` using `xiao-default`, ESP-IDF
`v5.5.5-dirty`, and the documented local Arduino patches. Requested admin
credentials were provisioned and login was verified; credentials are not stored
in these project files. SD is mounted. Local LLM is enabled and KV precision is
configured to FP32 for diagnostics. Test models remain in `/system/llm/`.
The final legacy model was unloaded; diagnostic flags are off.

**Do not access the running P4 Eye.** Its observed serial identity is
recorded in the git-ignored `protected_devices.txt`, port `/dev/cu.usbmodemXXXX`. Before the user's exclusion was
received, one esptool identification attempt on that port disconnected without
identifying a chip; it may have reset that board. No erase or flash was performed
there. All subsequent hardware access was restricted to the identified XIAO.

## Results

- 20 host regression tests pass (including the production browser writer).
- All three shipped S3 binaries parse successfully without modification.
- Deterministic tiny FP32 fixture: checkpoint/export parity passes.
- Tiny INT8 fixture: strict checkpoint/export equality fails as expected from
  quantization; numerical differences are recorded, not hidden by relaxed defaults.
- Real XIAO FP32 and INT8 fixtures: both framed prompts have matching input IDs,
  and all required sampled top-five logits/top-token IDs pass. Largest sampled
  absolute differences: **0.004451 FP32**, **0.004874 INT8**, versus firmware logs
  rounded to two decimals. Both device files were verified by complete read-back.
- Generated text differs from raw PyTorch greedy output; the report exposes it.
  Firmware's additional token selection/stopping behavior is not reproduced by
  the offline reference. Device passes cover prompt IDs and sampled logits only.
- Existing SD `HardwareOneHelpAgent.bin`: loaded at context 32 and answered WiFi
  and memory questions. The memory response named `memsample` and `memreport`.
  Responses were intentionally bounded and end mid-sentence. A `do: check memory`
  request was rejected with the firmware's generic "busy or failed to start";
  no command was executed. That response can also mean missing model command-mode
  capability. This smoke test is not full parity: neither the SD file's complete
  identity nor its matching training checkpoint was available in that test.
- Existing P4 smoke checkpoint: **48 of 48 projection-bias tensors omitted by
  the current v2 exporter are nonzero**, maximum magnitude 0.000230165. This is
  a checkpoint bias audit, not a P4 hardware result. Production training remains
  blocked on choosing and validating a compatible parity solution.

Full on-device intermediate tensors, full-vocabulary logits, P4 device tests,
and firmware sampling equivalence are not claimed by this implementation.

## Evidence and cleanup

Generated evidence is under ignored `work/parity/` at the repository root:
`fixture/*reference.json`, `fixture/*device*.json`, `legacy-s3-smoke.json`,
`p4-smoke-bias-audit.json`, and `tests.log`.

`work/parity/firmware/` retains about **24 MiB**: flashed images, compressed
ELF/map, build configuration, dependency lock, source identity, hashes, and build
log. These are deliberate recovery/debug artifacts. The task-created compiler
output and isolated Arduino/managed dependency directories were removed,
recovering approximately **1.16 GiB**. The firmware source checkout is clean;
pre-existing work in the original firmware and trainer checkouts was preserved.

## Subsequent tooling

The remaining accepted tooling additions and their verification are documented in
[TOOLING_GUIDE.md](TOOLING_GUIDE.md). Subsequent benchmarks unload models and disable
diagnostics; their last selected KV setting was FP16.
