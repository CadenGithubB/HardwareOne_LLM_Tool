# Completed firmware and LLM investigation

Objective: investigate and test both the current HardwareOne firmware and this
LLM tool for conversational memory, useful task behavior, and speed together.
The running P4 Eye (listed in `protected_devices.txt`) is excluded from all device access.

## Current evidence (2026-11-02)

- Current user-designated firmware checkout:
  `hardwareone`, clean at
  `9674eb492cd050fb1abdabf4a03fa2017110abca` when inspected. No edits made there.
- Current firmware history-serving suite passed with ASan/UBSan. This proves
  history presentation/pagination, not model access to conversation history.
- Current firmware model-load policy suite passed.
- `check_firmware_chat_memory.py` compiled the current production `chatBeginTurn`
  with a recording backend: four retained turns, but the second request lacks
  the earlier name. `history_reaches_backend: false`. This is a reproduced
  capability limitation, not a successful memory test.
- `check_firmware_q8.py` compiled actual production activation quantization and
  Q8 matmul: 96 deterministic synthetic cases, 137 output rows each, passed
  independent numerical bounds and ASan/UBSan. Widths include 1024, 1025 and
  1280; groups include 32/64/128/256, aligned and partial rows. Does not establish
  full-model quality or embedded timing. The >1024 float fallback remains.
- All 56 Python regression tests in the LLM tool passed after the investigation
  additions and read-back retry fix.
- Current firmware tokenizer-loader suite passed all eight valid/malformed blob
  cases; shared LLM home-menu checks passed.
- Ten candidate memory/live-state/task scenarios are recorded in
  `evaluation/memory_state_scenarios.json`, explicitly not runtime-qualified.
- XIAO USB identity verified before opening. Installed firmware reports 0.99.99,
  board Seeed XIAO ESP32S3 Sense, no crashes, unloaded LLM. Opening native USB
  reports reset reason USB. Initial free PSRAM: 7895 KiB of reported 7983 KiB.

## Completed device experiment (verified second attempt)

Task-owned runner: `work/tooling/run_helpagent_investigation_v2.py`.
Evidence: `work/tooling/helpagent-investigation-v2.json` and matching `.log`.
The first runner exited on a serial timeout during read-back, before inference.
Its partial evidence is preserved under the original names. Cleanup completed;
the device reported zero crashes. The new verifier retries only the same read
offset, at most three times, rejects stale-offset responses, and reports progress
only after byte comparison. Upload and generation timeouts are not retried.
The JSON `stage` and live execution handle determine progress; file presence
alone does not mean the process is still running or succeeded.

The second runner completed full read-back of all 6,536,573 bytes and verified
the SD HelpAgent against the local shipped binary before measuring anything. This is one shared verified file for all conditions;
no model uploads or generated commands execute. Conditions:

- FP32 / FP16 / INT8 KV at requested context 32 (same weights).
- FP16 KV at requested context 64; INT8 KV at requested context 128.
- One warmup, then two repetitions each of WiFi help, memory-command help, and
  explicit in-prompt name recall. Responses capped at 24 tokens, with actual
  context/token counts recorded. The context sweeps are not equal-work speed
  comparisons if available answer length differs.
- One separate profiling sample per condition, excluded from primary timings.
- Finally unload model, disable profiler, and return KV selection to FP16.

The in-prompt recall condition tests whether the model can use supplied history;
it does not claim chat history is automatically forwarded. Serial first-text
latency includes command transport and polling. Full-file verification duration
is setup overhead, not inference latency. Failures and partial results are saved.

## Outcome and follow-up

The investigation is complete; see [INVESTIGATION_FINDINGS.md](INVESTIGATION_FINDINGS.md)
for measured results and implementation priorities. No production training, new
firmware deployment, or P4 hardware result is claimed. Generated evidence stays
in ignored `work/tooling/`; host compiler outputs used scoped temporary directories.
The next implementation should address automatic CPU boost, explicit bounded
memory/live state, and validated command operations. The candidate ten-scenario
suite is a specification, not a passing runtime suite.

## Further findings

- Actual production firmware tokenizer + shipped HelpAgent under ASan/UBSan:
  528 of 1,998 paragraphs exceed 32 tokens; 51 exceed 64; none exceed 128.
  The earlier P4-tokenizer estimate was 525 at 32. The name-recall prompt is
  22 tokens. These are direct encoder results, before any runtime prompt
  normalization. Current and installed-source tokenizer files have identical SHA.
- Decoded shipped weights in an FP32 host reference answer WiFi and memory help,
  but supplied-name recall produces unrelated I2C or WiFi text. Counterfactual
  connected/disconnected and temperature available/unavailable contexts also
  produce generic instructions rather than state-specific answers. Reference
  contexts 64 and 128 leave adequate room for these short prompts; raising the
  limit alone does not produce correct recall in these cases. This reference
  excludes firmware sampling heuristics, prompt rewriting and activation/KV
  quantization; it does not establish on-device answer parity.
- New-training feasibility experiment: eight optimizer steps with projection
  biases zeroed/frozen, while normalization biases learn, still pass exact FP32
  v2 export parity through the production browser writer. This is a tiny test,
  not production answer-quality validation or a repair for old checkpoints.
- Firmware tokens/sec includes prompt processing; retain that label as effective
  throughput, not pure decode speed. Stateful test turns now explicitly retain
  history while independent benchmark samples continue clearing it by default.

Evidence includes `shipped-tokenization.json`, `shipped-reference-answers.json`,
`state-counterfactual-reference.json`, `frozen-bias-experiment.log`, and
`investigation-host-tests-v2.log` under ignored `work/tooling/`.

## Device ownership and cleanup

Both device runner sessions (`78929` and `20297`) exited successfully. No runner
from this investigation still owns the serial port. The five-condition run
returned KV to FP16 and unloaded. The subsequent controlled power run restored
original Adaptive mode, unloaded, disabled profiling and reported zero crashes.
All eight measured power samples used the same output tokens/answers within each
prompt. Effective throughput improved 2.68–2.70× at 240 MHz versus 80 MHz.
Original evidence is in `work/tooling/power-investigation.json` and its summary.

## Current experimental results

See [STATE_TRAINING_EXPERIMENTS.md](STATE_TRAINING_EXPERIMENTS.md) for four host
fine-tuning trials, counterfactual failures, retention proxies, production Do-stop
comparisons, and stale/incomplete command-label findings. These are exploratory
results, not qualified replacement models. Four checkpoints (~24 MiB each) are
retained for export/numerical follow-up; all compiler scratch was scoped temporary.

The XIAO completed all five model/KV conditions. See
[INVESTIGATION_FINDINGS.md](INVESTIGATION_FINDINGS.md) for final tables and
limitations. Explicit in-prompt name recall failed all ten trials. FP16/context32
freed 371 KiB relative to FP32/context32; INT8/context128 loaded with 478 KiB
free PSRAM. The separate FP32 profile attributes 90% of measured wall time to
matmul and 3% to attention. All observations are on the shipped model.

The separate power experiment captured CPU mode/frequency during generation;
the generic `system_snapshot` still omits them. Its speedup is a clock/policy
difference, not a kernel speedup. Shipped width 192 with group 128 uses the generic
unaligned Q8 path for most projections; group 64 is an optimization candidate,
not a demonstrated speedup. Current/installed-source kernels, model loader,
tokenizer and generation files are unchanged between 138c59fb and 9674eb49;
chat code adds event reporting only.
