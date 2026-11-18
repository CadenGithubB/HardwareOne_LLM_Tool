# HardwareOne speed, memory and usefulness investigation

Investigation date: 2026-11-02. Tests cover the LLM tool and firmware checkout
`9674eb492cd050fb1abdabf4a03fa2017110abca`. Hardware measurements use only the
XIAO ESP32-S3 Sense, firmware 0.99.99, and its shipped HelpAgent. The running
P4 Eye was not accessed. No replacement firmware or trained model was deployed.

## What is limiting usefulness

**Conversation storage is disconnected from inference.** A host harness compiled
the production `chatBeginTurn` function with a recording backend. Four turns were
retained, but the next backend request omitted the name supplied earlier. The
local engine also clears its KV state for each request. Retaining a chat on
screen therefore does not establish model memory.

**Supplying history alone is insufficient.** On the XIAO, a prompt explicitly
containing “My name is Ada” failed name recall in all ten trials across five
KV/context configurations. An independent FP32 host reference also failed
supplied-name, WiFi-state and temperature counterfactuals. This points to both a
firmware input problem and a model behavior problem; merely increasing context
cannot be presented as a complete memory fix.

Four targeted fine-tuning trials reached at most 4/13 development state cases.
They improved forgetting and WiFi-state answers, but not unseen names,
corrections or temperatures. Wider training-value diversity did not fix this at
the tested budget. These results do not establish an architectural impossibility.
See [the training experiment report](STATE_TRAINING_EXPERIMENTS.md).

**Command selection is more promising than arbitrary-value recall.** On 73
current-corpus command examples excluded from experimental replay, exact labels
improved from 33/73 to 71/73 after applying production Do-mode stopping to host
generations. These are development/retention results, not unseen-task or on-device
qualification. No generated commands were executed.

The labels themselves need repair: 49 of 278 distinct command names lacked a
matching literal source registration, affecting 158 examples. Static scanning
cannot resolve every generated registration. Confirmed defects include removed
`opengamepad`/`closegamepad` commands and a bare `eitrackenable` label that queries
status instead of enabling tracking. Of 1,123 Do examples, 982 supply no arguments;
some are valid queries, while others cannot complete the requested operation.

## XIAO memory and latency measurements

All 6,536,573 bytes of the SD model were read back and matched to the local shipped
binary before the following experiment. Weights stayed identical; only KV format
and requested context changed. Two repetitions per prompt, one warmup per
condition, temperature zero, maximum 24 output tokens. Profiling ran separately.

| KV format | Context | Free PSRAM after load (KiB) | WiFi help effective tokens/s | Memory help effective tokens/s | Name recall |
|---|---:|---:|---:|---:|---:|
| FP32 | 32 | 588 | 0.707 | 0.720 | 0/2 |
| FP16 | 32 | 959 | 0.684 | 0.641 | 0/2 |
| INT8 | 32 | 1,127 | 0.752 | 0.700 | 0/2 |
| FP16 | 64 | 575 | 0.672 | 0.635 | 0/2 |
| INT8 | 128 | 478 | 0.771 | 0.722 | 0/2 |

These are medians of two samples, not tail-latency estimates. Firmware throughput
includes prompt processing and is not pure decode speed. The first experiment
did not record CPU frequency. Context 32 truncated the recall response sooner,
so differing output lengths are not equal-work speed comparisons. WiFi/memory
answers contained relevant phrases, but the 24-token cap can truncate them;
phrase presence does not prove a complete useful answer.

Observed first text took about 7 seconds for WiFi, 9 seconds for memory help,
and 22–24 seconds for the longer recall prompt. Serial transport and polling are
included. A separate FP32/context32 profile attributes 90% of elapsed time to
matrix multiplication and 3% to attention. Free PSRAM returned to 7,875 KiB after
unloading; the device reported zero crashes. Snapshots are not peak-memory or
largest-contiguous-block measurements.

FP16 means **16-bit floating-point KV storage**, distinct from INT16 weights or
activations. It is a reasonable memory-saving baseline here; this test did not
show a speed benefit over FP32. INT8 permits longer context, but broader numeric
and answer validation remains necessary before choosing it as the default.

## Confirmed CPU-frequency bottleneck

A separate controlled ABBA experiment used the same loaded model with FP16 KV,
context 64, and 24 output tokens: Adaptive, Performance, Performance, Adaptive.
Each block had an excluded warmup and one measurement per prompt. `power json`
confirmed 80 MHz during Adaptive generation and 240 MHz during Performance
generation. All measured answers and token counts matched across modes.

| Prompt | 80 MHz effective tokens/s | 240 MHz effective tokens/s | Throughput gain | First text, 80 → 240 MHz | Wall time, 80 → 240 MHz |
|---|---:|---:|---:|---:|---:|
| WiFi help | 0.697 | 1.871 | 2.68× | 7.40 → 3.02 s | 35.14 → 13.34 s |
| Memory help | 0.649 | 1.754 | 2.70× | 9.53 → 3.63 s | 37.61 → 14.07 s |

Values are medians of two measurements per mode/prompt. First text and wall time
include serial polling and the in-generation power query. This is an actual
mode/clock comparison, **not a deployed automatic-boost patch**. Energy use and
long-run thermal behavior were not measured. It reuses the preceding complete
model readback, with no intervening model writes by the investigation; it does
not claim a second fresh full-file verification.

The experiment restored original Adaptive mode, stopped/unloaded the model,
disabled profiling, and observed zero reported crashes. The automatic boost
candidate remains host-tested only. This is the strongest measured speed
opportunity found here, and should precede speculative kernel work.

## Prioritized engineering work

1. **Make CPU policy account for local inference.** Current Adaptive policy
   boosts speech/camera/recording but omits local LLM generation. A candidate
   using the existing local async owner flag passes eight targeted host cases
   and 696 existing power regression scenarios under sanitizers. The candidate
   is not applied to firmware and still needs saved-profile builds and lifecycle
   validation before deployment. Controlled physical clock results are recorded
   below.
2. **Introduce bounded, explicit memory and live state.** Forward a token-budgeted
   recent conversation window, and maintain exact user facts separately from
   generated text. Store corrections/deletions and session ownership explicitly.
   Obtain hardware state from current readings with availability/freshness fields.
   Given the copying failures, exact stored values should have a deterministic
   response path rather than relying entirely on model regeneration.
3. **Turn command answers into validated operations.** Derive the command catalog
   and argument requirements from current firmware; check runtime availability,
   ask for missing arguments, and report success only after execution succeeds.
   Establish tests for failed operations, retry, unavailable sensors, stale state,
   correction, forgetting and session isolation before enabling autonomous use.
4. **Train against repaired data and held-out task behavior.** Keep explanation,
   command selection and state-use scores separate. Preserve zero/frozen omitted
   projection biases for v2-compatible new training; a tiny trained-model export
   regression passes, but larger experimental checkpoints remain unqualified.
5. **Optimize the measured math bottleneck.** Investigate width-192/group-128
   unaligned Q8 and P4 FFN-1280's float activation fallback. The latter accounts
   for about one-third of linear MACs in that selected architecture, not a measured
   runtime fraction. Validate kernels against the portable reference and legacy
   S3 binaries, then measure on hardware. No P4 speed result is claimed.

## Acceptance criteria for the next implementation

- Power boost: local async generation requests the fast clock, completion and
  failure release it, remote/disabled LLM paths do not hold it, and saved S3/P4
  profiles build. Reproduce the physical speed gain without permanently raising
  the idle clock.
- Memory: remember an unseen name, replace it after a correction, forget it on
  request, and keep sessions isolated. Record exactly what reaches inference.
  Distinguish deterministic fact retrieval from model-generated answers.
- Useful actions: correctly handle a changed sensor reading, unavailable sensor,
  missing required argument, rejected command and retry. Never report completion
  solely because a command string was generated.
- Model release: use a new untouched evaluation set, validate exports and legacy
  loading, then repeat actual-device quality, timing and memory measurements.
  The ten candidate scenarios in `evaluation/memory_state_scenarios.json` are
  a starting specification, not a passing runtime suite.

## Evidence and limits

Raw ignored evidence is under `work/tooling/`; reproducible harnesses are under
`Training/tests/` and `Training/training_scripts/`. Key reports include
`helpagent-investigation-v2.json`, `helpagent-investigation-summary.json`,
`firmware-chat-memory.json`, `firmware-q8-audit.json`,
`llm-power-policy-regression.json`, `power-investigation.json`,
`power-investigation-summary.json`, and the state-training reports linked above.
The full readback SHA-256 is
`6333abdac8c5c517b47ebd7ca58459c3d98321634b3771c27c3831e9bf4bd9ef`.

Production Q8 kernels passed 96 synthetic cases across aligned/unaligned widths
and multiple group sizes with independent numerical bounds and ASan/UBSan.
Firmware history-serving, tokenizer-loader, load-policy and home-menu host checks
also passed. These checks establish specific numerical and API properties;
they do not establish conversational intelligence or full device parity.

All 56 LLM-tool Python regression tests passed at investigation completion;
`git diff --check` was clean. The firmware checkout remained unchanged.
