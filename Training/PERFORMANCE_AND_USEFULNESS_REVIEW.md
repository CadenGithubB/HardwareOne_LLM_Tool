# Performance and usefulness investigation — 2026-11-02

The highest-value next change is a stateful assistant layer: bounded conversation
context, explicit remembered facts, access to current device state, and validated
command selection. Faster generation alone will not address the missing memory.
This is an investigation and implementation proposal, not a claim that those
capabilities have been deployed.

## Findings from this project

Firmware inspected: the clean HardwareOne checkout used for XIAO firmware 0.99.99,
commit `138c59fb`, under
`~/.codex/worktrees/waveshare-integration/hardwareone`.
No board was opened, reset, flashed, or queried during this investigation.
In particular, the running P4 Eye was untouched. The conclusions describe that
source snapshot, not an audit of any later firmware running elsewhere.

### The displayed conversation is not model memory

`components/hardwareone/System_LLMChat.cpp:333` stores the user message in the chat
ring, but line 349 passes only `userPrompt` through framing to the backend.
`System_LLM.cpp:1550` clears the local KV cache and starts at position zero.
Consequently, the onboard model cannot use an earlier chat turn unless the caller
explicitly includes it in the current prompt. Increasing the context allocation
alone does not fix this. The UI history and model input currently serve different
purposes.

First fix: assemble a token-budgeted prompt from recent complete turns, preserving
the current question and reserving output tokens. Never trim arbitrary bytes from
the middle of a turn. Then add a small fact store outside the model: explicit user
facts, selected device/topic, current task, and last verified result. Each fact
needs source, update time, and replacement/deletion semantics. Live sensor/network
state must be refreshed rather than treated as a durable user fact.

Start with re-prefilling the selected history for correctness. KV reuse can come
later, with invalidation on model, tokenizer, history, or prompt changes. Blindly
retaining KV while restarting GPT-2 positions would produce incorrect inference.
A tiny model may still fail to use supplied history; evaluate this separately
from whether the history was supplied correctly.

### The corpus mostly teaches direct responses

A read-only audit of `hardwareone_training_package.zip` found:

| Measurement | Result |
|---|---:|
| Paragraph examples | 1,998 |
| Single-question paragraphs | 1,908 |
| Three-question paragraphs | 35 (1.75%) |
| Prose paragraphs | 55 |
| Extracted question/answer pairs | 2,013 |
| Command (`Do:`) pairs | 1,123 |
| Explanation (`A:`) pairs | 890 |
| Distinct normalized answers, retaining mode | 972 |
| Questions with multiple distinct answer strings | 12 |

The last count is a review queue, not proof of contradictions: different answer
wordings can be equivalent. There is some multi-turn training already; it is not
absent. However, it is a small fraction and the local chat path does not deliver
those earlier turns at inference time.

Using the **P4 smoke checkpoint tokenizer**, 525 paragraphs exceed 32 tokens and
51 exceed 64; none exceed 128. These counts include answers. They illustrate how
little space a 32-token total runtime window leaves, but are not exact token counts
for the separately shipped HelpAgent. Training at 128 does not make a 32-token
runtime window sufficient for the same exchanges. The existing trainer also prints
length statistics after padding; its `truncated_to_*` count is not a reliable count
of actual truncation. The audit measures unpadded lengths instead.

Training priorities: factual correction (“actually use B”), reference resolution
(“turn that one off”), missing-argument questions, changed device observations,
failed commands and recovery, and answers that depend on supplied observations.
Use counterfactual examples: same question, different state, different correct
answer. Hold out values and task combinations, not just superficial rewordings.
Keep factual lookup and live device state outside weights where practical.

### Simple retrieval helps latency, but this baseline is not accurate enough

I implemented a read-only BM25 experiment. For each eligible answer group it
holds out one question wording and indexes the remaining wordings plus answer.
Ambiguous normalized questions are excluded. There are 961 indexed records and
419 held-out queries. This is lookup of **known facts**, not novel-fact reasoning.

| Task | Queries | Top-1 exact answer | Top-1 with known A/Do mode filter | Top-3 with mode filter |
|---|---:|---:|---:|---:|
| Explanations | 127 | 22.0% | 27.6% | 52.0% |
| Commands | 292 | 39.4% | 47.3% | 70.9% |

Exact answer identity can undercount semantically equivalent results. Conversely,
the test contains known answers and related wordings, making it easier than real
unknown questions. It does not calibrate abstention or evaluate out-of-domain
queries. Mode filtering assumes the user or interface supplies A versus Do mode.

Median Python lookup was approximately **0.41 ms on this Mac**, not an ESP32
measurement. Serialized document text is **117,745 bytes**, excluding postings,
object overhead, and firmware allocations. This is evidence that a compact fact
store is worth exploring, not evidence of a production-ready retriever.

Next compare a curated intent/alias index and a small trained intent classifier
against this baseline. Prefer clarification when candidates are ambiguous. Return
verified facts directly when adequate; use the language model for phrasing only
when it adds value. Do not blindly execute the highest-ranked command.

### The device needs an observe/act/result path

The current Do mode produces a command for the UI Run button
(`System_LLMBackend.cpp:500`). That is useful, but it is not a loop that reads
current state, acts, verifies the result, and explains what happened.

Proposed flow:

1. Resolve the user's intent and required arguments using conversation state.
2. Check the command registry and available hardware, and ask for missing values.
3. Read relevant state through existing firmware APIs.
4. Present or perform the requested action through the existing authorization path.
5. Record the actual command result and verify the requested outcome.
6. Respond from those facts; report failed/unknown results explicitly.

For example, “is WiFi working?” needs current link/address/connectivity evidence,
not a memorized explanation of WiFi. “Try again” must resolve the prior operation,
not generate an unrelated answer. Responses containing exact numbers should use
the observed values directly rather than ask a tiny model to reconstruct them.

## Speed and memory opportunities

The shipped HelpAgent header is width 192, FFN 512, 16 layers, 3,282 vocabulary,
128 trained context. The selected P4 model is width 256, FFN 1280, 12 layers,
3,347 vocabulary, 256 context.

| Opportunity | Evidence and expected benefit | Required validation |
|---|---|---|
| FP16 KV before larger weights | Shipped model at context 128: KV drops from 3 MiB FP32 to 1.5 MiB FP16. P4 context 256: 6 MiB to 3 MiB. | Same model, prompts, context; memory, recall and latency. FP16 arithmetic/conversion is not guaranteed faster. |
| Fix FFN=1280 activation fallback | `LLM_ACTQ_MAX=1024` in `System_LLM_Kernels.cpp:53`; P4 down projection falls back to scalar float-activation math. It represents 33.1% of decode linear MACs. | Reusable bounded scratch, portable reference, logits/answers and section timings; do not enlarge S3 stack indiscriminately. MAC share is not measured time share. |
| Target-specific integer kernels | Current INT8×INT16 inner loops are scalar C; only FP32 matmul explicitly calls esp-dsp. | Compiler/disassembly inspection, S3/P4-specific kernels, tails/alignment, overflow bounds, shared format and reference tests. |
| Reduce unnecessary generation | Direct status/command results can avoid token generation; concise responses reduce total work. | Successful task latency, correct completion, no lost facts. |
| Smaller model versus deeper model | HelpAgent needs about 6.14M linear MACs/decode token; selected P4 needs about 11.87M, excluding attention and other work. | Compare distilled task models at equal task accuracy, not just file size or parameters. |
| Sampling heuristic ablations | Content boost defaults to +1.5 logits; repetition exemptions, n-gram bans and sentence taper modify output. | Same-model test with each change independently disabled; include factual repetition and commands. Temperature zero does not remove these other interventions. |
| KV reuse / grouped prefill | Repeated prompt processing can grow with conversation length. | Only after correct prompt assembly; measure first-answer latency and invalidation correctness. Classifier skipping during prefill already exists. |

Memory planner estimates for shipped HelpAgent with INT8 weights, group 128,
conservative hot-buffer placement and default reserves: context 128 FP16 totals
8,728,232 bytes, exceeding even nominal 8 MiB before measuring actual free memory.
INT8 KV totals 8,040,104 bytes, which is still not proof it fits. Do not allocate
from nominal capacity. These are planning estimates, not observed heap usage.

The existing profiler already records QKV, attention, FFN up/down, classifier,
KV packing, activation and norm times (`System_LLM.cpp:2244`). Use it on the real
HelpAgent for diagnosis, then disable it for timing comparisons. The earlier
random-model benchmark is not a production speed baseline and changed both
weight and KV precision, so it cannot isolate either effect.

## Recommended implementation order and acceptance tests

1. **Conversation input and explicit memory.** First reproduce two-turn recall;
   then test recall after distractor turns, correction, “forget that,” context
   eviction, cross-session isolation, and model reload. Measure both prompt
   inclusion and answer correctness. Pick explicit persistence rules rather than
   saving all chat text by default.
2. **Live state and one narrow useful workflow.** Start with diagnosing WiFi or
   reporting memory usage. Test working, disconnected, unavailable sensor,
   stale reading, missing argument, command failure and follow-up references.
   Score completion against actual resulting state, not a plausible sentence.
3. **Export parity before training.** Fix the omitted GPT-2 projection biases.
   For new runs, investigate zeroing and freezing only those projection biases
   throughout training, preserving the existing v2 representation. Existing
   checkpoints need a separately validated compatible/versioned solution; simply
   deleting learned biases afterward is not equivalent. Preserve legacy loading.
4. **Targeted training and intent retrieval.** Establish a frozen multi-turn/state
   suite, curate fact groups and aliases, then train compact models on state-based
   answers and short actions. Compare with deterministic lookup and abstention.
5. **Measured kernel optimization.** Obtain the real-model section profile, fix
   the wide-FFN fallback, then evaluate hardware kernels. Track median/p95 first
   useful answer time, task completion time, tokens/sec, peak memory and errors.

For the memory suite, include: “Call this device kitchen” → unrelated question →
“what did I call it?”; “actually call it garage” → recall garage; “forget that
name” → no recall; set a current device → “read its temperature”; a successful
operation followed by a failed retry → answer from the most recent result.
Require exact expected stored values and no cross-session leakage. A proposed
initial gate is at least 90% correct on 50 frozen domain scenarios, with zero
wrong automatic actions in that suite. This is a proposed release criterion,
not a guarantee about unseen requests or a result already achieved.

I would defer larger weight precision, a larger model, INT4 format work, and
broader general-knowledge training until these baselines exist. Precision cannot
supply missing history or live device data. S3 can remain a focused assistant;
more capable remote backends already exist in the project, but should be an
explicit optional mode rather than an assumed requirement.

## External research checked

[Espressif's quantization documentation](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html)
describes INT8, INT16 and mixed INT8-weight/INT16-activation deployment, with
chip-specific quantization behavior and its own `.espdl` format. This supports
investigating optimized mixed-precision kernels, not treating ESP-DL as a drop-in
replacement for LLM1 or assuming one device's numeric path matches another.

[KARD](https://arxiv.org/abs/2305.18395) studies combining retrieved knowledge with
reasoning distillation. Its reported 250M-parameter example is much larger than
our 6–12M-scale models; its results do not establish comparable reasoning ability
here. It motivates testing external knowledge and targeted training locally,
with our own memory, latency, and task-completion measurements.

## Reproduction and scope

```sh
.venv/bin/python Training/training_scripts/audit_usefulness.py \
  --package 'Training Material + Pre-trained Models/Training Materials/hardwareone-help-agent/hardwareone_training_package.zip' \
  --tokenizer out_p4_smoke --output work/tooling/new-usefulness-audit.json
```

The output records corpus/package/tokenizer hashes, counts, all retrieval cases,
and scope limitations. Local evidence: `work/tooling/usefulness-audit-mode-filtered.json`
and `work/tooling/usefulness-memory.json`. The audit does not modify training
packages, models, firmware, or device state. No claim of improved deployed speed,
reasoning, or memory is made by this research work.
