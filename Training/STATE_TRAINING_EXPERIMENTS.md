# State-training experiments — 2026-11-02

These are exploratory host experiments using a copy of the decoded shipped
HelpAgent weights. They do not change the deployed model or implement chat memory,
observe hardware, or execute generated commands. They test whether this model can
use supplied facts after targeted fine-tuning.

## Protocol

`tests/experiment_state_training.py` loads the shipped INT8 binary into an FP32
GPT-2 reference, using the actual firmware tokenizer. Unrepresented projection
biases are zero and remain frozen. Normalization biases and other weights train.
The original binary is unchanged. Each batch mixes four state examples and four
existing corpus examples; the latter are sampled from 256 replay paragraphs.
Learning rate is 0.00005; random seeds, data and losses are recorded.

The narrow set has 38 examples using eight names and four temperatures, plus
forgetting, correction and connected/disconnected states. The diverse set has
355 examples, including 64 generated names and 97 temperatures. Both exclude the
development names Nora/Omar and temperatures 21/23/25 from training and replay.
The balanced comparison chooses state categories uniformly and independently
samples replay, with the same category/replay seeds across the two runs.

Evaluation has 13 state cases and two existing help prompts. State cases require
exact normalized target answers. The two help checks only require a relevant
phrase; they are not broad factual-quality validation. Prompts explicitly contain
the facts, with a 64-token host context and 24-token output cap. Firmware content
boost, repetition rules, activation/KV quantization and admission gates are absent.

The development cases were inspected during investigation. Their files remain
fixed and hashed, but they are **not an untouched release test**. Unseen values
in known templates test a narrow kind of generalization, not general reasoning.

## Results

| Training | State cases passed | Name recall | Corrections | Temperatures | Forgetting | WiFi state | Help phrase checks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shipped decoded weights | 0/13 | 0/4 | 0/2 | 0/3 | 0/2 | 0/2 | 2/2 |
| Narrow, 40 steps | 2/13 | 0/4 | 0/2 | 0/3 | 2/2 | 0/2 | 2/2 |
| Narrow, 400 steps | 4/13 | 0/4 | 0/2 | 0/3 | 2/2 | 2/2 | 2/2 |
| Narrow, balanced, 400 steps | 4/13 | 0/4 | 0/2 | 0/3 | 2/2 | 2/2 | 2/2 |
| Diverse, balanced, 400 steps | 4/13 | 0/4 | 0/2 | 0/3 | 2/2 | 2/2 | 2/2 |

The narrow 400-step model answers unseen names with training-set names such as
Nina or Iris, and unseen temperatures with 20 or 26. Broader examples at the same
step budget did not solve this. The result does not prove that copying is beyond
this architecture; it shows that these quick fine-tunes do not establish reliable
arbitrary-value memory. Final batch loss can be low while these tests fail.

All projection biases remained zero. The small separate eight-step regression
experiment passes exact FP32 export parity through the actual browser writer.
These larger experimental checkpoints have not yet been re-quantized, exported,
or qualified on hardware. They lack a reconstructed HF tokenizer; use their
recorded source binary and firmware tokenizer when reproducing the experiment.

## Existing-domain and command checks

A further 128 SHA-sorted single-question corpus paragraphs were selected,
excluding exact rows replayed in any experiment. These contain 55 explanations
and 73 command examples. This is a current-corpus retention proxy, not proof of
the original shipped model's training set, unseen-fact evaluation, or correctness
of the corpus itself.

| Model | Mean answer-token negative log-likelihood (lower is better) | Raw exact command labels | Exact labels after production Do stopping |
|---|---:|---:|---:|
| Shipped decoded | 1.844 | 0/73 | 33/73 |
| Narrow, 40 steps | 0.962 | 0/73 | 6/73 |
| Narrow, 400 steps | 0.347 | 70/73 | 70/73 |
| Narrow, balanced, 400 steps | 0.352 | 70/73 | 70/73 |
| Diverse, balanced, 400 steps | 0.338 | 71/73 | 71/73 |

Raw greedy output often starts with the right command and then rambles. Therefore,
0/73 raw exact matches is **not** evidence of zero command knowledge. To assess
that confound, `check_command_stopping.py` compiles the actual firmware Do-mode
stop block under ASan/UBSan and applies it to the saved token sequences. This
isolates stopping; it does not reproduce the rest of firmware sampling or bypass
model capability admission on a device. Nothing is executed.

Fine-tuning is promising for concise command selection, but there is a separate
label-quality problem:

- A static scan found no matching literal command registration for **49 of 278**
  command names in the corpus, affecting **158 of 1,123** Do examples. The scan
  does not resolve generated registrations or conditional builds, so this is a
  review list, not a claim that every unmatched command is absent at runtime.
- Current source explicitly says `opengamepad`/`closegamepad` were removed in favor
  of `openinput`/`closeinput` (`i2csensor_seesaw_oled.h:145`). The corpus still uses
  the old names.
- For “enable EI object tracking,” the label is bare `eitrackenable`. The current
  handler treats no argument as a status query; the experimental model's
  `eitrackenable 1` is more appropriate to the requested action even though the
  exact-label scorer marks it wrong (`System_EdgeImpulse.cpp:2046`).
- `espnowsendraw` is another unmatched label. The alternative generated
  `espnowsend` cannot be credited as the requested operation without validating
  semantics and collecting required peer/message arguments.
- **982 of 1,123** Do examples are bare command names. Some are valid queries;
  others need arguments. Label matching is not proof of task completion.

Before training a production command assistant, derive command names and argument
requirements from current firmware, validate availability, and include examples
that ask for missing arguments. Use live observations and explicit structured
memory for exact values. Let the model choose among validated operations and help
with phrasing, rather than relying on it to reconstruct arbitrary stored values.

## Evidence and reproduction

Scripts are under `Training/tests/`:
`experiment_state_training.py`, `check_replay_retention.py`, and
`check_command_stopping.py`. Each accepts `--help`. The static source audit is
`Training/training_scripts/audit_command_corpus.py`.

Ignored evidence under `work/tooling/` includes four `state-training-*` run
folders, `state-training-comparison.json`, `state-training-command-ids.json`,
`state-training-command-stopping.json`, and `command-corpus-source-audit.json`.
Each run currently retains one approximately 24 MiB experimental checkpoint for
possible numerical/export follow-up, plus the exact data, configuration and
results. None is an approved replacement model. Host training took about
3.5 seconds for 40 steps and 37–44 seconds for 400 steps in these runs; these are
Mac training measurements, not ESP32 inference measurements.
