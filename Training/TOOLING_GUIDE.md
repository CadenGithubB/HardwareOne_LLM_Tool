# Training and device validation tools

Accepted items 1, 2, 3, 4, 6, 8, 9, and 10 are implemented. Desktop preview
(item 5) and a general command-line converter (item 7) are excluded.
Run commands from the repository root. Python examples use the training virtual
environment; Node examples require Node on PATH. Every tool has `--help`.

## 1. Export parity

See [PARITY_CHECKER.md](PARITY_CHECKER.md) and [PARITY_STATUS.md](PARITY_STATUS.md).
The existing GPT-2 exporter omits projection biases. The checker exposes this;
these additions do not resolve it or qualify the P4 model for production training.

## 2. Memory planner

Open `index.html`, load a checkpoint, and expand the device RAM panel. Select
context, KV precision, tied embeddings, and measured free/largest PSRAM blocks.
Optional internal-memory measurements determine whether hot activations fit
internally. Reserves and overhead are explicit allowances. Blank measurements
produce “needs measurements”; nominal board capacity cannot establish fit.

Inspect an existing binary without changing it:

```sh
node Training/training_scripts/memory_plan.cjs --binary model.bin --device s3 --context 128 --kv fp16 --free-mib 6 --largest-mib 5 --output ram.json
```

The report includes weights/scales, tokenizer, KV, activations, auxiliary memory,
reserves, contiguous allocations, and maximum context under supplied budgets.
Fragmentation and allocation order still require real-device validation. Choose
tied/untied to match the intended export; this planner does not change the format.

## 3. Answer scorecards

`Training/evaluation/hardwareone.json` is a starter rubric, not a validated release
gate. Cases have unique `id`, `topic`, `group_id`, exact framed `prompt`, and
`required_facts` (`id`, `any_of` phrases), `expected_commands`, or
`refusal_phrases`. Optional `forbidden_phrases` flag known incorrect claims.
Commands are compared as complete strings and never executed.

```sh
.venv/bin/python Training/training_scripts/answer_scorecard.py --suite Training/evaluation/hardwareone.json --checkpoint checkpoint --output scorecard.json
.venv/bin/python Training/training_scripts/answer_scorecard.py --suite suite.json --responses answers.json --baseline previous.json --output comparison.json
```

Responses use `{"responses":[{"id":"case-id","answer":"..."}]}`. Missing
answers fail. Reports include per-topic results, failures, and baseline changes;
baselines must use the exact suite hash. Exit 1 means rubric failures; exit 2
means invalid input. Phrase matching is not semantic entailment: review claims
and expand the rubric using authoritative project knowledge.

## 4. Grouped splits before tokenization

Both trainers now apply `--val-frac` to raw grouped rows before tokenizer fitting
and sequence packing. Validation is packed separately; a fine-tune tokenizer
stays fixed. `split_manifest.json` records row hashes, groups, and partitions.
Identical normalized rows/questions/answers are connected automatically.
Different wording expressing the same fact needs an explicit shared group ID.

```sh
.venv/bin/python Training/training_scripts/grouped_split.py --text corpus.txt --val-frac 0.1 --test-frac 0.1 --seed 42 --output split
```

Use `--split-groups groups.json` in either trainer, or `--groups groups.json` in
the split tool. The JSON object maps every raw stripped row's SHA-256 to a group
ID. Partial maps are rejected. Too few groups fails rather than silently falling
back to a leaky row split. Keep frozen test data out of subsequent training.

## 6. Repeated device benchmarks

`device_benchmark.py run` reads a JSON spec with `schema_version:1`,
`device_serial`, `suite` (path), positive `repetitions`, `warmups`,
`max_new_tokens`, `timeout_seconds`, and `models`. Each model requires `name`,
`binary` (local path), `device_path`, `context`, and `kv_precision`
(`fp32`, `fp16`, or `int8`). Paths are relative to the spec directory.
Models must already be uploaded; complete read-back must match local bytes.
Use the identity-locked upload/setup process in PARITY_CHECKER.md.

```sh
python Training/training_scripts/device_benchmark.py run --spec benchmark.json --port /dev/cu.usbmodemXXXX --output benchmark-result.json
python Training/training_scripts/device_benchmark.py compare benchmark-result.json another-result.json --output comparison.json
```

Use a Python environment with pyserial and ephemeral credential environment
variables described in PARITY_CHECKER.md. Reports preserve firmware identity,
actual context, memory snapshots, warmups, repeated samples, firmware tokens/sec,
observed first-text latency, and rubric results. USB/polling latency is an upper
bound, not firmware time-to-first-token; memory snapshots are not peak traces.
Successful measurement does not imply correct answers. Comparison requires the
same suite hash. Serials listed in the git-ignored `protected_devices.txt` (or the
`HW1_PROTECTED_SERIALS` environment variable) are rejected, which keeps the
running P4 Eye excluded. No P4 hardware result is claimed.

## 8. INT8 versus a 16-bit reference

```sh
.venv/bin/python Training/training_scripts/quantization_compare.py --checkpoint checkpoint --suite suite.json --groups 32 64 128 256 --output quantization.json
```

FP16 is the 16-bit floating-point reference. The tool rounds matrix weights to
FP16 and executes FP32 host operations, comparing INT8 group sizes against it.
Reports include storage estimates, matrix/logit errors, next-token agreement,
and answer rubrics. Positions and norms stay FP32. FP16 weights are **not** an
existing LLM1 weight format: no FP16 device binary is produced. Firmware FP16 KV
cache is a separate supported setting. This is neither INT16 inference nor a
simulation of integer activation kernels. All candidates omit projection biases
to match current export semantics, with nonzero omissions reported.

## 9. Run history, cards, and conversion provenance

Both trainers write `run_manifest.json`, `run_history/<id>.json`, and
`MODEL_CARD.md` with corpus/code/artifact hashes, configuration, seed, split,
loss history, and completion state. An orderly failed exit records failure;
a process killed abruptly may leave `running`, which is not proof it is alive.

```sh
.venv/bin/python Training/training_scripts/experiment_history.py list --root training-runs --output history.json
.venv/bin/python Training/training_scripts/experiment_history.py attach --run checkpoint/run_manifest.json --kind scorecard --artifact scorecard.json
```

Attachment kinds are `binary`, `scorecard`, `benchmark`, and `parity`. Checkpoint
hashes are checked when the report supplies them; otherwise association is
explicitly manual, not proof of model identity. Include `run_manifest.json` when
dropping a training folder into the converter. Its JSON sidecar hashes actual
inputs and output and verifies source files against the run. Missing WebCrypto
or mismatched hashes are marked unverified. Model bytes and legacy formats are
unchanged. No credentials should be placed in training arguments or manifests.

## 10. Reviewed failures to training additions

Use separate development and frozen suites with disjoint IDs and fact groups.

```sh
.venv/bin/python Training/training_scripts/failure_review.py queue --scorecard dev-scorecard.json --dev-suite dev.json --frozen-suite frozen.json --output review.json
```

Review each entry against a trustworthy reference. Supply `corrected_answer`,
`reviewer`, `source_note`, optional unframed `additional_questions`, and set
`status` to `approved` only after review. Pending/rejected entries are skipped.

```sh
.venv/bin/python Training/training_scripts/failure_review.py promote --queue review.json --dev-suite dev.json --frozen-suite frozen.json --corpus corpus.txt --output reviewed-additions
```

Promotion checks suite hashes, source identity, frozen-question overlap,
conflicting answers, duplicates, and near duplicates. It emits candidate
`training_additions.txt`, a review report, and group IDs without editing existing
corpora or suites. Near duplicates require deliberate `--accept-near-duplicates`;
frozen overlap and conflicting answers remain blocking. Similarity checks are
lexical, not semantic guarantees. The additions' group map covers only new rows;
merge it with a complete corpus map before passing `--split-groups`.

## Verification and evidence

46 Python regression tests passed, plus Node tests for planner calculations,
all three legacy binaries, provenance hashes, and the actual browser RAM handler.
Both trainers completed one-step grouped train/validation smoke runs with complete
run manifests; artifact hashes and disjoint group partitions were verified.
Scorecard generation, hash-checked attachment, history export, benchmark comparison,
and pending-review CLI flow were exercised. Synthetic approval and conflict/frozen
protections are regression-tested; no real failures were automatically approved.

The XIAO completed two samples after a warmup in each configuration: FP32 weights
with FP32 KV, and INT8 weights with FP16 KV, both context 32. These tiny random
models scored zero on the answer rubric; they establish measurement plumbing,
not production quality or a controlled precision speed comparison. Local evidence
is retained under ignored `work/tooling/` and `work/parity/`. P4 Eye was not accessed
for these additions. Production training and full P4 validation remain outstanding.

```sh
python -m unittest discover -s Training/tests -p 'test_*.py'
node Training/tests/test_memory_planner.cjs
node Training/tests/test_provenance.cjs
node Training/tests/test_planner_ui.cjs
```
