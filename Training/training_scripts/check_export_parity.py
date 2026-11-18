#!/usr/bin/env python3
"""Read-only GPT-2 checkpoint / LLM1 v1-v2 export comparison.

The reconstructed model checks export semantics, not firmware kernel accuracy.
It never changes a checkpoint, binary, or model format.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np
import torch
from transformers import GPT2LMHeadModel, PreTrainedTokenizerFast


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class BinaryReader:
    def __init__(self, data):
        self.data, self.pos = data, 0

    def take(self, size):
        if size < 0 or size > len(self.data) - self.pos:
            raise ValueError(f"Truncated binary at byte {self.pos}: need {size} bytes")
        result = self.data[self.pos:self.pos + size]
        self.pos += size
        return result

    def number(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]


def read_llm1(path):
    r = BinaryReader(Path(path).read_bytes())
    h = r.take(64)
    if h[:4] != b'LLM1':
        raise ValueError('Not an LLM1 binary')
    version, quant = h[4:6]
    if version not in (1, 2) or quant not in (0, 1) or h[21] != 1:
        raise ValueError('Supported: GPT-2 LLM1 v1/v2, FP32 or INT8; other formats are not guessed')
    group, dim, hidden = struct.unpack_from('<HHH', h, 6)
    layers, heads, kv_heads = h[12:15]
    vocab = struct.unpack_from('<I', h, 15)[0]
    context = struct.unpack_from('<H', h, 19)[0]
    if not all((dim, hidden, layers, heads, vocab, context)) or dim % heads or heads != kv_heads:
        raise ValueError('Invalid or unsupported GPT-2 geometry')
    if quant and not group:
        raise ValueError('INT8 group size must be positive')
    r.take(struct.unpack_from('<I', h, 24)[0])
    t = BinaryReader(r.take(r.number('<I')))
    nv, nm = t.number('<I'), t.number('<I')
    if nv != vocab:
        raise ValueError('Tokenizer vocabulary differs from model header')
    tokens = [t.take(t.number('<B')) for _ in range(nv)]
    merges = [struct.unpack('<III', t.take(12)) for _ in range(nm)]
    if t.pos != len(t.data) or any(max(m) >= nv for m in merges):
        raise ValueError('Invalid tokenizer payload / merge ID')
    weights = {}

    def tensor(name, shape, fp32=False):
        n = math.prod(shape)
        if r.number('<I') != n:
            raise ValueError(f'Tensor element count mismatch: {name} at byte {r.pos - 4}')
        if quant and not fp32:
            count = (n + group - 1) // group
            scales = np.frombuffer(r.take(count * 4), dtype='<f4').copy()
            if not np.isfinite(scales).all() or (scales < 0).any():
                raise ValueError(f'Invalid quantization scales: {name}')
            q = np.frombuffer(r.take(n), dtype=np.int8).astype(np.float32)
            values = q * np.repeat(scales, group)[:n]
        else:
            values = np.frombuffer(r.take(n * 4), dtype='<f4').copy()
        if not np.isfinite(values).all():
            raise ValueError(f'Non-finite tensor: {name}')
        weights[name] = torch.from_numpy(values.reshape(shape))
        return weights[name]

    tensor('transformer.wte.weight', (vocab, dim))
    tensor('transformer.wpe.weight', (context, dim), True)
    for i in range(layers):
        p = f'transformer.h.{i}.'
        tensor(p + 'ln_1.weight', (dim,), True)
        if version >= 2:
            tensor(p + 'ln_1.bias', (dim,), True)
        qkv = [tensor(p + name, (dim, dim)).T for name in ('q', 'k', 'v')]
        weights[p + 'attn.c_attn.weight'] = torch.cat(qkv, dim=1)
        for name in ('q', 'k', 'v'):
            del weights[p + name]
        weights[p + 'attn.c_proj.weight'] = tensor(p + 'attn.c_proj.weight', (dim, dim)).T
        tensor(p + 'ln_2.weight', (dim,), True)
        if version >= 2:
            tensor(p + 'ln_2.bias', (dim,), True)
        gate = tensor(p + 'gate', (1,), True)
        if gate.item() != 0:
            raise ValueError('GPT-2 dummy gate is not zero')
        del weights[p + 'gate']
        weights[p + 'mlp.c_fc.weight'] = tensor(p + 'mlp.c_fc.weight', (hidden, dim)).T
        weights[p + 'mlp.c_proj.weight'] = tensor(p + 'mlp.c_proj.weight', (dim, hidden)).T
    tensor('transformer.ln_f.weight', (dim,), True)
    if version >= 2:
        tensor('transformer.ln_f.bias', (dim,), True)
    tied = r.number('<B')
    if tied not in (0, 1):
        raise ValueError('Invalid LM-head flag')
    if tied:
        weights['lm_head.weight'] = weights['transformer.wte.weight']
    else:
        tensor('lm_head.weight', (vocab, dim))
    if r.pos != len(r.data):
        raise ValueError(f'Unexpected trailing bytes: {len(r.data) - r.pos}')
    return dict(version=version, quant=quant, group_size=group, dim=dim,
                hidden=hidden, layers=layers, heads=heads, vocab=vocab,
                context=context, tied=bool(tied)), weights, tokens, merges


def tokenizer_check(folder, tokens, merges):
    raw = json.loads((Path(folder) / 'tokenizer.json').read_text())
    vocab = dict(raw['model']['vocab'])
    vocab.update({t['content']: t['id'] for t in raw.get('added_tokens', [])})
    expected = [None] * len(tokens)
    for text, idx in vocab.items():
        if idx >= len(tokens):
            return {'pass': False, 'reason': 'Checkpoint token ID outside exported vocabulary'}
        expected[idx] = text.replace('Ġ', ' ').replace('Ċ', '\n').replace('ĉ', '\t').encode()
    token_errors = [i for i, (a, b) in enumerate(zip(expected, tokens)) if a != b]
    expected_merges = []
    missing = 0
    for pair in raw['model'].get('merges', []):
        a, b = pair.split(' ', 1) if isinstance(pair, str) else pair
        if all(s in vocab for s in (a, b, a + b)):
            expected_merges.append((vocab[a], vocab[b], vocab[a + b]))
        else:
            missing += 1
    # The browser prepends explicit two-character added-token merge rules.
    # Accept only those documented additions, never arbitrary extra merges.
    synthetic = []
    for token in raw.get('added_tokens', []):
        text = token['content']
        if (len(text) == 2 and not (text.startswith('<') and text.endswith('>'))
                and all(ch in vocab for ch in text)):
            merge = (vocab[text[0]], vocab[text[1]], token['id'])
            if merge not in expected_merges:
                synthetic.append(merge)
    expected_merges = synthetic + expected_merges
    return {'pass': not token_errors and expected_merges == merges and not missing,
            'mismatched_token_ids': token_errors, 'merges_match': expected_merges == merges,
            'unrepresentable_merges': missing,
            'synthetic_added_token_merges': len(synthetic),
            'scope': 'Payload vocabulary and ordered merges only; device encoding must be checked separately'}


def error_metrics(a, b, atol, rtol):
    a, b = a.detach().float(), b.detach().float()
    if a.shape != b.shape:
        return {'pass': False, 'reason': 'shape mismatch'}
    delta = (a - b).abs()
    return {'pass': bool(torch.allclose(a, b, atol=atol, rtol=rtol)),
            'max_abs': delta.max().item(), 'rmse': delta.square().mean().sqrt().item()}


def forward_trace(model, ids):
    capture, handles = {}, []
    def hook(name):
        def record(module, inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            capture[name] = value.detach().clone()
        return record
    for name, module in model.named_modules():
        if name.endswith(('ln_1', 'attn', 'ln_2', 'mlp', 'ln_f')):
            handles.append(module.register_forward_hook(hook(name)))
    try:
        with torch.no_grad():
            logits = model(torch.tensor([ids]), use_cache=False).logits[0]
    finally:
        for h in handles:
            h.remove()
    return logits, capture


def greedy(model, ids, steps, stops):
    generated = []
    with torch.no_grad():
        for _ in range(min(steps, model.config.n_positions - len(ids))):
            token = int(model(torch.tensor([ids + generated]), use_cache=False).logits[0, -1].argmax())
            generated.append(token)
            if token in stops:
                break
    return generated


def compare(folder, binary, prompts, steps=16, atol=1e-5, rtol=1e-4):
    meta, weights, tokens, merges = read_llm1(binary)
    declared = json.loads((Path(folder) / 'config.json').read_text())
    if declared.get('model_type') != 'gpt2':
        raise ValueError('Only GPT-2 checkpoints are supported')
    source, loading = GPT2LMHeadModel.from_pretrained(folder, local_files_only=True,
        attn_implementation='eager', output_loading_info=True)
    if any(loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
        raise ValueError(f'Checkpoint did not load exactly: {loading}')
    source = source.float().cpu().eval()
    c = source.config
    actual = (c.n_embd, c.n_inner or 4*c.n_embd, c.n_layer, c.n_head, c.vocab_size, c.n_positions)
    expected = tuple(meta[k] for k in ('dim', 'hidden', 'layers', 'heads', 'vocab', 'context'))
    if actual != expected:
        raise ValueError(f'Checkpoint/header geometry mismatch: {actual} != {expected}')
    if c.model_type != 'gpt2' or c.activation_function != 'gelu_new':
        raise ValueError('Only standard GPT-2 with gelu_new is currently supported')
    if (c.layer_norm_epsilon != 1e-5 or not c.scale_attn_weights
            or c.scale_attn_by_inverse_layer_idx or c.reorder_and_upcast_attn):
        raise ValueError('Checkpoint uses attention/normalization options not represented by LLM1')
    exported = copy.deepcopy(source)
    exported.config.tie_word_embeddings = meta['tied']
    # Explicitly untie before loading so a distinct classifier cannot overwrite embeddings.
    exported.lm_head.weight = torch.nn.Parameter(torch.zeros_like(exported.lm_head.weight))
    state = exported.state_dict()
    omitted = []
    source_state = source.state_dict()
    for name in state:
        if name in weights:
            state[name] = weights[name]
        elif name.endswith('.bias'):
            state[name] = torch.zeros_like(state[name])
            omitted.append({'name': name, 'max_abs': source_state[name].abs().max().item(),
                            'nonzero': int(torch.count_nonzero(source_state[name]))})
        else:
            raise ValueError(f'Unmapped checkpoint tensor: {name}')
    exported.load_state_dict(state)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(folder, local_files_only=True)
    source_files = sorted(p for p in Path(folder).iterdir() if p.name in ('config.json', 'tokenizer.json')
                          or p.suffix == '.safetensors' or p.name.startswith('pytorch_model'))
    report = {'schema_version': 1, 'binary_sha256': file_hash(binary),
              'checkpoint_sha256': {p.name: file_hash(p) for p in source_files if p.is_file()},
              'format': meta, 'tolerances': {'atol': atol, 'rtol': rtol},
              'device_validation': 'not_run', 'tokenizer': tokenizer_check(folder, tokens, merges),
              'omitted_biases': omitted,
              'tensor_comparison': {n: error_metrics(source_state[n], w, atol, rtol) for n, w in weights.items()},
              'prompts': [],
              'scope': 'PyTorch versus decoded export semantics; excludes firmware activation quantization, sampling modifications, and runtime memory/timing'}
    stops = {tokenizer.eos_token_id}
    q_ids = tokenizer.encode('Q:', add_special_tokens=False)
    if len(q_ids) == 1:
        stops.add(q_ids[0])
    for prompt in prompts:
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if not ids or len(ids) >= meta['context']:
            raise ValueError('Each prompt must have 1..context-1 tokens; prompts are never silently truncated')
        a, ah = forward_trace(source, ids)
        b, bh = forward_trace(exported, ids)
        ag, bg = greedy(source, ids, steps, stops), greedy(exported, ids, steps, stops)
        report['prompts'].append({'prompt': prompt, 'input_ids': ids,
            'logits': error_metrics(a, b, atol, rtol),
            'intermediates': {n: error_metrics(ah[n], bh[n], atol, rtol) for n in ah},
            'source_next_token': int(a[-1].argmax()), 'export_next_token': int(b[-1].argmax()),
            'source_generated_ids': ag, 'export_generated_ids': bg,
            'source_answer': tokenizer.decode(ag), 'export_answer': tokenizer.decode(bg),
            'generated_ids_match': ag == bg,
            'reference_prompt_logits': {str(pos): b[pos].tolist() for pos in range(len(ids))
                                        if pos <= 1 or pos % 8 == 0},
            'reference_last_logits': b[-1].tolist()})
    report['pass'] = (report['tokenizer']['pass'] and not any(x['nonzero'] for x in omitted)
        and all(x['pass'] for x in report['tensor_comparison'].values())
        and all(p['logits']['pass'] and p['generated_ids_match']
                and all(x['pass'] for x in p['intermediates'].values()) for p in report['prompts']))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--prompts', type=Path, required=True, help='JSON array of exact prompt strings, including Q:/A: framing')
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--max-new-tokens', type=int, default=16)
    p.add_argument('--atol', type=float, default=1e-5)
    p.add_argument('--rtol', type=float, default=1e-4)
    args = p.parse_args()
    try:
        if args.max_new_tokens < 1 or not all(math.isfinite(v) and v >= 0 for v in (args.atol, args.rtol)):
            raise ValueError('Token limit must be positive; tolerances must be finite and nonnegative')
        prompts = json.loads(args.prompts.read_text())
        dest = args.report.resolve()
        if dest in (args.binary.resolve(), args.prompts.resolve()) or args.checkpoint.resolve() in dest.parents:
            raise ValueError('Report must be outside the checkpoint and must not overwrite an input')
        if not isinstance(prompts, list) or not prompts or not all(isinstance(s, str) for s in prompts):
            raise ValueError('Prompts must be a nonempty JSON array of strings')
        report = compare(args.checkpoint, args.binary, prompts, args.max_new_tokens, args.atol, args.rtol)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(f"{'PASS' if report['pass'] else 'FAIL'}: {args.report}; device validation not run")
        return 0 if report['pass'] else 1
    except (ValueError, OSError, KeyError, RuntimeError) as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
