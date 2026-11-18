import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'training_scripts'))
from check_export_parity import compare, read_llm1, tokenizer_check


class ExportParityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        torch.manual_seed(3)
        self.model = GPT2LMHeadModel(GPT2Config(vocab_size=8, n_positions=24,
            n_embd=8, n_layer=2, n_head=2, n_inner=16, bos_token_id=0, eos_token_id=0))
        vocab = {'<eos>':0, '<unk>':1, 'hello':2, 'world':3, 'Q':4, ':':5, 'A':6, 'test':7}
        tok = Tokenizer(models.WordLevel(vocab, unk_token='<unk>'))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        PreTrainedTokenizerFast(tokenizer_object=tok, eos_token='<eos>', unk_token='<unk>').save_pretrained(self.root)
        self.tokens = list(vocab)

    def export(self, quant=0, tied=True):
        self.model.save_pretrained(self.root)
        c = self.model.config
        token_blob = struct.pack('<II', c.vocab_size, 0)
        for t in self.tokens:
            b = t.encode()
            token_blob += bytes([len(b)]) + b
        fixture = {'config':dict(dim=c.n_embd, hidden_dim=c.n_inner, n_layers=c.n_layer,
                     n_heads=c.n_head, n_kv_heads=c.n_head, vocab_size=c.vocab_size,
                     seq_len=c.n_positions, arch_type=1), 'quant':quant, 'group_size':6,
                   'tied':tied, 'tokenizer':list(token_blob),
                   'weights':{k:v.flatten().tolist() for k,v in self.model.state_dict().items()}}
        inp, out = self.root/'fixture.json', self.root/'model.bin'
        inp.write_text(json.dumps(fixture))
        subprocess.run(['node', str(Path(__file__).with_name('export_fixture.cjs')), str(inp), str(out)], check=True)
        return out

    def test_production_fp32_writer_matches_zero_bias_checkpoint(self):
        report = compare(self.root, self.export(), ['hello world'], steps=3)
        self.assertTrue(report['pass'])
        self.assertEqual(report['device_validation'], 'not_run')

    def test_nonzero_projection_bias_fails_even_with_loose_tolerance(self):
        with torch.no_grad():
            self.model.transformer.h[0].mlp.c_proj.bias.fill_(0.25)
        report = compare(self.root, self.export(), ['hello world'], steps=2, atol=100, rtol=100)
        self.assertFalse(report['pass'])
        self.assertTrue(any(b['nonzero'] for b in report['omitted_biases']))

    def test_training_with_frozen_projection_biases_preserves_v2_parity(self):
        # Investigation of a compatible NEW-training route, not a repair for
        # existing checkpoints. Norm biases must still learn and be exported.
        frozen = []
        for name, parameter in self.model.named_parameters():
            if name.endswith('.bias') and any(part in name for part in
                    ('.attn.c_attn.', '.attn.c_proj.', '.mlp.c_fc.', '.mlp.c_proj.')):
                with torch.no_grad():
                    parameter.zero_()
                parameter.requires_grad_(False)
                frozen.append(name)
        self.assertEqual(len(frozen), 8)
        optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad], lr=0.005)
        ids = torch.tensor([[4, 5, 2, 6, 5, 3, 0]])
        self.model.train()
        for _ in range(8):
            optimizer.zero_grad()
            self.model(ids, labels=ids).loss.backward()
            optimizer.step()
        self.assertGreater(int(torch.count_nonzero(self.model.transformer.ln_f.bias)), 0)
        self.assertTrue(all(torch.count_nonzero(self.model.state_dict()[name]) == 0
                            for name in frozen))
        self.model.eval()
        self.assertTrue(compare(self.root, self.export(), ['hello world'], steps=3)['pass'])

    def test_int8_partial_groups_report_quantization_error(self):
        binary = self.export(quant=1)
        meta, weights, _, _ = read_llm1(binary)
        self.assertEqual(meta['group_size'], 6)
        delta = (weights['transformer.wte.weight'] - self.model.transformer.wte.weight).abs().max()
        self.assertGreater(delta, 0)
        self.assertLess(delta, 0.001)
        report = compare(self.root, binary, ['hello world'], steps=2)
        self.assertFalse(report['pass'])
        self.assertGreater(report['prompts'][0]['logits']['max_abs'], 0)

    def test_untied_classifier_preserved(self):
        self.model.config.tie_word_embeddings = False
        self.model.lm_head.weight = torch.nn.Parameter(torch.randn_like(self.model.lm_head.weight)*0.02)
        self.assertTrue(compare(self.root, self.export(tied=False), ['hello'], steps=2)['pass'])

    def test_corrupt_and_truncated_binaries_fail(self):
        binary = self.export()
        original = binary.read_bytes()
        for data in (original[:63], original[:-1], original+b'x', b'BAD!'+original[4:]):
            binary.write_bytes(data)
            with self.assertRaises(ValueError):
                read_llm1(binary)

    def test_wrong_token_bytes_fail(self):
        binary = self.export()
        _, _, tokens, merges = read_llm1(binary)
        tokens[2] = b'wrong'
        self.assertFalse(tokenizer_check(self.root, tokens, merges)['pass'])

    def test_legacy_v1_without_norm_biases(self):
        binary = self.export()
        original = binary.read_bytes()
        offset = 64 + struct.unpack_from('<I', original, 24)[0]
        offset += 4 + struct.unpack_from('<I', original, offset)[0]
        legacy = bytearray(original[:offset])
        legacy[4] = 1
        omit = {3, 9, 14, 20, 25}  # two layers' norm betas and final beta
        for index in range(26):
            count = struct.unpack_from('<I', original, offset)[0]
            end = offset + 4 + 4*count
            if index not in omit:
                legacy.extend(original[offset:end])
            offset = end
        legacy.extend(original[offset:])
        binary.write_bytes(legacy)
        self.assertTrue(compare(self.root, binary, ['hello'], steps=2)['pass'])

    def test_context_overflow_rejected(self):
        with self.assertRaisesRegex(ValueError, 'never silently truncated'):
            compare(self.root, self.export(), ['hello ' * 30])

    def test_missing_checkpoint_weights_are_not_silently_initialized(self):
        from safetensors.torch import load_file, save_file
        binary = self.export()
        path = self.root / 'model.safetensors'
        weights = load_file(path)
        del weights['transformer.h.0.mlp.c_fc.bias']
        save_file(weights, path, metadata={'format':'pt'})
        with self.assertRaisesRegex(ValueError, 'did not load exactly'):
            compare(self.root, binary, ['hello'])

    def test_shipped_legacy_binaries_readable(self):
        root = Path(__file__).resolve().parents[2] / 'Training Material + Pre-trained Models/Trained + Ready Models'
        files = list(root.rglob('*.bin'))
        self.assertEqual(len(files), 3)
        for p in files:
            meta, _, tokens, _ = read_llm1(p)
            self.assertEqual(meta['vocab'], len(tokens))


if __name__ == '__main__':
    unittest.main()
