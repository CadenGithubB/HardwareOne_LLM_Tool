import json
import sys
import tempfile
from pathlib import Path
import unittest
import torch
from transformers import GPT2Config,GPT2LMHeadModel
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training_scripts'))
from quantization_compare import round_matrix,candidate

class QuantizationTests(unittest.TestCase):
 def test_js_rounding_and_partial_groups(self):
  x=torch.tensor([[127.,.5,-.5,0.,1.]])
  q,size=round_matrix(x,'int8',4)
  self.assertEqual(q.tolist(),[[127.,1.,0.,0.,1.]])
  self.assertEqual(size,13)
 def test_fp16_storage(self):
  x=torch.tensor([[.1234567,1.0]])
  q,size=round_matrix(x,'fp16',32)
  self.assertEqual(size,4);self.assertTrue(torch.equal(q,x.half().float()))
 def test_bias_omission_is_reported(self):
  model=GPT2LMHeadModel(GPT2Config(vocab_size=8,n_embd=8,n_inner=16,n_head=2,n_layer=1,n_positions=16))
  with torch.no_grad():model.transformer.h[0].mlp.c_proj.bias.fill_(.25)
  out,stats=candidate(model,'int8',32)
  self.assertEqual(len(stats['omitted_nonzero_projection_biases']),1)
  self.assertEqual(out.transformer.h[0].mlp.c_proj.bias.abs().max(),0)
  self.assertEqual(model.transformer.h[0].mlp.c_proj.bias.abs().max(),.25)

if __name__=='__main__':unittest.main()
