#!/usr/bin/env python3
"""Run decoded shipped weights with firmware-tokenized prompts in a host reference.

This isolates raw model behavior; it does not emulate firmware activation/KV
quantization, prompt rewriting, content boost, repetition penalties or refusal.
"""
import argparse,hashlib,json,re,sys
from pathlib import Path
import torch
from transformers import GPT2Config,GPT2LMHeadModel
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training_scripts'))
from check_export_parity import read_llm1

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--binary',type=Path,required=True);p.add_argument('--tokenization',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 inputs=json.loads(a.tokenization.read_text());sha=hashlib.sha256(a.binary.read_bytes()).hexdigest()
 if inputs['binary_sha256']!=sha:raise ValueError('Tokenization belongs to another binary')
 torch.set_num_threads(1)
 meta,weights,tokens,_=read_llm1(a.binary)
 cfg=GPT2Config(vocab_size=meta['vocab'],n_positions=meta['context'],n_embd=meta['dim'],n_layer=meta['layers'],n_head=meta['heads'],n_inner=meta['hidden'],tie_word_embeddings=meta['tied'],bos_token_id=0,eos_token_id=0)
 cfg._attn_implementation='eager';model=GPT2LMHeadModel(cfg).float().eval()
 state=model.state_dict()
 omitted=[]
 for name in state:
  if name in weights:state[name]=weights[name]
  elif name.endswith('.bias'):state[name]=torch.zeros_like(state[name]);omitted.append(name)
  else:raise ValueError('Unrepresented weight '+name)
 model.load_state_dict(state,strict=True)
 rows=[]
 with torch.no_grad():
  for context in (32,64,128):
   for prompt in inputs['benchmark_prompts']:
    ids=prompt['ids'];generated=[]
    for _ in range(min(24,context-len(ids)+1)):
     nxt=int(model(torch.tensor([ids+generated]),use_cache=False).logits[0,-1].argmax())
     if nxt in (0,3):break
     generated.append(nxt)
    pieces=[]
    for i in generated:
     t=tokens[i]
     if re.fullmatch(rb'<0x[0-9A-Fa-f]{2}>',t):t=bytes([int(t[3:5],16)])
     pieces.append(t)
    rows.append({'context':context,'prompt':prompt['prompt'],'input_tokens':len(ids),'generated_ids':generated,'answer':b''.join(pieces).decode('utf-8',errors='replace')})
 result={'binary_sha256':sha,'scope':__doc__,'omitted_biases_zeroed':omitted,'samples':rows}
 a.output.write_text(json.dumps(result,indent=2)+'\n')
 for r in rows:print(r['context'],r['prompt'].splitlines()[-2],repr(r['answer']))
if __name__=='__main__':main()
