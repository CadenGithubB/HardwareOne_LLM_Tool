"""Create a deterministic tiny diagnostic fixture, NOT a trained answer model.

Uses the browser's production writer through export_fixture.cjs. Requires Node.
Outputs are disposable; keep them outside Git.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_tiny_model_gpu import train_bpe_tokenizer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    checkpoint=out/'checkpoint'
    checkpoint.mkdir()
    corpus=out/'corpus.txt'
    corpus.write_text(('Q: What is WiFi?\nA: WiFi is wireless networking.\n\n'
                       'Q: How do I check memory?\nDo: memory\n\n'
                       'Q: What is a sensor?\nA: A sensor measures something.\n\n')*10)
    tokenizer=train_bpe_tokenizer([corpus],128,checkpoint)
    torch.manual_seed(1729)
    model=GPT2LMHeadModel(GPT2Config(vocab_size=len(tokenizer),n_positions=64,
        n_embd=32,n_layer=2,n_head=4,n_inner=64,bos_token_id=0,eos_token_id=0))
    model.save_pretrained(checkpoint)
    fixture={'config':dict(dim=32,hidden_dim=64,n_layers=2,n_heads=4,n_kv_heads=4,
                          vocab_size=len(tokenizer),seq_len=64,arch_type=1),
             'group_size':32,'tied':True,'tokenizer_json':json.loads((checkpoint/'tokenizer.json').read_text()),
             'weights':{k:v.flatten().tolist() for k,v in model.state_dict().items()}}
    for quant,name in [(0,'parity-fp32.bin'),(1,'parity-int8.bin')]:
        fixture['quant']=quant
        source=out/'fixture.json'
        source.write_text(json.dumps(fixture))
        subprocess.run(['node',str(Path(__file__).with_name('export_fixture.cjs')),str(source),str(out/name)],check=True)
    source.unlink()
    (out/'prompts.json').write_text(json.dumps(['Q: What is WiFi?\nA:','Q: How do I check memory?\nDo:'],indent=2)+'\n')


if __name__=='__main__':
    main()
