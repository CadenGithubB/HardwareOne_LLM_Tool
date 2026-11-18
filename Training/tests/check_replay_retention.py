#!/usr/bin/env python3
"""Compare answer likelihood on corpus rows excluded from experimental replay.

This is a retention proxy on the current corpus, not a factual correctness score,
proof of the shipped model's original training set, or unseen-fact evaluation.
"""
import argparse,hashlib,json,re,struct,subprocess,sys,tempfile,zipfile
from pathlib import Path
import torch
from transformers import GPT2Config,GPT2LMHeadModel
from check_shipped_tokenization import MAIN
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training_scripts'))
from check_export_parity import read_llm1

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--firmware',type=Path,required=True);p.add_argument('--binary',type=Path,required=True);p.add_argument('--package',type=Path,required=True);p.add_argument('--runs',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 torch.set_num_threads(2)
 excluded={r.strip() for run in a.runs for r in re.split(r'\n\s*\n',(run/'replay.txt').read_text()) if r.strip()}
 with zipfile.ZipFile(a.package) as z:corpus=z.read('training_data/hardwareone_rich.txt').decode()
 rows=[r.strip() for r in re.split(r'\n\s*\n',corpus) if r.strip() and r.strip() not in excluded and len(re.findall(r'^Q:',r,re.M))==1]
 rows=sorted(rows,key=lambda r:hashlib.sha256(r.encode()).hexdigest())
 sys.path.insert(0,str(a.firmware/'components/hardwareone/test/host'))
 from test_llm_tokenizer_loader import generate
 with tempfile.TemporaryDirectory(prefix='hw1-retention-tokenizer-') as d:
  d=Path(d);(d/'check.cpp').write_text(generate().split('\nnamespace {',1)[0]+MAIN)
  subprocess.run(['clang++','-std=c++17','-O1',str(d/'check.cpp'),'-o',str(d/'check')],check=True)
  payload=b''.join(struct.pack('<I',len(b))+b for b in (r.encode() for r in rows))
  result=subprocess.run([str(d/'check'),str(a.binary)],input=payload,capture_output=True,check=True)
 ids=[json.loads(line) for line in result.stdout.decode().splitlines()];assert len(ids)==len(rows)
 chosen=[(r,x+[0]) for r,x in zip(rows,ids) if len(x)<96 and any(t in (4,5) for t in x)][:128]
 meta,weights,vocabulary,_=read_llm1(a.binary)
 cfg=GPT2Config(vocab_size=meta['vocab'],n_positions=meta['context'],n_embd=meta['dim'],n_layer=meta['layers'],n_head=meta['heads'],n_inner=meta['hidden'],tie_word_embeddings=meta['tied'],bos_token_id=0,eos_token_id=0)
 cfg._attn_implementation='eager'
 model=GPT2LMHeadModel(cfg);state=model.state_dict()
 for name in state:
  if name in weights:state[name]=weights[name]
  elif name.endswith('.bias'):state[name]=torch.zeros_like(state[name])
  else:raise ValueError(name)
 model.load_state_dict(state,strict=True)
 def evaluate(model):
  model.eval();losses=[]
  with torch.no_grad():
   for first in range(0,len(chosen),8):
    batch=chosen[first:first+8];width=max(len(x) for _,x in batch);inputs=[];labels=[]
    for row,sequence in batch:
     last=max(i for i,t in enumerate(sequence) if t in (4,5))
     inputs.append(sequence+[0]*(width-len(sequence)));labels.append([-100]*(last+1)+sequence[last+1:]+[-100]*(width-len(sequence)))
    logits=model(torch.tensor(inputs),use_cache=False).logits[:,:-1]
    labels=torch.tensor(labels)[:,1:]
    loss=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),labels.reshape(-1),ignore_index=-100,reduction='none').reshape(labels.shape)
    for (row,_),l,y in zip(batch,loss,labels):
     losses.append({'row_sha256':hashlib.sha256(row.encode()).hexdigest(),'mode':'Do:' if '\nDo:' in row else 'A:',
                    'loss_sum':float(l.sum()),'tokens':int((y!=-100).sum())})
  summary={}
  for mode in ('all','A:','Do:'):
   subset=[x for x in losses if mode=='all' or x['mode']==mode];tokens=sum(x['tokens'] for x in subset)
   summary[mode]={'examples':len(subset),'answer_tokens':tokens,'mean_answer_nll':sum(x['loss_sum'] for x in subset)/tokens if tokens else None}
  commands=[]
  with torch.no_grad():
   for row,sequence in chosen:
    if '\nDo:' not in row:continue
    last=max(i for i,t in enumerate(sequence) if t==5);prompt=sequence[:last+1];generated=[]
    for _ in range(min(16,64-len(prompt)+1)):
     nxt=int(model(torch.tensor([prompt+generated]),use_cache=False).logits[0,-1].argmax())
     if nxt in (0,3):break
     generated.append(nxt)
    pieces=[bytes([int(vocabulary[t][3:5],16)]) if re.fullmatch(rb'<0x[0-9A-Fa-f]{2}>',vocabulary[t]) else vocabulary[t] for t in generated]
    answer=b''.join(pieces).decode('utf-8',errors='replace').strip();expected=row.split('\nDo:',1)[1].strip()
    commands.append({'question':row.split('\nDo:',1)[0],'expected':expected,'actual':answer,'exact_match':answer==expected,'input_tokens':len(prompt),'generated_ids':generated})
  return {'summary':summary,'examples':losses,'command_generation':{'exact_matches':sum(r['exact_match'] for r in commands),'cases':len(commands),'outputs':commands,'scope':'Host greedy decode at context 64, max 16 output tokens; exact command string comparison. Nothing executes.'}}

 report={'scope':__doc__,'source_binary_sha256':hashlib.sha256(a.binary.read_bytes()).hexdigest(),
  'selection':'128 SHA-sorted single-question paragraphs, <96 tokens, excluding exact rows replayed by any listed experiment.',
  'rows':[r for r,_ in chosen],'models':{'shipped_decoded':evaluate(model)}}
 del model
 for run in a.runs:
  model=GPT2LMHeadModel.from_pretrained(run/'checkpoint',local_files_only=True,attn_implementation='eager').float()
  report['models'][run.name]={'checkpoint_sha256':hashlib.sha256((run/'checkpoint/model.safetensors').read_bytes()).hexdigest(),**evaluate(model)}
  del model
 a.output.write_text(json.dumps(report,indent=2)+'\n')
 for name,result in report['models'].items():print(name,json.dumps(result['summary']),'exact commands',result['command_generation']['exact_matches'],'/',result['command_generation']['cases'])
if __name__=='__main__':main()
