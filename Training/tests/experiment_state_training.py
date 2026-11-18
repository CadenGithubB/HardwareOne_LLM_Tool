#!/usr/bin/env python3
"""Controlled host-only fine-tuning experiment on decoded shipped weights.

Tests supplied-context use, not automatic chat memory or real device actions.
Uses production firmware tokenization. Never modifies the source binary/firmware.
"""
import argparse,hashlib,json,random,re,struct,subprocess,sys,tempfile,time,zipfile
from pathlib import Path
import torch
from transformers import GPT2Config,GPT2LMHeadModel
from check_shipped_tokenization import MAIN
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training_scripts'))
from check_export_parity import read_llm1

def examples(names,temps,held=False):
 rows=[]
 for name in names:
  for question in ('What is my name?','Tell me my name.'):
   rows.append({'kind':'recall','prompt':f'Q: My name is {name}.\nA: OK.\nQ: {question}\nA:','answer':name})
  rows.append({'kind':'correction','prompt':f'Q: My name is Alex.\nA: OK.\nQ: Actually my name is {name}.\nA: OK.\nQ: What is my name?\nA:','answer':name})
  rows.append({'kind':'forget','prompt':f'Q: My name is {name}.\nA: OK.\nQ: Forget my name.\nA: OK.\nQ: What is my name?\nA:','answer':'I do not know.'})
 for value in temps:
  rows.append({'kind':'temperature','prompt':f'Q: The temperature reading is {value} degrees.\nA: OK.\nQ: What is the temperature?\nA:','answer':f'{value} degrees.'})
 for state in ('connected','disconnected'):
  question='What is the WiFi state?' if held else 'Is WiFi connected?'
  rows.append({'kind':'wifi','prompt':f'Q: WiFi is {state}.\nA: OK.\nQ: {question}\nA:','answer':state+'.'})
 return rows

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--firmware',type=Path,required=True);p.add_argument('--binary',type=Path,required=True);p.add_argument('--package',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=40);p.add_argument('--diverse',action='store_true');p.add_argument('--balanced',action='store_true');a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=False)
 torch.manual_seed(937);torch.set_num_threads(2);rng=random.Random(937)
 train=examples(['Ada','Eve','Iris','Milo','Noah','Lena','Theo','Nina'],['20','22','24','26'])
 if a.diverse:
  name_rng=random.Random(791);names=set()
  while len(names)<64:
   name=''.join(name_rng.choice('bcdfghjklmnprstv')+name_rng.choice('aeiou') for _ in range(name_rng.choice([2,3]))).capitalize()
   if name not in ('Nora','Omar','Luca','Jade'):names.add(name)
  train=examples(sorted(names),[str(n) for n in range(100) if n not in (21,23,25)])
 test=examples(['Nora','Omar'],['21','23','25'],True)
 with zipfile.ZipFile(a.package) as z:corpus=z.read('training_data/hardwareone_rich.txt').decode()
 rows=[r.strip() for r in re.split(r'\n\s*\n',corpus) if len(re.findall(r'^Q:',r,re.M))==1]
 forbidden=re.compile(r'\b(?:Nora|Omar|21|23|25)\b',re.I)
 rows=[r for r in rows if not forbidden.search(r)];rng.shuffle(rows);rows=rows[:256]
 assert not any(forbidden.search(r['prompt']+' '+r['answer']) for r in train)
 faq=[{'kind':'faq','prompt':'Q: What is WiFi?\nA:','required':['wireless','router','network']},
      {'kind':'faq','prompt':'Q: How do I check memory?\nA:','required':['memsample','memreport']}]
 (a.output/'train-cases.json').write_text(json.dumps(train,indent=2));(a.output/'frozen-test-cases.json').write_text(json.dumps(test,indent=2))
 (a.output/'replay.txt').write_text('\n\n'.join(rows))
 texts=[r['prompt']+' '+r['answer'] for r in train]+rows+[r['prompt'] for r in test+faq]
 sys.path.insert(0,str(a.firmware/'components/hardwareone/test/host'))
 from test_llm_tokenizer_loader import generate
 cpp=generate().split('\nnamespace {',1)[0]+MAIN
 with tempfile.TemporaryDirectory(prefix='hw1-state-tokenizer-') as folder:
  folder=Path(folder);(folder/'encode.cpp').write_text(cpp)
  subprocess.run(['clang++','-std=c++17','-O1',str(folder/'encode.cpp'),'-o',str(folder/'encode')],check=True)
  payload=b''.join(struct.pack('<I',len(b))+b for b in (t.encode() for t in texts))
  raw=subprocess.run([str(folder/'encode'),str(a.binary)],input=payload,capture_output=True,check=True)
 ids=[json.loads(line) for line in raw.stdout.decode().splitlines()];assert len(ids)==len(texts)
 meta,weights,tokens,_=read_llm1(a.binary)
 cfg=GPT2Config(vocab_size=meta['vocab'],n_positions=meta['context'],n_embd=meta['dim'],n_layer=meta['layers'],n_head=meta['heads'],n_inner=meta['hidden'],tie_word_embeddings=meta['tied'],bos_token_id=0,eos_token_id=0)
 cfg._attn_implementation='eager';model=GPT2LMHeadModel(cfg).float()
 state=model.state_dict()
 for name in state:
  if name in weights:state[name]=weights[name]
  elif name.endswith('.bias'):state[name]=torch.zeros_like(state[name])
  else:raise ValueError('Missing non-bias '+name)
 model.load_state_dict(state,strict=True)
 frozen=[]
 for name,param in model.named_parameters():
  if name.endswith('.bias') and any(s in name for s in ('.attn.c_attn.','.attn.c_proj.','.mlp.c_fc.','.mlp.c_proj.')):
   assert torch.count_nonzero(param)==0;param.requires_grad_(False);frozen.append(name)
 def normalize(s):return ' '.join(re.findall(r'\w+',s.casefold()))
 def evaluate():
  model.eval();results=[]
  with torch.no_grad():
   for c,prompt_ids in zip(test+faq,ids[len(train)+len(rows):]):
    output=[]
    for _ in range(min(24,64-len(prompt_ids)+1)):
     nxt=int(model(torch.tensor([prompt_ids+output]),use_cache=False).logits[0,-1].argmax())
     if nxt in (0,3):break
     output.append(nxt)
    pieces=[bytes([int(tokens[t][3:5],16)]) if re.fullmatch(rb'<0x[0-9A-Fa-f]{2}>',tokens[t]) else tokens[t] for t in output]
    answer=b''.join(pieces).decode('utf-8',errors='replace')
    ok=normalize(answer)==normalize(c['answer']) if 'answer' in c else any(re.search(r'(?<!\w)'+re.escape(s)+r'(?!\w)',answer,re.I) for s in c['required'])
    results.append({**c,'actual_answer':answer,'pass':ok,'input_tokens':len(prompt_ids),'generated_ids':output})
  return results
 def persist(): (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 report={'stage':'baseline','scope':__doc__,'seed':937,'diverse':a.diverse,'balanced':a.balanced,'evaluation_use':'Exploratory development comparison; not an untouched release test','steps':a.steps,'learning_rate':5e-5,'source_binary_sha256':hashlib.sha256(a.binary.read_bytes()).hexdigest(),
 'frozen_test_sha256':hashlib.sha256((a.output/'frozen-test-cases.json').read_bytes()).hexdigest(),'torch_version':torch.__version__,
 'train_state_cases':len(train),'replay_cases':len(rows),'frozen_projection_biases':len(frozen),'losses':[]}
 report['before']=evaluate();persist();print('Baseline',sum(r['pass'] for r in report['before']), '/',len(report['before']),flush=True)
 sequences=[x+[0] for x in ids[:len(train)+len(rows)] if len(x)<meta['context']]
 assert len(sequences)==len(train)+len(rows),'Do not silently truncate this experiment'
 opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=5e-5)
 report['stage']='training';persist();started=time.monotonic()
 by_kind={k:[i for i,c in enumerate(train) if c['kind']==k] for k in sorted({c['kind'] for c in train})}
 kind_rng=random.Random(941);value_rng=random.Random(947);replay_rng=random.Random(949)
 for step in range(a.steps):
  chosen=[rng.randrange(len(train)) for _ in range(4)]+[rng.randrange(len(train),len(sequences)) for _ in range(4)]
  if a.balanced:
   chosen=[value_rng.choice(by_kind[kind_rng.choice(sorted(by_kind))]) for _ in range(4)]+[len(train)+replay_rng.randrange(len(rows)) for _ in range(4)]
  batch=[sequences[i] for i in chosen];width=max(map(len,batch));inputs=[];labels=[];masks=[]
  for sequence in batch:
   last=max(i for i,t in enumerate(sequence) if t in (4,5))
   inputs.append(sequence+[0]*(width-len(sequence)));labels.append([-100]*(last+1)+sequence[last+1:]+[-100]*(width-len(sequence)))
   masks.append([1]*len(sequence)+[0]*(width-len(sequence)))
  model.train();opt.zero_grad();loss=model(torch.tensor(inputs),attention_mask=torch.tensor(masks),labels=torch.tensor(labels)).loss
  loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();report['losses'].append(float(loss.detach()))
  if (step+1)%10==0: print('Step',step+1,'loss',report['losses'][-1],flush=True);persist()
 report['training_seconds']=time.monotonic()-started;report['after']=evaluate();report['stage']='complete'
 report['projection_biases_still_zero']=all(torch.count_nonzero(p)==0 for n,p in model.named_parameters() if n in frozen)
 model.save_pretrained(a.output/'checkpoint');persist()
 print('After',sum(r['pass'] for r in report['after']),'/',len(report['after']),flush=True)
 for before,after in zip(report['before'],report['after']):print(after['kind'],before['pass'],'->',after['pass'],repr(after['actual_answer']),flush=True)
if __name__=='__main__':main()
