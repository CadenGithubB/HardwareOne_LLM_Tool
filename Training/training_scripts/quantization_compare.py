#!/usr/bin/env python3
"""Compare INT8 export group sizes with a host-side FP16 weight reference.

FP16 weights are not exported or declared supported by LLM1 firmware. All
forward operations use FP32 activations; this measures stored-weight rounding.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
from transformers import GPT2LMHeadModel, AutoTokenizer
from answer_scorecard import load_suite, score, generate_with_model, digest
from check_export_parity import file_hash


def round_matrix(tensor, mode, group):
    x=tensor.detach().float().cpu().contiguous()
    if not torch.isfinite(x).all():raise ValueError('Weights must be finite')
    if mode=='fp16':
        rounded=x.half().float()
        if not torch.isfinite(rounded).all():raise ValueError('Weights overflow FP16')
        return rounded, x.numel()*2
    flat=x.numpy().reshape(-1);out=np.empty_like(flat);scales=[]
    for start in range(0,len(flat),group):
        values=flat[start:start+group]
        maximum=float(np.max(np.abs(values)))
        scale=maximum/127.0 if maximum else 1.0
        # JS worker computes q from a double scale and stores float32 scales.
        q=np.clip(np.floor(values.astype(np.float64)*(1.0/scale)+0.5),-128,127)
        out[start:start+group]=q.astype(np.float32)*np.float32(scale)
        scales.append(scale)
    return torch.from_numpy(out.reshape(x.shape)),x.numel()+4*len(scales)


def candidate(source, mode, group=128):
    model=copy.deepcopy(source)
    state=model.state_dict();original=source.state_dict()
    count=0;sse=0.0;maximum=0.0;storage=0;omitted=[]
    tied=source.config.tie_word_embeddings
    for name,t in original.items():
        if name=='lm_head.weight' and tied:continue
        if name.endswith('.bias') and any(p in name for p in ('.attn.c_attn.','.attn.c_proj.','.mlp.c_fc.','.mlp.c_proj.')):
            state[name]=torch.zeros_like(t)
            if torch.count_nonzero(t):omitted.append(name)
            continue
        if t.ndim!=2 or name=='transformer.wpe.weight':
            state[name]=t;storage+=4*t.numel();continue
        if name.endswith('attn.c_attn.weight'):
            parts=[]
            for part in t.split(source.config.n_embd,dim=1):
                rounded,size=round_matrix(part.T,mode,group);parts.append(rounded.T);storage+=size
            q=torch.cat(parts,dim=1)
        elif '.attn.c_proj.' in name or '.mlp.c_fc.' in name or '.mlp.c_proj.' in name:
            rounded,size=round_matrix(t.T,mode,group);q=rounded.T;storage+=size
        else:q,size=round_matrix(t,mode,group);storage+=size
        state[name]=q
        delta=(t.float()-q).double();count+=t.numel();sse+=float(delta.square().sum());maximum=max(maximum,float(delta.abs().max()))
    if tied:state['lm_head.weight']=state['transformer.wte.weight']
    model.load_state_dict(state);model.eval()
    # Each GPT-2 layer includes an FP32 dummy gate (not a checkpoint parameter).
    storage+=source.config.n_layer*4
    return model,{'matrix_rmse_vs_source':math.sqrt(sse/count),'matrix_max_abs_vs_source':maximum,
                  'tensor_payload_bytes':storage,'omitted_nonzero_projection_biases':omitted}


def tokenizer_bytes(path):
    raw=json.loads(Path(path).read_text());vocab=dict(raw['model']['vocab'])
    for t in raw.get('added_tokens',[]):vocab[t['content']]=t['id']
    merges=[]
    for pair in raw['model'].get('merges',[]):
        a,b=pair.split(' ',1) if isinstance(pair,str) else pair
        if all(s in vocab for s in (a,b,a+b)):merges.append((vocab[a],vocab[b],vocab[a+b]))
    extra=[]
    for t in raw.get('added_tokens',[]):
        s=t['content']
        if len(s)==2 and not(s.startswith('<') and s.endswith('>')) and all(ch in vocab for ch in s):
            m=(vocab[s[0]],vocab[s[1]],t['id'])
            if m not in merges:extra.append(m)
    strings=['']*(max(vocab.values())+1)
    for s,i in vocab.items():strings[i]=s
    return 8+sum(1+min(255,len(s.replace('Ġ',' ').replace('Ċ','\n').replace('ĉ','\t').encode())) for s in strings)+12*(len(merges)+len(extra))


def prompt_logits(model,tokenizer,suite):
    result=[]
    with torch.no_grad():
        for c in suite['cases']:
            ids=tokenizer.encode(c['prompt'],add_special_tokens=False)
            if not ids or len(ids)>=model.config.n_positions:raise ValueError('Prompt exceeds trained context')
            result.append(model(torch.tensor([ids]),use_cache=False).logits[0,-1].detach())
    return result


def compare(checkpoint,suite,groups,max_new_tokens=32):
    cfg=json.loads((checkpoint/'config.json').read_text())
    if cfg.get('model_type')!='gpt2':raise ValueError('Only GPT-2 checkpoints are supported')
    source,info=GPT2LMHeadModel.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',output_loading_info=True)
    if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):raise ValueError('Checkpoint did not load exactly')
    source=source.float().cpu().eval();tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    reference,metrics=candidate(source,'fp16')
    reference_logits=prompt_logits(reference,tokenizer,suite)
    models=[('fp16',None,reference,metrics)]
    results=[]
    for mode,group in [('fp16',None)]+[('int8',g) for g in groups]:
        if mode=='fp16':model,metrics=reference,models[0][3]
        else:model,metrics=candidate(source,mode,group)
        responses=generate_with_model(model,tokenizer,suite,max_new_tokens)
        logits=prompt_logits(model,tokenizer,suite)
        delta=[float((a-b).abs().max()) for a,b in zip(logits,reference_logits)]
        row={'mode':mode,'group_size':group,'deployable_weight_format':mode=='int8',
             **metrics,'max_logit_error_vs_fp16':max(delta),
             'next_token_agreement_vs_fp16':sum(int(a.argmax())==int(b.argmax()) for a,b in zip(logits,reference_logits))/len(logits),
             'scorecard':score(suite,responses),'responses':responses['responses']}
        if mode=='int8':
            blocks=2+11*source.config.n_layer+2+(0 if source.config.tie_word_embeddings else 1)
            row['estimated_llm1_bytes_without_metadata']=64+4+tokenizer_bytes(checkpoint/'tokenizer.json')+4*blocks+1+metrics['tensor_payload_bytes']
        else:row['storage_note']='Hypothetical FP16 matrix storage with FP32 positions/norms. No compatible firmware weight format or file produced.'
        results.append(row)
        if mode!='fp16':del model
    return {'schema_version':1,'reference':'FP16-rounded matrices, FP32 forward operations',
            'checkpoint_sha256':{p.name:file_hash(p) for p in checkpoint.glob('*.safetensors')},'candidates':results,
            'limitations':['All candidates omit projection biases to match current GPT-2 export semantics; this does not resolve the known training/export mismatch.',
                'No FP16 weight file is exported. INT8 file sizes are layout estimates excluding optional metadata.',
                'This is a host simulation of weight rounding, not integer activation kernels or on-device performance. Use device_benchmark.py for measured timing.']}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--suite',type=Path,required=True)
    p.add_argument('--groups',type=int,nargs='+',default=[32,64,128,256]);p.add_argument('--max-new-tokens',type=int,default=32);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    try:
        if not args.groups or any(g not in (32,64,128,256) for g in args.groups) or len(set(args.groups))!=len(args.groups):raise ValueError('Use unique supported group sizes: 32 64 128 256')
        if args.max_new_tokens<1:raise ValueError('Token limit must be positive')
        if args.output.resolve()==args.suite.resolve() or args.checkpoint.resolve() in args.output.resolve().parents:raise ValueError('Output cannot overwrite inputs')
        result=compare(args.checkpoint,load_suite(args.suite),args.groups,args.max_new_tokens);result['suite_sha256']=digest(args.suite)
        args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print('Compared FP16 reference with INT8 groups:',args.groups);return 0
    except (ValueError,OSError,KeyError) as e:print('ERROR:',e,file=sys.stderr);return 2


if __name__=='__main__':sys.exit(main())
