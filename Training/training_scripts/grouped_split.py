#!/usr/bin/env python3
"""Split raw examples by fact group BEFORE tokenization or block packing."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys


def row_id(text):return hashlib.sha256(text.strip().encode()).hexdigest()

def canonical(text):return ' '.join(re.findall(r'\w+|[^\w\s]',text.casefold()))


def split_rows(rows, val_frac, seed=42, explicit=None, test_frac=0):
    if not rows or not all(isinstance(r,str) and r.strip() for r in rows):raise ValueError('Rows must be nonempty text')
    if not all(math.isfinite(f) and 0<=f<1 for f in (val_frac,test_frac)) or val_frac+test_frac>=1:
        raise ValueError('Validation/test fractions must be nonnegative and sum to less than 1')
    parent=list(range(len(rows)))
    def find(i):
        while i!=parent[i]:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):parent[find(a)]=find(b)
    keys={}
    for i,text in enumerate(rows):
        rid=row_id(text)
        identifiers=['row:'+canonical(text)]
        # Connect all questions/answers within a multi-turn paragraph. Exact
        # normalized answers group their differently worded questions together.
        chunks=re.split(r'(?m)^(Q:|A:|Do:)\s*',text)
        for k in range(1,len(chunks)-1,2):
            value=canonical(chunks[k+1])
            if value:identifiers.append(('question:' if chunks[k]=='Q:' else 'answer:')+value)
        if explicit is not None:
            if rid not in explicit or not isinstance(explicit[rid],str) or not explicit[rid].strip():
                raise ValueError('Explicit groups must cover every row SHA256: '+rid)
            identifiers.append('explicit:'+explicit[rid])
        for key in identifiers:
            if key in keys:union(i,keys[key])
            else:keys[key]=i
    groups={}
    for i in range(len(rows)):groups.setdefault(find(i),[]).append(i)
    ordered=sorted(groups.values(),key=lambda inds:min(row_id(rows[i]) for i in inds))
    random.Random(seed).shuffle(ordered)
    n_parts=1+int(val_frac>0)+int(test_frac>0)
    if len(ordered)<n_parts:raise ValueError('Too few independent fact groups for requested splits; no row-level fallback')
    assignments={'train':[],'validation':[],'test':[]}
    cursor=0
    for part,frac in [('test',test_frac),('validation',val_frac)]:
        if not frac:continue
        target=len(rows)*frac
        required_remaining=1+int(part=='test' and val_frac>0)
        while cursor<len(ordered)-required_remaining:
            g=ordered[cursor]
            current=len(assignments[part])
            if current and abs(current-target)<=abs(current+len(g)-target):break
            assignments[part].extend(g);cursor+=1
    for g in ordered[cursor:]:assignments['train'].extend(g)
    for part,frac in [('validation',val_frac),('test',test_frac)]:
        if frac and not assignments[part]:raise ValueError('Could not allocate a nonempty '+part+' split')
    group_ids={}
    for inds in ordered:
        gid=hashlib.sha256('\n'.join(sorted({row_id(rows[i]) for i in inds})).encode()).hexdigest()
        for i in inds:group_ids[i]=gid
    manifest={'schema_version':1,'seed':seed,'requested_fractions':{'validation':val_frac,'test':test_frac},
        'method':'connected components of explicit groups and exact normalized questions/answers',
        'limitations':'Different answers expressing the same fact need an explicit shared group ID. No semantic grouping is claimed.',
        'groups':len(ordered),'partitions':{part:[{'row_sha256':row_id(rows[i]),'group_id':group_ids[i]} for i in sorted(indices)] for part,indices in assignments.items()}}
    return {part:sorted(indices) for part,indices in assignments.items()},manifest


def prepare_training_split(args, dataset, out_dir):
    if not math.isfinite(args.val_frac) or not 0<=args.val_frac<1:raise ValueError('--val-frac must be in [0,1)')
    if not args.val_frac:
        if args.split_groups:raise ValueError('--split-groups requires --val-frac > 0')
        return dataset,None,None
    rows=list(dataset['text'])
    explicit=json.loads(args.split_groups.read_text()) if args.split_groups else None
    indices,manifest=split_rows(rows,args.val_frac,args.seed,explicit)
    manifest['tokenizer_fit']='training partition only (or fixed fine-tune tokenizer)'
    (out_dir/'split_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    train_path=out_dir/'_split_train.txt'
    train_path.write_text('\n\n'.join(rows[i] for i in indices['train'])+'\n')
    print(f"Grouped raw split: {len(indices['train'])} train / {len(indices['validation'])} validation rows; {manifest['groups']} fact groups")
    return dataset.select(indices['train']),dataset.select(indices['validation']),train_path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--text',nargs='+',type=Path,required=True);p.add_argument('--groups',type=Path)
    p.add_argument('--val-frac',type=float,default=.1);p.add_argument('--test-frac',type=float,default=0)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    try:
        rows=[b.strip() for f in args.text for b in re.split(r'\n\s*\n',f.read_text()) if b.strip()]
        explicit=json.loads(args.groups.read_text()) if args.groups else None
        indices,manifest=split_rows(rows,args.val_frac,args.seed,explicit,args.test_frac)
        args.output.mkdir(parents=True,exist_ok=False)
        for part,ids in indices.items():(args.output/(part+'.txt')).write_text('\n\n'.join(rows[i] for i in ids)+'\n')
        (args.output/'split_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print({k:len(v) for k,v in indices.items()});return 0
    except (ValueError,OSError,TypeError) as e:print('ERROR:',e,file=sys.stderr);return 2


if __name__=='__main__':sys.exit(main())
