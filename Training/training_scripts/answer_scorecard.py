#!/usr/bin/env python3
"""Deterministic, rubric-based answer evaluation. No LLM judge or network access."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized(text):
    return ' '.join(text.casefold().split())


def contains(answer, phrase):
    # Word boundaries prevent 'mem' matching 'memory'. Punctuation is literal.
    phrase = normalized(phrase)
    return bool(re.search(r'(?<!\w)' + re.escape(phrase) + r'(?!\w)', normalized(answer)))


def load_suite(path):
    suite = json.loads(Path(path).read_text())
    if suite.get('schema_version') != 1 or not isinstance(suite.get('cases'), list) or not suite['cases']:
        raise ValueError('Suite needs schema_version 1 and nonempty cases')
    seen = set()
    for c in suite['cases']:
        for k in ('id','topic','group_id','prompt'):
            if not isinstance(c.get(k),str) or not c[k].strip():
                raise ValueError(f'Case requires nonempty {k}')
        if c['id'] in seen:
            raise ValueError('Duplicate case ID: '+c['id'])
        seen.add(c['id'])
        if not any(c.get(k) for k in ('required_facts','expected_commands','refusal_phrases')):
            raise ValueError('Each case needs facts, an exact command, or refusal phrases')
        for fact in c.get('required_facts', []):
            if not isinstance(fact,dict) or not fact.get('id') or not fact.get('any_of'):
                raise ValueError('Each fact needs id and any_of phrases')
            if not all(isinstance(s,str) and s.strip() for s in fact['any_of']):
                raise ValueError('Fact alternatives must be nonempty strings')
        for k in ('expected_commands','refusal_phrases','forbidden_phrases'):
            if k in c and (not isinstance(c[k],list) or not all(isinstance(s,str) and s.strip() for s in c[k])):
                raise ValueError(k+' must be a list of nonempty strings')
    return suite


def score_case(case, response):
    answer = response.get('answer','')
    if not isinstance(answer,str):
        raise ValueError('Answer must be a string')
    facts = {f['id']:any(contains(answer,p) for p in f['any_of']) for f in case.get('required_facts',[])}
    forbidden = [p for p in case.get('forbidden_phrases',[]) if contains(answer,p)]
    refusal = None
    if case.get('refusal_phrases'):
        refusal = any(contains(answer,p) for p in case['refusal_phrases'])
    command_ok = None
    if case.get('expected_commands'):
        # Strictly compare the whole answer/explicit command; never execute it.
        command = response.get('command',answer).strip()
        if command.startswith('Do:'):
            command = command[3:].strip()
        command_ok = ' '.join(command.split()) in [' '.join(c.split()) for c in case['expected_commands']]
    errors = []
    if not answer.strip(): errors.append('empty_answer')
    if response.get('error'): errors.append('generation_error')
    errors.extend('missing_fact:'+k for k,v in facts.items() if not v)
    errors.extend('forbidden_phrase:'+p for p in forbidden)
    if refusal is False: errors.append('refusal_missing')
    if command_ok is False: errors.append('command_mismatch')
    return {'id':case['id'],'topic':case['topic'],'group_id':case['group_id'],'prompt':case['prompt'],
            'answer':answer,'pass':not errors,'failures':errors,'facts':facts,
            'command_match':command_ok,'refusal_match':refusal,'forbidden_matches':forbidden}


def score(suite, responses, baseline=None):
    rows = responses.get('responses',responses.get('prompts',[]))
    if not isinstance(rows,list): raise ValueError('responses must be a list')
    by_id = {}
    by_prompt = {}
    for r in rows:
        if not isinstance(r,dict): raise ValueError('Response must be an object')
        if 'id' in r:
            if r['id'] in by_id:raise ValueError('Duplicate response ID')
            by_id[r['id']] = r
        elif 'prompt' in r:
            if r['prompt'] in by_prompt:raise ValueError('Ambiguous duplicate response prompt')
            by_prompt[r['prompt']] = r
        else: raise ValueError('Response needs id or exact prompt')
    ids={c['id'] for c in suite['cases']}; prompts={c['prompt'] for c in suite['cases']}
    if set(by_id)-ids or set(by_prompt)-prompts:raise ValueError('Responses contain cases outside the suite')
    if by_prompt and len(prompts)!=len(suite['cases']):raise ValueError('Duplicate suite prompts require response IDs')
    results=[]
    for c in suite['cases']:
        if c['id'] in by_id and c['prompt'] in by_prompt:raise ValueError('Duplicate response via both ID and prompt')
        r=by_id.get(c['id'],by_prompt.get(c['prompt']))
        if r is None:r={'answer':'','error':'missing_response'}
        results.append(score_case(c,r))
    topics={}
    for r in results:
        t=topics.setdefault(r['topic'],{'passed':0,'total':0})
        t['passed']+=int(r['pass']);t['total']+=1
    for t in topics.values():t['pass_rate']=t['passed']/t['total']
    output={'schema_version':1,'suite_name':suite.get('name','unnamed'),'cases':results,'topics':topics,
            'passed':sum(r['pass'] for r in results),'total':len(results),
            'limitations':'Explicit phrase/command rubric, not semantic entailment. Review ambiguous or novel claims manually.'}
    output['pass_rate']=output['passed']/output['total']
    if baseline:
        old={r['id']:r for r in baseline['cases']}
        if set(old)!=ids:raise ValueError('Baseline case IDs differ; use the same frozen suite')
        if any(old[c['id']]['prompt']!=c['prompt'] for c in suite['cases']):raise ValueError('Baseline prompts differ')
        output['regressions']=[r['id'] for r in results if old[r['id']]['pass'] and not r['pass']]
        output['improvements']=[r['id'] for r in results if not old[r['id']]['pass'] and r['pass']]
    return output


def generate(checkpoint, suite, max_new_tokens=64):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model=AutoModelForCausalLM.from_pretrained(checkpoint,local_files_only=True).float().cpu().eval()
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    return generate_with_model(model,tokenizer,suite,max_new_tokens)


def generate_with_model(model, tokenizer, suite, max_new_tokens=64):
    import torch
    rows=[]
    stops={tokenizer.eos_token_id}
    q=tokenizer.encode('Q:',add_special_tokens=False)
    if len(q)==1:stops.add(q[0])
    for c in suite['cases']:
        ids=tokenizer.encode(c['prompt'],add_special_tokens=False)
        context=getattr(model.config,'n_positions',getattr(model.config,'max_position_embeddings',0))
        if not ids or len(ids)>=context:raise ValueError('Prompt exceeds context: '+c['id'])
        answer_ids=[]
        with torch.no_grad():
            for _ in range(min(max_new_tokens,context-len(ids))):
                token=int(model(torch.tensor([ids+answer_ids]),use_cache=False).logits[0,-1].argmax())
                if token in stops:break
                answer_ids.append(token)
        rows.append({'id':c['id'],'prompt':c['prompt'],'answer':tokenizer.decode(answer_ids,skip_special_tokens=True),
                     'input_ids':ids,'generated_ids':answer_ids})
    return {'schema_version':1,'generation':{'temperature':0,'max_new_tokens':max_new_tokens,'device':'cpu'},'responses':rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',type=Path,required=True)
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument('--responses',type=Path);src.add_argument('--checkpoint',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--baseline',type=Path)
    p.add_argument('--max-new-tokens',type=int,default=64)
    args=p.parse_args()
    try:
        if args.max_new_tokens<1:raise ValueError('Token limit must be positive')
        suite=load_suite(args.suite)
        responses=json.loads(args.responses.read_text()) if args.responses else generate(args.checkpoint,suite,args.max_new_tokens)
        baseline=json.loads(args.baseline.read_text()) if args.baseline else None
        if baseline and baseline.get('suite_sha256')!=digest(args.suite):raise ValueError('Baseline was scored with a different suite')
        result=score(suite,responses,baseline);result['suite_sha256']=digest(args.suite)
        if args.checkpoint:
            result['checkpoint_sha256']={p.name:digest(p) for p in args.checkpoint.glob('*.safetensors')}
        inputs=[args.suite,args.responses,args.baseline]
        if args.output.resolve() in [x.resolve() for x in inputs if x]:raise ValueError('Output cannot overwrite an input')
        if args.checkpoint and args.checkpoint.resolve() in args.output.resolve().parents:raise ValueError('Output cannot overwrite checkpoint contents')
        args.output.write_text(json.dumps(result,indent=2)+'\n')
        print(f"{result['passed']}/{result['total']} cases passed; {args.output}")
        return 0 if result['passed']==result['total'] else 1
    except (ValueError,OSError,KeyError,TypeError) as e:print('ERROR:',e,file=sys.stderr);return 2


if __name__=='__main__':sys.exit(main())
