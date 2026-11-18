#!/usr/bin/env python3
"""Build a review queue from development failures; protect a frozen test suite.

Corrections require explicit approval, reviewer, and source notes. Existing
corpora and both suites are read-only. Promotion writes a separate additions file.
"""
import argparse
import json
from pathlib import Path
import re
import sys
from answer_scorecard import load_suite,digest
from grouped_split import canonical,row_id


def question(prompt):
    p=re.sub(r'\n(?:A:|Do:)\s*$','',prompt.strip())
    return re.sub(r'^Q:\s*','',p).strip()


def similarity(a,b):
    a=set(re.findall(r'\w+',a.casefold()));b=set(re.findall(r'\w+',b.casefold()))
    return len(a&b)/len(a|b) if a|b else 1.0


def separate_suites(dev,frozen):
    for field in ('id','group_id'):
        if {c[field] for c in dev['cases']}&{c[field] for c in frozen['cases']}:
            raise ValueError('Development and frozen suites overlap in '+field)
    if {canonical(question(c['prompt'])) for c in dev['cases']}&{canonical(question(c['prompt'])) for c in frozen['cases']}:
        raise ValueError('Development and frozen suites contain the same question')


def make_queue(scorecard,dev,frozen,dev_hash,frozen_hash):
    separate_suites(dev,frozen)
    if scorecard.get('suite_sha256')!=dev_hash:raise ValueError('Scorecard is not from this development suite')
    cases={c['id']:c for c in dev['cases']};entries=[];seen=set()
    for r in scorecard['cases']:
        if r['id'] not in cases or r['id'] in seen:raise ValueError('Unexpected/duplicate scorecard case')
        seen.add(r['id']);c=cases[r['id']]
        if r['prompt']!=c['prompt']:raise ValueError('Scorecard prompt differs from development suite')
        if not r['pass']:
            entries.append({'case_id':c['id'],'group_id':c['group_id'],'prompt':c['prompt'],
                'observed_answer':r['answer'],'failures':r['failures'],'status':'pending',
                'corrected_answer':'','additional_questions':[],'reviewer':'','source_note':''})
    if seen!=set(cases):raise ValueError('Scorecard must cover the full development suite')
    return {'schema_version':1,'dev_suite_sha256':dev_hash,'frozen_suite_sha256':frozen_hash,'entries':entries,
            'instructions':'Review sources, supply corrected_answer and optional unframed additional_questions, then explicitly set status=approved, reviewer, and source_note. Frozen groups must never become training additions.'}


def existing_pairs(paths):
    pairs=[]
    for path in paths:
        for block in re.split(r'\n\s*\n',path.read_text()):
            m=re.fullmatch(r'Q:\s*(.*?)\n(A:|Do:)\s*(.*)',block.strip(),re.S)
            if m:pairs.append((m[1].strip(),m[3].strip()))
    return pairs


def promote(queue,dev,frozen,paths,allow_near=False):
    separate_suites(dev,frozen)
    cases={c['id']:c for c in dev['cases']}
    frozen_groups={c['group_id'] for c in frozen['cases']}
    frozen_q=[question(c['prompt']) for c in frozen['cases']]
    known=existing_pairs(paths);issues=[];blocks=[];groups={};seen=set()
    for entry in queue['entries']:
        cid=entry['case_id']
        if cid in seen or cid not in cases:raise ValueError('Unexpected or duplicate queue entry')
        seen.add(cid);c=cases[cid]
        if entry['group_id']!=c['group_id'] or entry['prompt']!=c['prompt']:raise ValueError('Queue source identity was edited')
        if entry['status'] in ('pending','rejected'):continue
        if entry['status']!='approved':raise ValueError('Unknown review status')
        if not all(isinstance(entry.get(k),str) and entry[k].strip() for k in ('corrected_answer','reviewer','source_note')):
            issues.append({'case_id':cid,'severity':'error','type':'approval_incomplete'});continue
        answer=entry['corrected_answer'].strip()
        if re.search(r'(?m)^(?:Q:|A:|Do:)',answer) or '\n\n' in answer:
            issues.append({'case_id':cid,'severity':'error','type':'answer_contains_block_markers'});continue
        questions=[question(c['prompt'])]+entry['additional_questions']
        for q in questions:
            if not isinstance(q,str) or not q.strip() or '\n' in q or re.match(r'^(Q:|A:|Do:)',q):
                issues.append({'case_id':cid,'severity':'error','type':'invalid_question'});continue
            if c['group_id'] in frozen_groups or any(canonical(q)==canonical(f) or similarity(q,f)>=.8 for f in frozen_q):
                issues.append({'case_id':cid,'severity':'error','type':'frozen_test_overlap','question':q});continue
            exact=[a for old,a in known if canonical(old)==canonical(q)]
            if exact:
                if any(canonical(a)!=canonical(answer) for a in exact):
                    issues.append({'case_id':cid,'severity':'error','type':'conflicting_answer','question':q})
                else:issues.append({'case_id':cid,'severity':'info','type':'exact_duplicate_skipped','question':q})
                continue
            near=[old for old,a in known if similarity(old,q)>=.85]
            if near:
                issues.append({'case_id':cid,'severity':'warning' if allow_near else 'error','type':'near_duplicate_question','question':q,'matches':near[:5]})
            mode='Do:' if c['prompt'].rstrip().endswith('Do:') else 'A:'
            block='Q: '+q.strip()+'\n'+mode+' '+answer
            blocks.append(block);groups[row_id(block)]=c['group_id'];known.append((q,answer))
    return {'schema_version':1,'issues':issues,'approved_additions':len(blocks),'pass':not any(i['severity']=='error' for i in issues)},blocks,groups


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    for name in ('queue','promote'):
        c=sub.add_parser(name);c.add_argument('--dev-suite',type=Path,required=True);c.add_argument('--frozen-suite',type=Path,required=True);c.add_argument('--output',type=Path,required=True)
        if name=='queue':c.add_argument('--scorecard',type=Path,required=True)
        else:c.add_argument('--queue',type=Path,required=True);c.add_argument('--corpus',nargs='+',type=Path,required=True);c.add_argument('--accept-near-duplicates',action='store_true')
    args=p.parse_args()
    try:
        dev=load_suite(args.dev_suite);frozen=load_suite(args.frozen_suite)
        dh,fh=digest(args.dev_suite),digest(args.frozen_suite)
        if args.output.exists():raise ValueError('Output must be new; never overwrite inputs or existing review results')
        if args.action=='queue':
            result=make_queue(json.loads(args.scorecard.read_text()),dev,frozen,dh,fh)
            args.output.write_text(json.dumps(result,indent=2)+'\n');print(len(result['entries']),'failures queued');return 0
        queue=json.loads(args.queue.read_text())
        if queue.get('schema_version')!=1 or queue.get('dev_suite_sha256')!=dh or queue.get('frozen_suite_sha256')!=fh:
            raise ValueError('Suite changed since queue creation; do not reuse stale approvals')
        hashes={str(p.resolve()):digest(p) for p in args.corpus+[args.dev_suite,args.frozen_suite]}
        report,blocks,groups=promote(queue,dev,frozen,args.corpus,args.accept_near_duplicates)
        report['input_sha256']=hashes;report['queue_sha256']=digest(args.queue)
        args.output.mkdir(parents=True,exist_ok=False)
        if report['pass']:
            (args.output/'training_additions.txt').write_text('\n\n'.join(blocks)+('\n' if blocks else ''))
            (args.output/'reviewed_group_ids.json').write_text(json.dumps(groups,indent=2)+'\n')
        if any(digest(p)!=value for p,value in hashes.items()):raise ValueError('An input changed during review; discard outputs')
        (args.output/'review_report.json').write_text(json.dumps(report,indent=2)+'\n')
        print('Approved' if report['pass'] else 'Blocked by review checks',report['approved_additions'],'candidate additions')
        return 0 if report['pass'] else 1
    except (ValueError,OSError,KeyError,TypeError) as e:print('ERROR:',e,file=sys.stderr);return 2


if __name__=='__main__':sys.exit(main())
