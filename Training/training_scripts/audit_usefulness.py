#!/usr/bin/env python3
"""Read-only corpus audit and exploratory lexical retrieval benchmark.

The retrieval test holds out question wordings, NOT facts. It measures lookup of
known answers, never unseen-fact reasoning or device latency. No commands execute.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import time
import zipfile


def words(s):
    return re.findall(r'[a-z0-9_]+',s.casefold())


def canon(s):
    return ' '.join(words(s))


def audit(text, tokenizer=None):
    rows=[r.strip() for r in re.split(r'\n\s*\n',text) if r.strip()]
    pairs=[]
    for row in rows:
        for m in re.finditer(r'^Q:\s*(.*?)\n(A:|Do:)\s*(.*?)(?=\nQ:|\Z)',row,re.M|re.S):
            pairs.append({'question':m[1].strip(),'mode':m[2],'answer':m[3].strip()})
    qgroups=defaultdict(set);answers=defaultdict(set)
    for p in pairs:
        qgroups[canon(p['question'])].add((p['mode'],canon(p['answer'])))
        answers[(p['mode'],canon(p['answer']))].add(canon(p['question']))
    result={'paragraphs':len(rows),'question_counts_per_paragraph':dict(Counter(len(re.findall(r'^Q:',r,re.M)) for r in rows)),
            'pairs':len(pairs),'modes':dict(Counter(p['mode'] for p in pairs)),
            'distinct_normalized_questions':len(qgroups),'distinct_normalized_answers':len(answers),
            'questions_with_multiple_distinct_answers':sum(len(a)>1 for a in qgroups.values()),
            'answer_groups_with_multiple_question_wordings':sum(len(q)>1 for q in answers.values()),
            'multiple_answer_note':'Different wording may be equivalent; this count does not establish contradictions.'}
    if tokenizer:
        lengths=[len(tokenizer.encode(r,add_special_tokens=False)) for r in rows]
        result['token_lengths']={'tokenizer_scope':'supplied checkpoint tokenizer, not automatically the shipped model tokenizer',
            'median':statistics.median(lengths),'maximum':max(lengths),
            'over_context':{str(n):sum(x>n for x in lengths) for n in [32,64,128,256]},
            'at_or_over_context_no_room_for_appended_eos':{str(n):sum(x>=n for x in lengths) for n in [32,64,128,256]}}
    return result,pairs


class BM25:
    def __init__(self,documents):
        self.documents=documents;self.terms=[Counter(words(d)) for d in documents]
        self.lengths=[sum(t.values()) for t in self.terms];self.average=sum(self.lengths)/len(self.lengths)
        df=Counter(t for d in self.terms for t in d)
        self.idf={t:math.log(1+(len(documents)-n+.5)/(n+.5)) for t,n in df.items()}
    def search(self,question):
        query=set(words(question));scores=[]
        for i,terms in enumerate(self.terms):
            score=0
            for t in query:
                f=terms.get(t,0)
                if f:score+=self.idf[t]*f*2.2/(f+1.2*(.25+.75*self.lengths[i]/self.average))
            scores.append((score,i))
        return sorted(scores,reverse=True)


def retrieval(pairs):
    # Conflicting/ambiguous normalized question labels are excluded entirely.
    labels=defaultdict(set)
    for p in pairs:labels[canon(p['question'])].add((p['mode'],canon(p['answer'])))
    groups=defaultdict(dict)
    for p in pairs:
        if len(labels[canon(p['question'])])==1:
            groups[(p['mode'],canon(p['answer']))][canon(p['question'])]=p['question']
    rng=random.Random(42);documents=[];keys=[];tests=[]
    for key,questions in sorted(groups.items()):
        qs=sorted(questions.values());rng.shuffle(qs)
        held=qs.pop() if len(qs)>1 else None
        keys.append(key);documents.append(' '.join(qs)+' '+key[1])
        if held:tests.append((held,key))
    index=BM25(documents);cases=[];times=[]
    for q,expected in tests:
        start=time.perf_counter();ranked=index.search(q);times.append(time.perf_counter()-start)
        mode_ranked=[item for item in ranked if keys[item[1]][0]==expected[0]]
        cases.append({'question':q,'mode':expected[0],'top1_correct':keys[ranked[0][1]]==expected,
            'mode_filtered_top1_correct':keys[mode_ranked[0][1]]==expected,
            'mode_filtered_top3_correct':expected in [keys[i] for _,i in mode_ranked[:3]],
            'top3_correct':expected in [keys[i] for _,i in ranked[:3]],'top_score':ranked[0][0],
            'expected_answer':expected[1],'retrieved_answer':keys[ranked[0][1]][1]})
    bymode={}
    for mode in ('A:','Do:'):
        subset=[c for c in cases if c['mode']==mode]
        bymode[mode]={'cases':len(subset),'top1_accuracy':sum(c['top1_correct'] for c in subset)/len(subset) if subset else None,
                      'mode_filtered_top1_accuracy':sum(c['mode_filtered_top1_correct'] for c in subset)/len(subset) if subset else None,
                      'mode_filtered_top3_recall':sum(c['mode_filtered_top3_correct'] for c in subset)/len(subset) if subset else None,
                      'top3_recall':sum(c['top3_correct'] for c in subset)/len(subset) if subset else None}
    return {'scope':'Exploratory known-fact lookup; one question wording held out per eligible answer group. Answer text and other wordings remain indexed. No threshold calibration or unknown-intent test.',
            'documents':len(documents),'query_count':len(cases),'modes':bymode,
            'median_host_lookup_ms':1000*statistics.median(times) if times else None,
            'serialized_document_text_bytes':len(json.dumps(documents).encode()),
            'size_note':'Text only; excludes Python objects, term/posting index, IDs, firmware allocator overhead.',
            'cases':cases}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--package',type=Path,required=True)
    p.add_argument('--member',default='training_data/hardwareone_rich.txt');p.add_argument('--tokenizer',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('Choose a new output file')
    with zipfile.ZipFile(a.package) as z:text=z.read(a.member).decode('utf-8')
    tok=None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True)
    summary,pairs=audit(text,tok)
    result={'schema_version':1,'package_sha256':hashlib.sha256(a.package.read_bytes()).hexdigest(),
            'corpus_sha256':hashlib.sha256(text.encode()).hexdigest(),'corpus':summary,'retrieval':retrieval(pairs)}
    if a.tokenizer:result['tokenizer_sha256']=hashlib.sha256((a.tokenizer/'tokenizer.json').read_bytes()).hexdigest()
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'corpus':summary,'retrieval':{k:v for k,v in result['retrieval'].items() if k!='cases'}},indent=2))

if __name__=='__main__':main()
