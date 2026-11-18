#!/usr/bin/env python3
"""Summarize real-model investigation evidence without conflating speed and quality."""
import argparse
import json
from pathlib import Path
import re
import statistics

RULES={
 'wifi_help':('wireless','router','network'),
 'memory_help':('memsample','memreport'),
 'in_prompt_recall':('Ada',),
}
def summarize(report):
 rows=[]
 for condition in report['conditions']:
  row={k:condition.get(k) for k in ('label','kv_precision','context_requested','error')}
  grouped={}
  for sample in condition.get('samples',[]):
   grouped.setdefault(sample['id'],[]).append(sample)
  cases=[]
  for name,samples in grouped.items():
   def values(key):return [s[key] for s in samples if isinstance(s.get(key),(int,float))]
   def median(key):
    v=values(key);return statistics.median(v) if v else None
   matches=[any(re.search(r'(?<!\w)'+re.escape(p)+r'(?!\w)',s['answer'],re.I) for p in RULES[name]) for s in samples]
   cases.append({'id':name,'samples':len(samples),'required_phrase_matches':sum(matches),
    'median_observed_first_text_seconds':median('observed_first_text_seconds'),
    'median_wall_seconds':median('wall_seconds'),
    'median_firmware_effective_tokens_per_second':median('device_tokens_per_second'),
    'generated_token_counts':values('generated_tokens'),
    'actual_contexts':sorted(set(values('context_actual'))),
    'at_context_limit_count':sum(s.get('context_actual',0)>0 and s.get('context_used',0)>=s['context_actual'] for s in samples),
    'answers':[s['answer'] for s in samples]})
  row['cases']=cases;row['profile_lines']=condition.get('profile_lines',[])
  row['model_psram_kib']=sorted({s['model_psram_kib'] for s in condition.get('samples',[]) if s.get('model_psram_kib') is not None})
  rows.append(row)
 return {'schema_version':1,'source_stage':report['stage'],'readback_verified':report['readback_verified'],
  'binary_sha256':report['binary_sha256'],'device_serial':report['device_serial'],'conditions':rows,
  'limitations':[
   'Phrase presence is a narrow rubric signal, not proof of a fully correct answer. Inspect answers.',
   'Firmware throughput includes prefill; it is not pure decode tokens/sec.',
   'Serial first-text time includes transport and polling. Profiling samples are excluded from summary timings.',
   'Different generated lengths or answers are not equal-work performance comparisons.',
   'Two repetitions per case provide a smoke comparison, not a robust tail-latency estimate.',
   'Explicit in-prompt recall does not establish automatic multi-turn history forwarding.',
   'Partial or failed source runs remain partial or failed in this report.'
  ]}
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists() or a.output.resolve()==a.input.resolve():raise ValueError('Choose a new output file')
 result=summarize(json.loads(a.input.read_text()));a.output.write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
