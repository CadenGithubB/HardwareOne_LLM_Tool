#!/usr/bin/env python3
"""Repeatable, identity-locked HardwareOne device benchmarks (no flashing)."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from answer_scorecard import load_suite, score, digest
from device_parity import Device, json_objects, verify_file, validate_model_path, start_generation


def command_json(device, command, required, timeout=15):
    text=device.command(command,timeout=timeout,predicate=lambda s:any(required in o or o.get('ok') is False for o in json_objects(s)))
    obj=next(o for o in json_objects(text) if required in o or o.get('ok') is False)
    if obj.get('ok') is False:raise ValueError(str(obj.get('error','Device rejected command')))
    return obj


def system_snapshot(device):
    o=command_json(device,'status json','fw')
    # Exclude network names, addresses, users, and unrelated device state.
    return {k:o[k] for k in ('fw','board','mem','crash_count','reset_reason') if k in o}


def run_prompt(device, case, max_tokens, timeout, *, clear_history=True, on_started=None):
    # Independent benchmark samples clear history. Stateful investigations must
    # explicitly retain it so the harness does not manufacture a memory failure.
    if clear_history:
        command_json(device,'llmclear','ok')
    payload=json.dumps({'prompt':case['prompt'],'params':{'temperature':0.0,'max_tokens':max_tokens,'hard_cap':max_tokens}})
    started=time.monotonic();first=None;answer='';offset=0
    start_generation(device,payload)
    observation = on_started(device) if on_started is not None else None
    deadline=started+timeout
    while time.monotonic()<deadline:
        o=command_json(device,f'llmresult json {offset}','done',min(10,max(.1,deadline-time.monotonic())))
        chunk=o.get('text','')
        if chunk and first is None:first=time.monotonic()-started
        answer+=chunk;offset+=len(chunk.encode())
        if o['done'] and offset>=o['len']:break
    else:
        command_json(device,'llmstop','ok')
        raise TimeoutError('Generation timed out')
    elapsed=time.monotonic()-started
    status=command_json(device,'llmstatus json','state')
    if status.get('error') or status.get('state')=='ERROR':raise ValueError('Generation ended in error: '+str(status.get('error')))
    return {'id':case['id'],'prompt':case['prompt'],'answer':answer,
            'start_observation':observation,
            'observed_first_text_seconds':first,'wall_seconds':elapsed,
            'device_tokens_per_second':status.get('tokPerSec'),'generated_tokens':status.get('tokens'),
            'model_psram_kib':status.get('psramKB'),'context_actual':status.get('contextMax'),
            'context_used':status.get('contextUsed')}


def run_model(device, model, suite, repetitions, warmups, max_tokens, timeout):
    command_json(device,'llmunload','ok')
    before=system_snapshot(device)
    verify_file(device,model['binary'],model['device_path'])
    device.command('llmenabled 1',timeout=.5)
    device.command('llmkvprec '+str({'fp32':0,'fp16':1,'int8':2}[model['kv_precision']]),timeout=.5)
    started=time.monotonic()
    loaded=command_json(device,'llmload '+json.dumps(model['device_path'])+' '+str(model['context']),'ready',60)
    if not loaded.get('ready'):raise ValueError('Model accepted but not ready')
    load_seconds=time.monotonic()-started
    after=system_snapshot(device)
    trials=[]
    for repetition in range(-warmups,repetitions):
        responses=[run_prompt(device,c,max_tokens,timeout) for c in suite['cases']]
        if repetition>=0:
            trials.append({'repetition':repetition,'responses':responses,'scorecard':score(suite,{'responses':responses})})
    return {'name':model['name'],'binary_sha256':digest(model['binary']),'readback_verified':True,
            'context_requested':model['context'],'kv_precision':model['kv_precision'],
            'load_seconds':load_seconds,'system_before_load':before,'system_after_load':after,'trials':trials}


def summarize(report):
    rows=[]
    for model in report['models']:
        if 'error' in model:rows.append({'model':model['name'],'error':model['error']});continue
        samples=[r for t in model['trials'] for r in t['responses']]
        def median(key):
            vals=[r[key] for r in samples if isinstance(r.get(key),(int,float))]
            return statistics.median(vals) if vals else None
        passed=sum(t['scorecard']['passed'] for t in model['trials'])
        total=sum(t['scorecard']['total'] for t in model['trials'])
        rows.append({'model':model['name'],'binary_sha256':model['binary_sha256'],
            'device_serial':report['device_serial'],'context_requested':model['context_requested'],
            'context_actual':sorted({r['context_actual'] for r in samples if r.get('context_actual') is not None}),
            'kv_precision':model['kv_precision'],'sample_count':len(samples),'answer_pass_rate':passed/total if total else None,
            'median_observed_first_text_seconds':median('observed_first_text_seconds'),
            'median_device_tokens_per_second':median('device_tokens_per_second'),
            'median_wall_seconds':median('wall_seconds'),'model_psram_kib':median('model_psram_kib')})
    return rows


PROTECTED_DEVICES_FILE=Path(__file__).resolve().parents[2]/'protected_devices.txt'


def protected_serials():
    """Serials that must never be benchmarked: HW1_PROTECTED_SERIALS (comma-separated)
    plus the git-ignored protected_devices.txt at the repo root (one per line, # comments)."""
    import os
    serials={s.strip().upper() for s in os.environ.get('HW1_PROTECTED_SERIALS','').split(',') if s.strip()}
    if PROTECTED_DEVICES_FILE.is_file():
        for line in PROTECTED_DEVICES_FILE.read_text().splitlines():
            line=line.split('#',1)[0].strip()
            if line:serials.add(line.upper())
    return serials


def validate_spec(spec, root):
    if spec.get('schema_version')!=1 or not spec.get('device_serial') or not spec.get('models'):
        raise ValueError('Spec requires schema_version 1, device_serial and models')
    if str(spec['device_serial']).upper() in protected_serials():
        raise ValueError('This device is listed as protected and excluded from automated access')
    for key,default,minimum in [('repetitions',3,1),('warmups',1,0),('max_new_tokens',32,1),('timeout_seconds',180,1)]:
        spec.setdefault(key,default)
        if type(spec[key]) is not int or spec[key]<minimum:raise ValueError('Invalid '+key)
    spec['suite']=str((root/spec['suite']).resolve())
    names=set()
    for m in spec['models']:
        if not isinstance(m.get('name'),str) or m['name'] in names:raise ValueError('Unique model names required')
        names.add(m['name']);m['binary']=str((root/m['binary']).resolve())
        if not Path(m['binary']).is_file():raise ValueError('Missing local model: '+m['binary'])
        validate_model_path(m['device_path'])
        if type(m.get('context')) is not int or m['context']<1:raise ValueError('Positive context required')
        if m.get('kv_precision') not in ('fp32','fp16','int8'):raise ValueError('Choose a supported KV precision')
    return spec


def save(path, report):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    r=sub.add_parser('run');r.add_argument('--spec',type=Path,required=True);r.add_argument('--port',required=True);r.add_argument('--output',type=Path,required=True)
    c=sub.add_parser('compare');c.add_argument('reports',nargs='+',type=Path);c.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    try:
        if args.output.exists():raise ValueError('Choose a new output file to preserve previous evidence')
        if args.action=='compare':
            reports=[json.loads(f.read_text()) for f in args.reports]
            if len({r['suite_sha256'] for r in reports})!=1:raise ValueError('Cannot compare different suites')
            save(args.output,{'schema_version':1,'suite_sha256':reports[0]['suite_sha256'],'comparisons':[s for r in reports for s in summarize(r)]});return 0
        spec=validate_spec(json.loads(args.spec.read_text()),args.spec.resolve().parent)
        suite=load_suite(spec['suite'])
        report={'schema_version':1,'created_at':datetime.now(timezone.utc).isoformat(),'device_serial':spec['device_serial'],
                'suite_sha256':digest(spec['suite']),'spec':spec,'models':[],
                'timing_scope':'First-text time includes USB commands and polling; an observed upper bound, not firmware TTFT. Throughput comes from firmware with LLM diagnostics disabled. Memory snapshots are not peak allocation traces.'}
        save(args.output,report)
        device=Device(args.port,spec['device_serial'])
        try:
            device.login()
            for flag in ('debugllm','debugllmload','debugllmtokenizer','debugllmforward','debugllmgenerate','debugllmmemory'):
                device.command(flag+' 0 runtime',timeout=.3)
            device.command('llmprofile 0',timeout=.3)
            for model in spec['models']:
                try:result=run_model(device,model,suite,spec['repetitions'],spec['warmups'],spec['max_new_tokens'],spec['timeout_seconds'])
                except (ValueError,OSError,TimeoutError) as e:result={'name':model['name'],'error':str(e)}
                report['models'].append(result);report['summary']=summarize(report);save(args.output,report)
                print(model['name'], 'ERROR' if 'error' in result else 'captured',flush=True)
        finally:
            try:command_json(device,'llmstop','ok');command_json(device,'llmunload','ok')
            finally:device.close()
        return 1 if any('error' in m for m in report['models']) else 0
    except (ValueError,OSError,KeyError,TypeError) as e:print('ERROR:',e,file=sys.stderr);return 2


if __name__=='__main__':sys.exit(main())
