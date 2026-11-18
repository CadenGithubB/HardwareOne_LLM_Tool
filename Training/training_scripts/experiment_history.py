#!/usr/bin/env python3
"""Local run provenance, model cards, and hash-linked evaluation/device results."""
import argparse
import atexit
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import uuid


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def now():return datetime.now(timezone.utc).isoformat()

def plain(value):
    if isinstance(value,Path):return str(value.resolve())
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    return value


def atomic(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def model_card(manifest,path):
    geom=manifest.get('model_config',{})
    lines=['# Model card', '',f"Run: `{manifest['run_id']}`",f"Status: **{manifest['status']}**",'',
           f"Source commit: `{manifest['source'].get('commit','unknown')}` (dirty: {manifest['source'].get('dirty')})",
           f"Seed: {manifest['arguments'].get('seed')}",
           f"Architecture: {geom.get('n_layer','?')} layers, width {geom.get('n_embd','?')}, FFN {geom.get('n_inner','?')}, vocabulary {geom.get('vocab_size','?')}, context {geom.get('n_positions','?')}", '',
           'Training hashes, arguments, code fingerprints, split identity, and loss history are in `run_manifest.json`.','',
           '## Linked assessments','']
    for a in manifest.get('assessments',[]):lines.append(f"- {a['kind']}: `{a['sha256']}` — {a['summary']}")
    if not manifest.get('assessments'):lines.append('No answer-quality or device assessment has been attached. Training completion is not deployment qualification.')
    lines+=['','GPT-2 projection biases are omitted by the current exporter. A completed run does not waive parity validation.','']
    Path(path).write_text('\n'.join(lines))


class RunRecord:
    def __init__(self,args,out_dir,trainer_file):
        self.out=Path(out_dir);self.done=False
        repo=Path(trainer_file).resolve().parents[1]
        def git(*cmd):
            try:return subprocess.check_output(['git',*cmd],cwd=repo,text=True,stderr=subprocess.DEVNULL).strip()
            except (OSError,subprocess.CalledProcessError):return None
        source_files=[repo/'index.html',repo/'tokenizer.js',repo/'memory_planner.js',repo/'provenance.js',repo/'Training/train_tiny_model.py',repo/'Training/train_tiny_model_gpu.py']+sorted((repo/'Training/training_scripts').glob('*.py'))
        self.data={'schema_version':1,'run_id':uuid.uuid4().hex,'started_at':now(),'updated_at':now(),'status':'running',
            'trainer':Path(trainer_file).name,'arguments':plain(vars(args)),'python':platform.python_version(),
            'source':{'commit':git('rev-parse','HEAD'),'dirty':bool(git('status','--porcelain')),
                      'sha256':{str(p.relative_to(repo)):sha(p) for p in source_files if p.is_file()}},
            'inputs':{str(Path(p).resolve()):sha(p) for p in (args.text or []) if Path(p).is_file()},'assessments':[]}
        self.history=self.out/'run_history';self.history.mkdir(exist_ok=True)
        self.write();atexit.register(self.unfinished)
    def write(self):
        self.data['updated_at']=now()
        atomic(self.history/(self.data['run_id']+'.json'),self.data)
        atomic(self.out/'run_manifest.json',self.data)
    def dataset(self,rows):
        h=hashlib.sha256();count=0
        for row in rows:
            b=row.encode();h.update(len(b).to_bytes(8,'little'));h.update(b);count+=1
        self.data['raw_dataset']={'rows':count,'sha256':h.hexdigest()};self.write()
    def finish(self,config,log_history):
        self.data['model_config']=config.to_dict()
        self.data['training_log']=log_history
        files=[p for p in self.out.iterdir() if p.is_file() and (p.suffix=='.safetensors' or p.name in ('config.json','tokenizer.json','tokenizer_config.json','split_manifest.json','domain_vocab.txt','menu_manifest.json'))]
        self.data['artifact_sha256']={p.name:sha(p) for p in files}
        self.data['finished_at']=now();self.data['status']='complete';self.write()
        model_card(self.data,self.out/'MODEL_CARD.md');self.done=True
    def unfinished(self):
        if not self.done:
            self.data['status']='interrupted_or_failed';self.data['finished_at']=now()
            try:self.write()
            except OSError:pass


def attach(run_path,kind,artifact):
    data=json.loads(run_path.read_text())
    if data.get('schema_version')!=1 or data.get('status')!='complete':raise ValueError('Attach assessments only to a completed training run')
    if kind=='binary':summary={'bytes':artifact.stat().st_size}
    else:
        report=json.loads(artifact.read_text())
        if kind=='scorecard':summary={k:report[k] for k in ('passed','total','pass_rate','suite_sha256')}
        elif kind=='benchmark':summary={'device_serial':report['device_serial'],'models':report.get('summary',[])}
        elif kind=='parity':summary={k:report.get(k) for k in ('pass','binary_sha256','device_validation')}
        else:raise ValueError('Unsupported assessment kind')
        # If a report identifies checkpoint hashes, demand the same weights.
        expected=data['artifact_sha256']
        for name,value in report.get('checkpoint_sha256',{}).items():
            if name not in expected or expected[name]!=value:raise ValueError('Report belongs to a different checkpoint: '+name)
    assessment={'kind':kind,'path':str(artifact.resolve()),'sha256':sha(artifact),'attached_at':now(),'summary':summary,
                'association':'checkpoint hashes verified where supplied; otherwise explicit user association'}
    if any(x['kind']==kind and x['sha256']==assessment['sha256'] for x in data['assessments']):return data
    data['assessments'].append(assessment);data['updated_at']=now();atomic(run_path,data)
    history=run_path.parent/'run_history'/(data['run_id']+'.json')
    if history.parent.exists():atomic(history,data)
    model_card(data,run_path.parent/'MODEL_CARD.md');return data


def history(root):
    records={}
    paths=list(root.rglob('run_manifest.json'))+list(root.rglob('run_history/*.json'))
    for p in paths:
        d=json.loads(p.read_text())
        if d.get('schema_version')!=1 or 'run_id' not in d:continue
        if d['run_id'] not in records or d['updated_at']>records[d['run_id']]['updated_at']:records[d['run_id']]=d
    return sorted(records.values(),key=lambda d:d['started_at'])


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('attach');a.add_argument('--run',type=Path,required=True);a.add_argument('--kind',choices=['binary','scorecard','benchmark','parity'],required=True);a.add_argument('--artifact',type=Path,required=True)
    h=sub.add_parser('list');h.add_argument('--root',type=Path,required=True);h.add_argument('--output',type=Path)
    args=p.parse_args()
    try:
        if args.action=='attach':d=attach(args.run,args.kind,args.artifact);print('Attached to',d['run_id'])
        else:
            rows=[{'run_id':d['run_id'],'status':d['status'],'started_at':d['started_at'],'trainer':d['trainer'],'seed':d['arguments'].get('seed'),'corpus':d.get('raw_dataset'),'assessments':d['assessments']} for d in history(args.root)]
            if args.output:
                if args.output.exists():raise ValueError('Choose a new history export path')
                atomic(args.output,{'schema_version':1,'runs':rows})
            else:print(json.dumps(rows,indent=2))
        return 0
    except (ValueError,OSError,KeyError) as e:print('ERROR:',e,file=sys.stderr);return 2


if __name__=='__main__':sys.exit(main())
