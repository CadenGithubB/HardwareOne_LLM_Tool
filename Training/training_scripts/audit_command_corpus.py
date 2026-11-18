#!/usr/bin/env python3
"""Statically compare corpus Do labels to source command registrations.

Static discovery is conservative and cannot establish runtime availability,
argument correctness, permission, attached hardware, or successful execution.
"""
import argparse,collections,hashlib,json,re,zipfile
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--firmware',type=Path,required=True);p.add_argument('--package',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 base=a.firmware/'components/hardwareone';registered=collections.defaultdict(list);texts=[]
 pattern=re.compile(r'\{\s*"([^"\n]+)"\s*,\s*"(?:[^"\\]|\\.)*"\s*,\s*(?:true|false)\s*,\s*([A-Za-z_]\w*)',re.S)
 for file in sorted(base.rglob('*.cpp')):
  if 'test' in file.relative_to(base).parts:continue
  s=file.read_text();texts.append(s)
  for match in pattern.finditer(s):
   registered[match[1].lower()].append({'file':str(file.relative_to(a.firmware)),'line':s[:match.start()].count('\n')+1,'handler':match[2]})
 with zipfile.ZipFile(a.package) as z:corpus=z.read('training_data/hardwareone_rich.txt').decode()
 labels=[s.strip() for s in re.findall(r'^Do:\s*(.+)$',corpus,re.M)]
 counts=collections.Counter(s.split()[0].lower() for s in labels)
 unknown=[]
 for name,count in sorted(counts.items()):
  if name not in registered:
   unknown.append({'name':name,'examples':count,'literal_present_in_cpp':any('"'+name+'"' in s.lower() for s in texts)})
 result={'scope':__doc__,'corpus_sha256':hashlib.sha256(corpus.encode()).hexdigest(),
  'registration_pattern':'literal name, literal description, boolean admin flag, handler identifier; comments/preprocessor are not evaluated',
  'do_examples':len(labels),'distinct_command_names':len(counts),'literal_registered_names':len(registered),
  'unmatched_training_command_names':unknown,
  'bare_command_examples':sum(len(s.split())==1 for s in labels),
  'bare_command_note':'A bare command may be a valid query, an incomplete action, or intentionally command-name guidance. Inspect handler semantics before treating it as executable.',
  'matched_training_commands':{name:{'examples':count,'source':registered[name]} for name,count in sorted(counts.items()) if name in registered}}
 a.output.write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k!='matched_training_commands'},indent=2))
if __name__=='__main__':main()
