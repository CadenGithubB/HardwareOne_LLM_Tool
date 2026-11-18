#!/usr/bin/env python3
"""Apply actual firmware Do-mode stop logic to recorded host token sequences.

This isolates stopping only. It does not emulate content boost, repetition,
activation/KV quantization, model capability admission, or execute any command.
"""
import argparse,hashlib,json,re,struct,subprocess,sys,tempfile
from pathlib import Path
from check_shipped_tokenization import MAIN
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training_scripts'))
from check_export_parity import read_llm1

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--firmware',type=Path,required=True);p.add_argument('--binary',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 report=json.loads(a.input.read_text());sha=hashlib.sha256(a.binary.read_bytes()).hexdigest();assert sha==report['source_binary_sha256']
 sys.path.insert(0,str(a.firmware/'components/hardwareone/test/host'))
 from test_llm_tokenizer_loader import generate
 from test_web_batch_handlers import extract_block
 source=(a.firmware/'components/hardwareone/System_LLM.cpp').read_text()
 stop=extract_block(source,'if (isDoMode && pos >= num_prompt_tokens && generated > 0)')
 main=MAIN.split(' uint32_t length;',1)[0]+r'''
 uint32_t count;
 while(std::cin.read(reinterpret_cast<char*>(&count),4)) {
  if(count>10000)return 5;
  std::vector<int> ids(count);if(!std::cin.read(reinterpret_cast<char*>(ids.data()),count*4))return 6;
  int generated=0, num_prompt_tokens=1, pos=1;const bool isDoMode=true;
  std::printf("[");
  for(int next:ids) {
   // STOP
   std::printf("%s%d",generated?",":"",next);++generated;++pos;
  }
  std::puts("]");
 }
 freeTokenizer();return 0;
}
'''
 cpp=generate().split('\nnamespace {',1)[0]+'\n#define DEBUG_LLM_GENERATEF(...) do {} while(0)\n'+main.replace('// STOP',stop)
 records=[(name,row) for name,result in report['models'].items() for row in result['command_generation']['outputs']]
 payload=b''.join(struct.pack('<I',len(row['generated_ids']))+struct.pack('<'+'i'*len(row['generated_ids']),*row['generated_ids']) for _,row in records)
 with tempfile.TemporaryDirectory(prefix='hw1-command-stop-') as d:
  d=Path(d);(d/'check.cpp').write_text(cpp)
  subprocess.run(['clang++','-std=c++17','-fsanitize=address,undefined',str(d/'check.cpp'),'-o',str(d/'check')],check=True)
  r=subprocess.run([str(d/'check'),str(a.binary)],input=payload,capture_output=True,check=True)
 ids=[json.loads(line) for line in r.stdout.decode().splitlines()];assert len(ids)==len(records)
 _,_,vocab,_=read_llm1(a.binary);groups={}
 for (name,row),kept in zip(records,ids):
  pieces=[bytes([int(vocab[i][3:5],16)]) if re.fullmatch(rb'<0x[0-9A-Fa-f]{2}>',vocab[i]) else vocab[i] for i in kept]
  text=b''.join(pieces).decode('utf-8',errors='replace').strip()
  groups.setdefault(name,[]).append({**row,'after_do_stop':text,'after_do_stop_exact_match':text==row['expected']})
 result={'scope':__doc__,'source_binary_sha256':sha,'firmware_stop_sha256':hashlib.sha256(stop.encode()).hexdigest(),
  'models':{name:{'cases':len(rows),'raw_exact_matches':sum(r['exact_match'] for r in rows),
   'after_do_stop_exact_matches':sum(r['after_do_stop_exact_match'] for r in rows),'outputs':rows} for name,rows in groups.items()}}
 a.output.write_text(json.dumps(result,indent=2)+'\n')
 for name,r in result['models'].items():print(name,'raw',r['raw_exact_matches'],'with production Do stop',r['after_do_stop_exact_matches'],'/',r['cases'])
if __name__=='__main__':main()
