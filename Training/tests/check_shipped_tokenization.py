#!/usr/bin/env python3
"""Measure corpus token lengths using actual firmware tokenizer and shipped model."""
import argparse,hashlib,json,statistics,struct,subprocess,sys,tempfile,zipfile,re
from pathlib import Path
MAIN=r'''
#include <fstream>
#include <iterator>
#include <iostream>
int main(int argc,char** argv) {
 if(argc!=2)return 2;
 std::ifstream file(argv[1],std::ios::binary);
 File f;f.data=std::vector<uint8_t>(std::istreambuf_iterator<char>(file),{});
 if(f.data.size()<64 || std::memcmp(f.data.data(),"LLM1",4)!=0)return 3;
 uint32_t vocab=0,info=0;std::memcpy(&vocab,f.data.data()+15,4);std::memcpy(&info,f.data.data()+24,4);
 gLLM.config.vocab_size=vocab;f.pos=64+info;
 if(!loadTokenizerFromFile(f))return 4;
 uint32_t length;
 while(std::cin.read(reinterpret_cast<char*>(&length),4)) {
  if(length>1000000)return 5;
  std::string text(length,'\0');if(!std::cin.read(text.data(),length))return 6;
  std::vector<int> ids(length+3);
  const int count=encode(text.c_str(),ids.data(),ids.size());
  std::printf("[");for(int i=0;i<count;i++)std::printf("%s%d",i?",":"",ids[i]);std::puts("]");
 }
 freeTokenizer();return 0;
}
'''
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--firmware',type=Path,required=True);p.add_argument('--binary',type=Path,required=True);p.add_argument('--package',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--prompts',type=Path);a=p.parse_args()
 sys.path.insert(0,str(a.firmware/'components/hardwareone/test/host'))
 from test_llm_tokenizer_loader import generate
 source=generate().split('\nnamespace {',1)[0]+MAIN
 with zipfile.ZipFile(a.package) as z:text=z.read('training_data/hardwareone_rich.txt').decode()
 rows=[r.strip() for r in re.split(r'\n\s*\n',text) if r.strip()]
 prompts=['Q: What is WiFi?\nA:','Q: How do I check memory?\nA:','Q: My name is Ada.\nA: Hello Ada.\nQ: What is my name?\nA:']
 if a.prompts:
  prompts=json.loads(a.prompts.read_text())
  if not isinstance(prompts,list) or not prompts or not all(isinstance(s,str) and s for s in prompts):raise ValueError('Prompts must be nonempty strings')
 payload=b''.join(struct.pack('<I',len(b))+b for b in (t.encode() for t in rows+prompts))
 with tempfile.TemporaryDirectory(prefix='hw1-real-tokenizer-') as d:
  d=Path(d);(d/'check.cpp').write_text(source)
  subprocess.run(['clang++','-std=c++17','-O1','-fsanitize=address,undefined',str(d/'check.cpp'),'-o',str(d/'check')],check=True)
  r=subprocess.run([str(d/'check'),str(a.binary)],input=payload,capture_output=True,check=True)
  ids=[json.loads(line) for line in r.stdout.decode().splitlines()];assert len(ids)==len(rows)+len(prompts)
 lengths=[len(x) for x in ids[:len(rows)]]
 result={'scope':'Actual firmware tokenizer loader/encode, host execution, shipped binary; no model forward or device latency claim.',
  'binary_sha256':hashlib.sha256(a.binary.read_bytes()).hexdigest(),
  'tokenizer_source_sha256':hashlib.sha256((a.firmware/'components/hardwareone/System_LLM_Tokenizer.cpp').read_bytes()).hexdigest(),
  'corpus_sha256':hashlib.sha256(text.encode()).hexdigest(),'paragraphs':len(rows),'median_tokens':statistics.median(lengths),'maximum_tokens':max(lengths),
  'over_context':{str(n):sum(x>n for x in lengths) for n in (32,64,128,256)},
  'benchmark_prompts':[{'prompt':p,'ids':i,'tokens':len(i)} for p,i in zip(prompts,ids[len(rows):])]}
 a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
