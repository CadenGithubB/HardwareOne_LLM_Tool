#!/usr/bin/env python3
"""Compile actual firmware Q8 kernels with host hardware stubs and sanitizer checks.

No device timing claim. Source fragments are extracted verbatim, then compared
against an independent double-precision matrix product and a quantization bound.
"""
import argparse,hashlib,json,re,subprocess,tempfile
from pathlib import Path

HARNESS=r'''
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#define LLM_Q8_INT16_ACT 1
void vTaskDelay(int) {}
// PRODUCTION
int main() {
 int cases=0;
 for(int n : {32,95,192,512,768,1024,1025,1280}) for(int gs : {32,64,128,256})
 for(int pattern : {0,1,2}) {
  const int d=137;
  std::vector<float> x(n),out(d),sc((n*d+gs-1)/gs);
  std::vector<int8_t> w(n*d);
  double amax=0, maxerror=0;
  for(int j=0;j<n;j++) {x[j]=pattern==0?0.f:pattern==1?float(std::sin(j*.37)*3):float((j%2)?32767:-32767);amax=std::max(amax,double(std::abs(x[j])));}
  for(int j=0;j<n*d;j++) w[j]=int8_t((j*37+19)%256-128);
  for(size_t j=0;j<sc.size();j++) sc[j]=float(.0001*(1+j%17));
  matmul_q8(out.data(),x.data(),w.data(),sc.data(),gs,n,d);
  for(int i=0;i<d;i++) {
   double ref=0,weightmass=0,absolute=0;
   for(int j=0;j<n;j++) {double weight=double(w[i*n+j])*sc[(i*n+j)/gs];ref+=weight*x[j];weightmass+=std::abs(weight);absolute+=std::abs(weight*x[j]);}
   double error=std::abs(double(out[i])-ref);
   // INT16 rounding bound, plus conservative FP32 accumulation allowance.
   double bound=(n<=LLM_ACTQ_MAX?amax/32767*.501*weightmass:0)+1e-5*(1+absolute);
   if(!std::isfinite(out[i]) || error>bound) {std::fprintf(stderr,"FAIL n=%d gs=%d pattern=%d row=%d error=%g bound=%g\n",n,gs,pattern,i,error,bound);return 1;}
   maxerror=std::max(maxerror,error);
  }
  std::printf("n=%d group=%d pattern=%d path=%s max_abs_error=%.9g\n",n,gs,pattern,n<=LLM_ACTQ_MAX?"int16":"float_fallback",maxerror);cases++;
 }
 std::printf("PASS %d cases, 137 output rows each\n",cases);
}
'''

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--firmware',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
 path=a.firmware/'components/hardwareone/System_LLM_Kernels.cpp';source=path.read_text()
 # Use stable function boundaries, including production constants unchanged.
 start=source.index('static constexpr int LLM_ACTQ_MAX')
 end=source.index('#endif  // LLM_Q8_INT16_ACT',start)
 quant=source[start:end]
 start=source.index('static void matmul_q8(')
 end=source.index('// Fused INT4',start)
 code=re.search(r'static constexpr int LLM_MATMUL_YIELD_ROWS = \d+;',source).group(0)+'\n'+quant+'\n'+source[start:end]
 with tempfile.TemporaryDirectory(prefix='hw1-q8-audit-') as folder:
  folder=Path(folder);cpp=folder/'kernel.cpp';cpp.write_text(HARNESS.replace('// PRODUCTION',code));exe=folder/'kernel'
  cmd=['clang++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-omit-frame-pointer',str(cpp),'-o',str(exe)]
  subprocess.run(cmd,check=True);result=subprocess.run([str(exe)],capture_output=True,text=True)
  report={'source':str(path),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'pass':result.returncode==0,
   'scope':'Actual production scalar Q8 path and >1024 fallback; deterministic synthetic inputs, host ASan/UBSan, no embedded latency or full model quality claim.',
   'stdout':result.stdout,'stderr':result.stderr}
  a.report.write_text(json.dumps(report,indent=2)+'\n');print(result.stdout.splitlines()[-1] if result.stdout else result.stderr)
  raise SystemExit(result.returncode)
if __name__=='__main__':main()
