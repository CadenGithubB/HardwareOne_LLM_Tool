#!/usr/bin/env python3
"""Characterize current power policy and a non-applied local-LLM boost candidate.

Compiles production policy via its existing host harness; async generation state
is a controlled test double. Does not measure a physical CPU or change firmware.
"""
import argparse,difflib,hashlib,json,subprocess,sys,tempfile
from pathlib import Path

MAIN=r'''
static bool generationDone=false;
bool llmIsGenerationDone(){return generationDone;}
int main(){
 gSettings.powerMode=POWER_MODE_ADAPTIVE;
 gSettings.powerSaveTimeoutMinutes=0;
 powerPolicyTick();
 const unsigned during=liveMhz;
 generationDone=true;nowMs+=2000;powerPolicyTick();
 const unsigned after=liveMhz;
 std::printf("{\"during_mhz\":%u,\"after_mhz\":%u,\"floor_mhz\":%u,\"max_mhz\":%u}\n",during,after,unsigned(POWER_INTERACTIVE_FLOOR_MHZ),unsigned(POWER_CPU_PERFORMANCE_MHZ));
}
'''

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--firmware',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--patch',type=Path,required=True);p.add_argument('--regression',action='store_true');a=p.parse_args()
 component=a.firmware/'components/hardwareone';tests=component/'test/host'
 sys.path.insert(0,str(tests))
 from test_power_save_tick import generate,PROFILES,DISPLAY_SCENARIOS,HEADLESS_SCENARIOS
 from test_web_batch_handlers import extract_block
 power=(component/'System_Power.cpp').read_text();main_source=(component/'HardwareOne.cpp').read_text()
 block=extract_block(power,'const char* powerWorkloadBoost()')
 addition='''#if ENABLE_LLM_SOURCE_ONBOARD
  // The local async engine owns this flag through generation finalization.
  // Loaded-but-idle models and remote backend requests do not request a boost.
  extern bool llmIsGenerationDone();
  if (!llmIsGenerationDone()) return "llm";
#endif
'''
 assert block.count('  return nullptr;')==1
 candidate=power.replace(block,block.replace('  return nullptr;',addition+'  return nullptr;'))
 a.patch.write_text(''.join(difflib.unified_diff(power.splitlines(True),candidate.splitlines(True),fromfile='a/components/hardwareone/System_Power.cpp',tofile='b/components/hardwareone/System_Power.cpp')))
 results=[];regression_runs=0
 with tempfile.TemporaryDirectory(prefix='hw1-llm-power-') as folder:
  folder=Path(folder)
  for name,text in [('current',power),('candidate',candidate)]:
   cpp=generate(main_source,text).rsplit('int main(',1)[0]+MAIN
   source=folder/(name+'.cpp');source.write_text(cpp)
   for target,flags in [('s3',['-DCONFIG_IDF_TARGET_ESP32S3=1']),('p4',['-DCONFIG_IDF_TARGET_ESP32P4=1'])]:
    for enabled in (0,1):
     exe=folder/f'{name}-{target}-{enabled}'
     subprocess.run(['clang++','-std=c++17','-fsanitize=address,undefined','-DENABLE_OLED_DISPLAY=0','-DSOC_UART_SUPPORT_REF_TICK=0','-DENABLE_LOCAL_STT=0',f'-DENABLE_LLM_SOURCE_ONBOARD={enabled}',*flags,'-I',str(tests/'i2c_stubs'),'-I',str(component),str(source),'-o',str(exe)],check=True)
     run=subprocess.run([str(exe)],capture_output=True,text=True,check=True);row=json.loads(run.stdout)
     expected=row['max_mhz'] if name=='candidate' and enabled else row['floor_mhz']
     assert row['during_mhz']==expected and row['after_mhz']==row['floor_mhz']
     results.append({'implementation':name,'target':target,'local_llm_enabled':bool(enabled),**row})
  if a.regression:
   source=folder/'regression.cpp'
   source.write_text(generate(main_source,candidate)+'\nbool llmIsGenerationDone(){return true;}\n')
   for profile,target_flags in PROFILES:
    for display in (0,1):
     for uart in (0,1):
      for stt in (0,1):
       exe=folder/f'regression-{profile}-{display}-{uart}-{stt}'
       subprocess.run(['clang++','-std=c++17','-Wall','-Wextra','-Werror','-pedantic','-fsanitize=address,undefined',*target_flags,f'-DENABLE_OLED_DISPLAY={display}',f'-DSOC_UART_SUPPORT_REF_TICK={uart}',f'-DENABLE_LOCAL_STT={stt}','-DENABLE_LLM_SOURCE_ONBOARD=1','-I',str(tests/'i2c_stubs'),'-I',str(component),str(source),'-o',str(exe)],check=True)
       for scenario in DISPLAY_SCENARIOS if display else HEADLESS_SCENARIOS:
        subprocess.run([str(exe),scenario],capture_output=True,check=True);regression_runs+=1
 report={'scope':__doc__,'source_sha256':hashlib.sha256(power.encode()).hexdigest(),'candidate_applied_to_firmware':False,'results':results,'existing_power_regression_scenarios_passed':regression_runs,
         'remaining_validation':['Actual XIAO clock before/during generation','Runtime performance and power-mode restoration','Real async lifecycle and feature-disabled builds','Saved-profile firmware builds before deployment']}
 a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(results,indent=2));print('Existing power scenarios passed:',regression_runs)
if __name__=='__main__':main()
