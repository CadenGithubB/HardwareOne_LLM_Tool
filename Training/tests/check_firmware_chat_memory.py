#!/usr/bin/env python3
"""Characterize the actual chatBeginTurn handoff using a recording backend.

A reproduced missing-history result is evidence of a limitation, not a passing
memory capability. This does not simulate model inference or device RTOS timing.
"""
import argparse,hashlib,json,subprocess,tempfile
from pathlib import Path
HARNESS=r'''
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
using ChatRunToken=uint32_t;
struct ChatParamOverride{};struct LLMGenParams{};
struct ChatLock { bool held=true; };
enum class ChatTurnRole{USER,ASSISTANT};
std::vector<std::string> retained,payloads;
int sStreamingTurnSlot=-1,sStreamingSessionId=0,sEngineOffsetDrained=0,sLastFinishedSlot=-1,sLastFinishedSession=0;
ChatRunToken sLastFinishedRun=0,sRunCounter=0,sStreamingRun=0;
char sFramedPrompt[1024];
void chatInit(){}
bool llmBackendIsReady(){return true;}
bool llmPromptIsCommandMode(const char*){return false;}
bool llmBackendSupportsCommandMode(){return true;}
void drainEngineLocked(){sStreamingTurnSlot=-1;}
int appendTurnLocked(ChatTurnRole,const char* s,uint32_t n){retained.emplace_back(s?s:"",n);return retained.size()-1;}
void popLastTurnLocked(){retained.pop_back();}
void chatResolveParams(const ChatParamOverride&,LLMGenParams*){}
const char* llmBackendFramePrompt(const char* s,char* out,size_t n){std::snprintf(out,n,"Q: %s\nA:",s);return out;}
int llmBackendStartAsync(const char* s,LLMGenParams){payloads.emplace_back(s);return payloads.size();}
// PRODUCTION
int main(){
 assert(chatBeginTurn("My name is Ada.",nullptr,nullptr)>0);
 retained.back()="Hello Ada.";sStreamingTurnSlot=-1;
 assert(chatBeginTurn("What is my name?",nullptr,nullptr)>0);
 assert(retained[0]=="My name is Ada.");
 assert(payloads.size()==2);
 const bool supplied=payloads[1].find("Ada")!=std::string::npos;
 std::printf("{\"retained_turns\":%zu,\"history_reaches_backend\":%s,\"second_request_contains_current_question\":%s}\n",retained.size(),supplied?"true":"false",payloads[1].find("What is my name?")!=std::string::npos?"true":"false");
}
'''
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--firmware',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
 path=a.firmware/'components/hardwareone/System_LLMChat.cpp';s=path.read_text()
 code=s[s.index('int chatBeginTurn('):s.index('int chatRetryLast(')]
 with tempfile.TemporaryDirectory(prefix='hw1-chat-memory-') as d:
  d=Path(d);(d/'check.cpp').write_text(HARNESS.replace('// PRODUCTION',code))
  subprocess.run(['clang++','-std=c++17','-fsanitize=address,undefined',str(d/'check.cpp'),'-o',str(d/'check')],check=True)
  r=subprocess.run([str(d/'check')],capture_output=True,text=True,check=True)
  result={'source':str(path),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
          'scope':'Production chatBeginTurn with recording backend and retained-turn stub; no inference/RTOS assertion.',**json.loads(r.stdout)}
  a.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
