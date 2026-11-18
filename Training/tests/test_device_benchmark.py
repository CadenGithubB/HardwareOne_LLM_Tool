import sys
from pathlib import Path
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training_scripts'))
from device_benchmark import summarize,validate_spec,run_prompt

class BenchmarkTests(unittest.TestCase):
 def test_protected_board_rejected(self):
  with patch.dict('os.environ',{'HW1_PROTECTED_SERIALS':'AA:BB:CC:DD:EE:FF'}):
   with self.assertRaisesRegex(ValueError,'protected'):validate_spec({'schema_version':1,'device_serial':'aa:bb:cc:dd:ee:ff','models':[{}]},Path('.'))
 def test_medians_and_actual_context(self):
  samples=[{'observed_first_text_seconds':n,'wall_seconds':n+1,'device_tokens_per_second':10*n,'model_psram_kib':100,'context_actual':16} for n in (1,3,2)]
  r={'device_serial':'test','models':[{'name':'m','binary_sha256':'x','context_requested':32,'kv_precision':'fp16','trials':[{'responses':samples,'scorecard':{'passed':2,'total':3}}]}]}
  s=summarize(r)[0];self.assertEqual(s['median_device_tokens_per_second'],20);self.assertEqual(s['context_actual'],[16]);self.assertEqual(s['answer_pass_rate'],2/3)
 def test_stateful_turn_preserves_history(self):
  replies=[{'done':True,'len':3,'text':'Ada'},{'state':'READY','error':'','tokens':1,'contextMax':32}]
  with patch('device_benchmark.command_json',side_effect=replies) as command,patch('device_benchmark.start_generation'):
   result=run_prompt(object(),{'id':'recall','prompt':'What is my name?'},4,10,clear_history=False)
   self.assertEqual(result['answer'],'Ada')
   self.assertFalse(any(c.args[1]=='llmclear' for c in command.call_args_list))
 def test_start_observation_follows_generation_acceptance(self):
  events=[]
  def observe(device):
   events.append('observed');return {'cpuMhz':80}
  replies=[{'ok':True},{'done':True,'len':0,'text':''},{'state':'READY','error':''}]
  with patch('device_benchmark.command_json',side_effect=replies),patch('device_benchmark.start_generation',side_effect=lambda *a:events.append('started')):
   result=run_prompt(object(),{'id':'clock','prompt':'test'},4,10,on_started=observe)
  self.assertEqual(events,['started','observed']);self.assertEqual(result['start_observation']['cpuMhz'],80)
 def test_generation_error_not_success(self):
  replies=[{'ok':True},{'done':True,'len':0,'text':''},{'state':'ERROR','error':'out of memory'}]
  with patch('device_benchmark.command_json',side_effect=replies),patch('device_benchmark.start_generation'):
   with self.assertRaisesRegex(ValueError,'out of memory'):run_prompt(object(),{'id':'x','prompt':'test'},2,10)

if __name__=='__main__':unittest.main()
