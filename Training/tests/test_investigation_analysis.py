import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training_scripts'))
from analyze_device_investigation import summarize

class InvestigationAnalysisTests(unittest.TestCase):
 def test_partial_failures_and_context_limits_visible(self):
  source={'stage':'running','readback_verified':True,'binary_sha256':'a','device_serial':'s','conditions':[
   {'label':'fp16','kv_precision':'fp16','context_requested':64,'samples':[{'id':'in_prompt_recall','answer':'Adafruit is hardware','context_actual':32,'context_used':32,'generated_tokens':7,'wall_seconds':2,'device_tokens_per_second':4,'observed_first_text_seconds':1}]},
   {'label':'other','error':'load failed'}]}
  r=summarize(source);self.assertEqual(r['source_stage'],'running')
  self.assertEqual(r['conditions'][1]['error'],'load failed')
  c=r['conditions'][0]['cases'][0];self.assertEqual(c['required_phrase_matches'],0)
  self.assertEqual(c['at_context_limit_count'],1);self.assertEqual(c['actual_contexts'],[32])
if __name__=='__main__':unittest.main()
