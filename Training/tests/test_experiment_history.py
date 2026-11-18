import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training_scripts'))
from experiment_history import RunRecord,attach,history

class HistoryTests(unittest.TestCase):
 def test_complete_and_assessment_hashes(self):
  with tempfile.TemporaryDirectory() as tmp:
   out=Path(tmp);corpus=out/'corpus.txt';corpus.write_text('example')
   r=RunRecord(argparse.Namespace(text=[corpus],seed=7),out,Path(__file__).resolve().parents[1]/'train_tiny_model.py')
   r.dataset(['example'])
   (out/'model.safetensors').write_bytes(b'weights');(out/'config.json').write_text('{}')
   cfg=type('Config',(),{'to_dict':lambda self:{'n_layer':1}})()
   r.finish(cfg,[{'loss':1.2}]);self.assertTrue((out/'MODEL_CARD.md').exists())
   report=out/'evaluation.json';report.write_text(json.dumps({'passed':1,'total':2,'pass_rate':.5,'suite_sha256':'abc'}))
   result=attach(out/'run_manifest.json','scorecard',report)
   self.assertEqual(result['assessments'][0]['summary']['pass_rate'],.5)
   self.assertEqual(len(history(out)),1)
   attach(out/'run_manifest.json','scorecard',report)
   self.assertEqual(len(history(out)[0]['assessments']),1)
 def test_failure_not_complete(self):
  with tempfile.TemporaryDirectory() as tmp:
   r=RunRecord(argparse.Namespace(text=[],seed=1),Path(tmp),Path(__file__).resolve().parents[1]/'train_tiny_model.py')
   r.unfinished();r.done=True
   self.assertEqual(json.loads((Path(tmp)/'run_manifest.json').read_text())['status'],'interrupted_or_failed')

if __name__=='__main__':unittest.main()
