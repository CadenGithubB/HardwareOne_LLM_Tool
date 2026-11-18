import sys
from pathlib import Path
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training_scripts'))
from failure_review import make_queue,promote

class FailureReviewTests(unittest.TestCase):
 def setUp(self):
  self.dev={'cases':[{'id':'wifi','group_id':'wifi','prompt':'Q: What is WiFi?\nA:'}]}
  self.frozen={'cases':[{'id':'voltage','group_id':'voltage','prompt':'Q: What voltage is used?\nA:'}]}
  self.score={'suite_sha256':'dev','cases':[{'id':'wifi','prompt':self.dev['cases'][0]['prompt'],'answer':'wrong','pass':False,'failures':['missing_fact']}]}
  self.queue=make_queue(self.score,self.dev,self.frozen,'dev','frozen')
 def approved(self):
  e=self.queue['entries'][0];e.update(status='approved',corrected_answer='Wireless networking.',reviewer='Test fixture',source_note='Fixture reference')
 def test_pending_not_promoted(self):
  r,b,g=promote(self.queue,self.dev,self.frozen,[]);self.assertEqual(b,[])
 def test_approved_additions(self):
  self.approved();r,b,g=promote(self.queue,self.dev,self.frozen,[]);self.assertTrue(r['pass']);self.assertEqual(len(b),1);self.assertEqual(list(g.values()),['wifi'])
 def test_no_frozen_groups(self):
  self.frozen['cases'][0]['group_id']='wifi'
  with self.assertRaises(ValueError):make_queue(self.score,self.dev,self.frozen,'dev','frozen')
 def test_frozen_paraphrase_rejected(self):
  self.approved();self.queue['entries'][0]['additional_questions']=['What voltage is used?']
  r,_,_=promote(self.queue,self.dev,self.frozen,[]);self.assertFalse(r['pass'])
 def test_contradiction_blocks(self):
  self.approved()
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'corpus.txt';p.write_text('Q: What is WiFi?\nA: Wired networking.\n')
   r,_,_=promote(self.queue,self.dev,self.frozen,[p]);self.assertFalse(r['pass']);self.assertEqual(r['issues'][0]['type'],'conflicting_answer')
 def test_edited_group_refused(self):
  self.queue['entries'][0]['group_id']='different'
  with self.assertRaises(ValueError):promote(self.queue,self.dev,self.frozen,[])

if __name__=='__main__':unittest.main()
