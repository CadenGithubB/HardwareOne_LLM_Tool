import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training_scripts'))
from audit_usefulness import audit,retrieval,BM25

class AuditTests(unittest.TestCase):
 def test_multiturn_and_modes(self):
  result,pairs=audit('Q: First?\nA: One.\nQ: Next?\nDo: status\n\nProse.')
  self.assertEqual(result['paragraphs'],2)
  self.assertEqual(result['question_counts_per_paragraph'],{2:1,0:1})
  self.assertEqual(pairs[0]['answer'],'One.')
  self.assertEqual(pairs[1]['answer'],'status')
 def test_known_fact_holdout(self):
  _,pairs=audit('Q: wireless status\nDo: wifistatus\n\nQ: wifi status\nDo: wifistatus\n\nQ: network state\nDo: wifistatus')
  result=retrieval(pairs)
  self.assertEqual(result['query_count'],1)
  self.assertEqual(result['documents'],1)
  self.assertEqual(result['modes']['Do:']['top1_accuracy'],1)
 def test_conflicting_question_excluded(self):
  _,pairs=audit('Q: same\nA: one\n\nQ: same\nA: two\n\nQ: unique\nA: third')
  self.assertEqual(retrieval(pairs)['documents'],1)
 def test_ranking(self):
  self.assertEqual(BM25(['wifi network','memory usage']).search('wifi')[0][1],0)

if __name__=='__main__':unittest.main()
