import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training_scripts'))
from answer_scorecard import score,score_case,load_suite

class ScorecardTests(unittest.TestCase):
 def setUp(self):self.case={'id':'c','topic':'commands','group_id':'g','prompt':'Q: memory\nDo:','expected_commands':['memreport']}
 def test_exact_command(self):
  self.assertTrue(score_case(self.case,{'answer':'Do: memreport'})['pass'])
  for x in ['memreport; reboot','MEMREPORT','Type memreport','']:
   self.assertFalse(score_case(self.case,{'answer':x})['pass'])
 def test_fact_boundaries_and_forbidden(self):
  c={**self.case,'expected_commands':[],'required_facts':[{'id':'x','any_of':['mem']}],'forbidden_phrases':['erase flash']}
  self.assertFalse(score_case(c,{'answer':'memory'})['pass'])
  self.assertFalse(score_case(c,{'answer':'mem then erase flash'})['pass'])
  self.assertTrue(score_case(c,{'answer':'Use mem.'})['pass'])
 def test_missing_and_regression(self):
  suite={'cases':[self.case]}
  old=score(suite,{'responses':[{'id':'c','answer':'memreport'}]})
  new=score(suite,{'responses':[]},old)
  self.assertEqual(new['regressions'],['c']);self.assertEqual(new['pass_rate'],0)
 def test_duplicate_and_extra_rejected(self):
  for rows in [[{'id':'x','answer':'x'}],[{'id':'c'},{'id':'c'}]]:
   with self.assertRaises(ValueError):score({'cases':[self.case]},{'responses':rows})
 def test_refusal(self):
  c={**self.case,'expected_commands':[],'refusal_phrases':['outside my domain']}
  self.assertTrue(score_case(c,{'answer':'This is outside my domain.'})['pass'])
  self.assertFalse(score_case(c,{'answer':'Sure here is a poem.'})['pass'])
 def test_bundled_suite(self):self.assertEqual(len(load_suite(Path(__file__).resolve().parents[1]/'evaluation/hardwareone.json')['cases']),4)

if __name__=='__main__':unittest.main()
