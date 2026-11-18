import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training_scripts'))
from grouped_split import split_rows,row_id

class SplitTests(unittest.TestCase):
 def setUp(self):self.rows=['Q: wifi?\nA: Wireless networking.','Q: explain WiFi\nA: Wireless networking.','Q: memory?\nA: Use memreport.','Q: sensor?\nA: Measures temperature.','Q: voltage?\nA: Five volts.','Q: power?\nA: Use USB.']
 def test_paraphrases_stay_together(self):
  parts,m=split_rows(self.rows,.2,test_frac=.2)
  location={i:k for k,ids in parts.items() for i in ids}
  self.assertEqual(location[0],location[1]);self.assertEqual(len(location),len(self.rows))
  groups=[{x['group_id'] for x in rows} for rows in m['partitions'].values()]
  for i,a in enumerate(groups):
   for b in groups[i+1:]:self.assertFalse(a&b)
 def test_explicit_groups(self):
  groups={row_id(r):str(i) for i,r in enumerate(self.rows)}
  groups[row_id(self.rows[4])]=groups[row_id(self.rows[5])]='same-fact'
  parts,_=split_rows(self.rows,.3,explicit=groups)
  self.assertTrue(any(4 in ids and 5 in ids for ids in parts.values()))
 def test_deterministic(self):self.assertEqual(split_rows(self.rows,.3,19),split_rows(self.rows,.3,19))
 def test_single_fact_no_fallback(self):
  with self.assertRaises(ValueError):split_rows(self.rows[:2],.3)
 def test_incomplete_map_rejected(self):
  with self.assertRaises(ValueError):split_rows(self.rows,.2,explicit={})
 def test_bad_fraction(self):
  for f in [float('nan'),1,-.1]:
   with self.assertRaises(ValueError):split_rows(self.rows,f)

if __name__=='__main__':unittest.main()
