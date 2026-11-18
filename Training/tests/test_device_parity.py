import copy
import base64
import json
import tempfile
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training_scripts'))
from device_parity import select_port, compare_capture, json_objects, start_generation, capture, verify_file


class DeviceParityTests(unittest.TestCase):
    def setUp(self):
        self.ref={'binary_sha256':'fixture','prompts':[{'prompt':'Q: test\nA:', 'input_ids':[3,7],
            'reference_prompt_logits':{'0':[5,4,3,2,1],'1':[5,4,3,2,1]},'export_answer':'answer'}]}
        self.cap={'binary_sha256':'fixture','readback_verified':True,'device_serial':'test',
            'prompts':[{'prompt':'Q: test\nA:','answer':'answer',
            'log':'Encoded prompt (10 chars -> 2 tokens)\ntok[0]=3\ntok[1]=7\n'
                  'pos=0 top5: 0(5.00) 1(4.00) 2(3.00) 3(2.00) 4(1.00)\n'
                  'pos=1 top5: 0(5.00) 1(4.00) 2(3.00) 3(2.00) 4(1.00)\n'}]}

    def test_wrong_board_identity_refused(self):
        ports=[SimpleNamespace(device='/dev/test',serial_number='other-board',vid=0x303a,pid=0x1001)]
        with self.assertRaises(ValueError):
            select_port(ports,'/dev/test','test-board')
        self.assertEqual(select_port(ports,'/dev/test','other-board'),'/dev/test')

    def test_complete_sample_passes(self):
        self.assertTrue(compare_capture(self.ref,self.cap)['pass'])

    def test_generation_prompt_tracking_is_not_duplicate_tokenization(self):
        self.cap['prompts'][0]['log'] += 'prompt_tok[0]=3\nprompt_tok[1]=7\n'
        self.assertTrue(compare_capture(self.ref,self.cap)['pass'])

    def test_wrong_tokens_and_logits_fail(self):
        for before,after in [('tok[1]=7','tok[1]=6'),('0(5.00)','0(6.00)')]:
            cap=copy.deepcopy(self.cap)
            cap['prompts'][0]['log']=cap['prompts'][0]['log'].replace(before,after)
            self.assertFalse(compare_capture(self.ref,cap)['pass'])

    def test_missing_logs_fail(self):
        self.cap['prompts'][0]['log']=''
        self.assertFalse(compare_capture(self.ref,self.cap)['pass'])

    def test_unverified_model_rejected(self):
        self.cap['readback_verified']=False
        with self.assertRaises(ValueError):
            compare_capture(self.ref,self.cap)

    def test_prefixed_json_response(self):
        self.assertEqual(list(json_objects('[1234] {"success":true,"size":123}\n')), [{'success':True,'size':123}])

    def test_nonfinite_diagnostics_fail(self):
        self.cap['prompts'][0]['log'] += 'CRITICAL: NaN/Inf in final_norm'
        self.assertFalse(compare_capture(self.ref,self.cap)['pass'])

    def test_busy_coordinator_retries_explicit_rejection_only(self):
        class Fake:
            calls = 0
            def command(self, *args, **kwargs):
                self.calls += 1
                return '{"ok":false,"error":"busy or failed to start"}' if self.calls == 1 else '{"ok":true,"session":2}'
            def drain(self, duration):
                pass
        device = Fake()
        start_generation(device, '{}')
        self.assertEqual(device.calls, 2)

    def test_readback_retries_same_offset_and_reports_verified_progress(self):
        data = b'LLM1' + bytes(60)
        class Fake:
            def __init__(self): self.calls=[]
            def drain(self, duration): pass
            def command(self, command, **kwargs):
                self.calls.append(command)
                if len(self.calls)==1: raise TimeoutError('serial timeout')
                stale={'success':True,'offset':99,'size':64,'enc':'b64','data':''}
                good={'success':True,'offset':0,'size':64,'enc':'b64','data':base64.b64encode(data).decode()}
                self_stale=json.dumps(stale)
                assert not kwargs['predicate'](self_stale)
                return self_stale+'\n'+json.dumps(good)
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'model.bin';source.write_bytes(data);device=Fake();progress=[]
            self.assertTrue(verify_file(device,source,'/sd/llm/model.bin',lambda done,total:progress.append((done,total))))
            self.assertEqual(device.calls[0],device.calls[1]);self.assertEqual(progress,[(64,64)])

    def test_readback_timeout_is_bounded_and_identifies_offset(self):
        class Fake:
            calls=0
            def drain(self, duration): pass
            def command(self, *args, **kwargs):
                self.calls+=1;raise TimeoutError('serial timeout')
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'model.bin';source.write_bytes(b'LLM1'+bytes(60));device=Fake()
            with self.assertRaisesRegex(TimeoutError,'byte 0 after 3'):
                verify_file(device,source,'/sd/llm/model.bin')
            self.assertEqual(device.calls,3)

    def test_load_failure_disables_runtime_debug_flags(self):
        class Fake:
            commands = []
            def command(self, command, **kwargs):
                self.commands.append(command)
                return '{"ok":false,"error":"cannot load"}'
        device = Fake()
        with patch('device_parity.verify_file', return_value=True):
            with self.assertRaisesRegex(ValueError, 'Model did not load'):
                capture(device, '/system/llm/test.bin', ['test'], Path('unused'), 'test', 10)
        self.assertEqual(device.commands[-3:], ['debugllmtokenizer 0 runtime',
                         'debugllmforward 0 runtime', 'debugllmgenerate 0 runtime'])


if __name__=='__main__':
    unittest.main()
