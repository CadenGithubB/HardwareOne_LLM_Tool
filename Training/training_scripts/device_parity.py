#!/usr/bin/env python3
"""Identity-locked serial capture and comparison using HardwareOne diagnostics.

No flashing or automatic port selection. Requires pyserial for capture/upload.
Credentials are prompted or supplied in HW1_TEST_USER / HW1_TEST_PASSWORD.
"""
import argparse
import base64
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time


def select_port(ports, path, identity):
    matches = [p for p in ports if p.device == path and p.serial_number == identity
               and p.vid == 0x303A and p.pid == 0x1001]
    if len(matches) != 1:
        raise ValueError('USB identity mismatch: refusing to open the port')
    return matches[0].device


class Device:
    def __init__(self, port, identity):
        import serial
        from serial.tools.list_ports import comports
        select_port(comports(), port, identity)
        self.serial = serial.Serial(port=None, baudrate=115200, timeout=0.1, write_timeout=5)
        self.serial.dtr = False
        self.serial.rts = False
        self.serial.port = port
        self.serial.open()
        self.transcript = ''
        # macOS / native USB may reset the S3 when the port opens. Let its
        # console finish booting before attempting authentication.
        self.drain(4)

    def close(self):
        self.serial.close()

    def drain(self, duration):
        end = time.monotonic() + duration
        result = bytearray()
        while time.monotonic() < end:
            result.extend(self.serial.read(self.serial.in_waiting or 1))
        text = result.decode('utf-8', errors='replace')
        self.transcript += text
        return text

    def command(self, text, timeout=10, predicate=None):
        if '\n' in text or '\r' in text:
            raise ValueError('Serial commands must be a single line')
        self.serial.write((text+'\n').encode())
        deadline = time.monotonic() + timeout
        output = ''
        while time.monotonic() < deadline:
            output += self.drain(0.15)
            if predicate is not None and predicate(output):
                return output
        if predicate is not None:
            raise TimeoutError('Device did not return the expected response')
        return output

    def login(self):
        user = os.environ.get('HW1_TEST_USER') or input('Device username: ')
        password = os.environ.get('HW1_TEST_PASSWORD') or getpass.getpass('Device password: ')
        if any(c.isspace() for c in user+password):
            raise ValueError('This runner currently requires credentials without whitespace')
        try:
            result = self.command(f'login {user} {password}', timeout=15,
                predicate=lambda s: '[serial] Login successful. User:' in s)
            # Do not retain login echoes or credentials in evidence files.
            if '[serial] Login successful. User:' not in result:
                raise ValueError('Login was not acknowledged; check device setup')
        finally:
            self.transcript = ''


def json_objects(text):
    decoder = json.JSONDecoder()
    for line in text.splitlines():
        for match in re.finditer(r'\{', line):
            try:
                obj, _ = decoder.raw_decode(line[match.start():])
                if isinstance(obj, dict):
                    yield obj
                    break
            except ValueError:
                continue


def start_generation(device, payload):
    # Firmware uses one generic "busy or failed" rejection for several causes.
    # Permit bounded retries, but never retry an ambiguous serial timeout or
    # diagnose every rejection as a busy coordinator.
    for attempt in range(5):
        response = device.command('llmgenerate json '+payload, timeout=10,
            predicate=lambda s:any('session' in o or o.get('ok') is False for o in json_objects(s)))
        reply = next(o for o in json_objects(response) if 'session' in o or o.get('ok') is False)
        if reply.get('ok') is True and 'session' in reply:
            return
        if 'busy' not in reply.get('error', '').lower():
            raise ValueError(f"Generation rejected: {reply.get('error', 'unknown error')}")
        device.drain(0.5)
    raise ValueError('Generation repeatedly rejected: firmware reports busy or failed to start; '
                     'unsupported command mode is also a possible cause')


def compare_capture(reference, capture, atol=0.03):
    if reference['binary_sha256'] != capture['binary_sha256']:
        raise ValueError('Capture and reference binary hashes differ')
    if not capture.get('readback_verified'):
        raise ValueError('Device model bytes were not verified by read-back')
    results = []
    for ref, sample in zip(reference['prompts'], capture['prompts']):
        if ref['prompt'] != sample['prompt']:
            raise ValueError('Capture prompt does not match reference')
        log = sample['log']
        count_match = re.search(r'Encoded prompt \(\d+ chars -> (\d+) tokens\)', log)
        pairs = [(int(i), int(t)) for i,t in re.findall(r'\btok\[(\d+)\]=(\d+)', log)]
        complete = count_match is not None and int(count_match[1]) == len(pairs) and len(pairs) <= 20
        ids = [t for i,t in sorted(pairs)]
        complete = complete and [i for i,t in sorted(pairs)] == list(range(len(ids)))
        comparisons = []
        for pos, values in re.findall(r'pos=(\d+) top5: ([^\r\n]+)', log):
            logits = ref.get('reference_prompt_logits', {}).get(pos)
            if logits is None:
                continue  # Generated positions are not teacher-forced prompt positions.
            top = [(int(t),float(v)) for t,v in re.findall(r'(\d+)\((-?[\d.]+)\)', values)]
            if len(top) != 5 or any(t >= len(logits) for t,v in top):
                continue
            error = max(abs(logits[t]-v) for t,v in top)
            comparisons.append({'position':int(pos), 'max_abs':error,
                                'pass':error <= atol,
                                'top_id_match':top[0][0] == max(range(len(logits)), key=logits.__getitem__)})
        expected = set(ref.get('reference_prompt_logits', {}))
        covered = {str(c['position']) for c in comparisons}
        result = {'token_ids_complete':bool(complete), 'token_ids_match':complete and ids == ref['input_ids'],
                  'observed_input_ids':ids, 'sampled_logits':comparisons,
                  'sampled_positions_complete': expected == covered and bool(expected),
                  'answer':sample.get('answer'),
                  'answer_matches_reference':sample.get('answer') == ref['export_answer']}
        result['nonfinite_diagnostic'] = bool(re.search(r'CRITICAL: NaN/Inf|\bnan=[1-9]', log))
        result['pass'] = (result['token_ids_match'] and result['sampled_positions_complete']
                          and not result['nonfinite_diagnostic']
                          and all(c['pass'] and c['top_id_match'] for c in comparisons))
        results.append(result)
    count_ok = len(reference['prompts']) == len(capture['prompts']) and bool(results)
    return {'schema_version':1, 'pass':count_ok and all(r['pass'] for r in results),
            'scope':'Prompt token IDs and sampled top-5 logits only; printed logits have 0.01 precision. '
                    'Answer comparison is informational because firmware applies additional sampling/stop rules. '
                    'No full device intermediate tensor comparison or performance certification.',
            'atol':atol, 'device_serial':capture['device_serial'], 'prompts':results}


def capture(device, model, prompts, binary, identity, timeout):
    verified = verify_file(device, binary, model)
    try:
        for cmd in ('llmenabled 1', 'llmkvprec 0', 'debugllmtokenizer 1 runtime',
                    'debugllmforward 1 runtime', 'debugllmgenerate 1 runtime'):
            device.command(cmd, timeout=0.5)
        loaded = device.command('llmload '+json.dumps(model), timeout=60,
                                predicate=lambda s:any('ready' in o or o.get('ok') is False for o in json_objects(s)))
        if not any(o.get('ready') is True for o in json_objects(loaded)):
            raise ValueError('Model did not load')
        report = {'schema_version':1, 'device_serial':identity, 'device_model_path':model,
                  'binary_sha256':hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
                  'readback_verified':verified,
                  'status':device.command('llmstatus json', timeout=10,
                      predicate=lambda s:any('state' in o for o in json_objects(s))), 'prompts':[]}
        for prompt in prompts:
            device.transcript = ''
            payload = json.dumps({'prompt':prompt, 'params':{'temperature':0.0,'max_tokens':16,'hard_cap':16}})
            start_generation(device, payload)
            end, answer, offset = time.monotonic()+timeout, '', 0
            while time.monotonic() < end:
                text = device.command(f'llmresult json {offset}', timeout=5,
                    predicate=lambda s:any('done' in o for o in json_objects(s)))
                obj = next(o for o in json_objects(text) if 'done' in o)
                answer += obj.get('text', '')
                offset += len(obj.get('text', '').encode('utf-8'))
                if obj['done'] and offset >= obj['len']:
                    break
            else:
                raise TimeoutError('Generation timed out')
            report['prompts'].append({'prompt':prompt,'answer':answer,'log':device.transcript})
    finally:
        for cmd in ('debugllmtokenizer 0 runtime','debugllmforward 0 runtime','debugllmgenerate 0 runtime'):
            device.command(cmd, timeout=0.3)
    return report


def validate_model_path(dest):
    if not re.fullmatch(r'/(?:system|sd)/llm/[A-Za-z0-9_.-]+\.bin', dest):
        raise ValueError('Upload destination must be a simple .bin filename under /system/llm/ or /sd/llm/')


def verify_file(device, source, dest, progress=None):
    validate_model_path(dest)
    expected = Path(source).read_bytes()
    if len(expected) < 64 or not expected.startswith(b'LLM1'):
        raise ValueError('Read-back verification requires an LLM1 model, not an empty/invalid input')
    offset = 0
    while offset < len(expected):
        # Retrying this exact read is safe; never retry an upload or generation
        # on an ambiguous timeout. Late responses for another offset cannot
        # satisfy this request, and no byte is counted until it matches.
        def matches(obj):
            return obj.get('success') is False or (
                'success' in obj and obj.get('offset') == offset)
        for attempt in range(3):
            try:
                text = device.command(f'fileread "{dest}" {offset} 4096 b64', timeout=30,
                    predicate=lambda s:any(matches(o) for o in json_objects(s)))
                break
            except TimeoutError as error:
                if attempt == 2:
                    raise TimeoutError(f'Model read-back timed out at byte {offset} '
                                       'after 3 read-only attempts') from error
                device.drain(0.25)
        obj = next((o for o in json_objects(text) if matches(o)), None)
        if obj is None:
            raise ValueError(f'No model read-back response for byte {offset}')
        if obj.get('success') is not True or obj.get('enc') != 'b64':
            raise ValueError('Device model read-back failed')
        data = base64.b64decode(obj['data'], validate=True)
        if (not data or obj.get('offset') != offset or obj.get('size') != len(expected)
                or data != expected[offset:offset+len(data)]):
            raise ValueError(f'Device model read-back mismatch at byte {offset}')
        offset += len(data)
        if progress is not None:
            progress(offset, len(expected))
    return True


def upload(device, source, dest):
    validate_model_path(dest)
    data = Path(source).read_bytes()
    if not data.startswith(b'LLM1'):
        raise ValueError('Only LLM1 model uploads are supported')
    # Serial ingress accepts 2047 bytes. 1024 raw bytes plus base64 and the
    # bounded path fit comfortably; BLE's smaller frame limit does not apply.
    for offset in range(0, len(data), 1024):
        block = data[offset:offset+1024]
        final = ' final' if offset+len(block) == len(data) else ''
        text = device.command(f'filewrite "{dest}" {offset} {base64.b64encode(block).decode()}{final}',
            predicate=lambda s:any('success' in o for o in json_objects(s)))
        obj = next(o for o in json_objects(text) if 'success' in o)
        if obj.get('success') is not True or obj.get('size') != offset+len(block):
            raise ValueError(f'Upload failed at offset {offset}: {obj}')
    return {'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),
            'readback_verified':verify_file(device, source, dest)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port')
    p.add_argument('--serial-number', help='Exact USB serial identity; required for all device access')
    sub = p.add_subparsers(dest='action', required=True)
    u = sub.add_parser('upload')
    u.add_argument('--binary',type=Path,required=True)
    u.add_argument('--device-path',required=True)
    c = sub.add_parser('capture')
    c.add_argument('--binary',type=Path,required=True)
    c.add_argument('--device-path',required=True)
    c.add_argument('--prompts',type=Path,required=True)
    c.add_argument('--output',type=Path,required=True)
    c.add_argument('--timeout',type=float,default=180)
    v = sub.add_parser('compare')
    v.add_argument('--reference',type=Path,required=True)
    v.add_argument('--capture',type=Path,required=True)
    v.add_argument('--output',type=Path,required=True)
    v.add_argument('--atol',type=float,default=0.03)
    args=p.parse_args()
    try:
        if hasattr(args, 'output'):
            inputs = [getattr(args, k, None) for k in ('binary','prompts','reference','capture')]
            if args.output.resolve() in [v.resolve() for v in inputs if isinstance(v, Path)]:
                raise ValueError('Output must not overwrite an input')
        if args.action == 'compare':
            if not math.isfinite(args.atol) or args.atol < 0:
                raise ValueError('atol must be finite and nonnegative')
            result=compare_capture(json.loads(args.reference.read_text()),json.loads(args.capture.read_text()),args.atol)
            args.output.write_text(json.dumps(result,indent=2)+'\n')
            print('PASS' if result['pass'] else 'FAIL')
            return 0 if result['pass'] else 1
        if not args.port or not args.serial_number:
            raise ValueError('Both --port and --serial-number are required')
        if args.action == 'capture' and (not math.isfinite(args.timeout) or args.timeout <= 0):
            raise ValueError('Timeout must be finite and positive')
        device=Device(args.port,args.serial_number)
        try:
            device.login()
            if args.action == 'upload':
                print(json.dumps(upload(device,args.binary,args.device_path)))
            else:
                prompts=json.loads(args.prompts.read_text())
                if not isinstance(prompts,list) or not prompts or not all(isinstance(x,str) and x for x in prompts):
                    raise ValueError('Prompts must be a nonempty array of nonempty strings')
                result=capture(device,args.device_path,prompts,args.binary,args.serial_number,args.timeout)
                args.output.write_text(json.dumps(result,indent=2)+'\n')
        finally:
            device.close()
        return 0
    except (ValueError,OSError,TimeoutError) as e:
        print(f'ERROR: {e}',file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
