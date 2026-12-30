#!/usr/bin/env python3
"""Run existing mini-app workflows with in-process GGUF inference, no relay."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = 'com.example.Nuvex'

def command(args, **kwargs):
    return subprocess.run(args, check=True, capture_output=True, text=True, **kwargs).stdout.strip()

def read(path, default=None):
    try: return json.loads(path.read_text())
    except (OSError, ValueError): return default

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='qwen352')
    parser.add_argument('--device', default='booted')
    parser.add_argument('--output', type=Path, default=ROOT/'.build/local-miniapp-validation')
    args = parser.parse_args()
    os.chdir(ROOT)
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    spec = next(x for x in read(ROOT/'Core/Resources/Weights.json') if x['id'] == args.model)
    command(['xcrun','simctl','install',args.device,str(ROOT/'.build/DD/Build/Products/Debug-iphonesimulator/Nuvex.app')])
    data = Path(command(['xcrun','simctl','get_app_container',args.device,BUNDLE,'data']))
    for f in spec['files']:
        src = ROOT/'Models'/f['name']; dest = data/'Documents'/f['name']
        if not dest.exists(): command(['cp','-c',str(src),str(dest)])
        with dest.open('rb') as stream:
            digest = hashlib.file_digest(stream,'sha256').hexdigest()
        if dest.stat().st_size != f['bytes'] or digest != f['sha256']:
            raise RuntimeError('Simulator model file failed checksum validation')
    print('Model installed and SHA-256 verified:',spec['title'],flush=True)
    cache = data/'Library/Caches'
    base_env = {k:v for k,v in os.environ.items() if not k.startswith('SIMCTL_CHILD_QWEN_')}
    base_env.update(SIMCTL_CHILD_QWEN_TEST_MODEL=args.model,SIMCTL_CHILD_QWEN_LOCAL_AGENT_ONLY='1')

    def launch(env, name):
        logfile = out/f'{name}.console.txt'
        print(command(['xcrun','simctl','launch','--terminate-running-process',
            '--stdout='+str(out/f'{name}.stdout.txt'),'--stderr='+str(logfile),args.device,BUNDLE],
            env={**base_env,**env}),flush=True)

    def stage(name,flag,result_name,terminal):
        report = cache/result_name
        report.unlink(missing_ok=True)
        calls = cache/'LocalAgentCalls.json'; calls.unlink(missing_ok=True)
        launch({flag:'1' if name=='html' else 'new'},name)
        seen = 0; started = time.monotonic()
        while time.monotonic()-started < 1200:
            time.sleep(2)
            measurements = read(calls,[])
            if len(measurements)>seen:
                for row in measurements[seen:]:
                    if row['model'] != spec['title'] or row['file'] != spec['files'][0]['name']:
                        raise RuntimeError('Unexpected model, stopping test')
                    usage = row['usage']
                    rate = (usage['output']-1)/usage['decodeSeconds'] if usage['output']>1 else 0
                    print(f"{name} inference {seen+1}: input={usage['input']} output={usage['output']} decode={rate:.2f} tok/s truncated={row['cutShort']}",flush=True)
                    seen += 1
                (out/f'{name}-calls.json').write_text(json.dumps(measurements,ensure_ascii=False,indent=2)+'\n')
            result = read(report,{})
            if result and (terminal in result or 'error' in result):
                if result.get('source') != 'local': raise RuntimeError('Local provider was not confirmed')
                (out/f'{name}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
                print(name,'finished:',list(result),flush=True)
                return result, measurements
        raise TimeoutError(name+' did not complete')

    native, native_calls = stage('native','SIMCTL_CHILD_QWEN_NATIVE_SMOKE','NativeSmoke.json','rollback')
    native_ok = ('error' not in native and native.get('copy')=='isolated'
        and '新的计数器' in native.get('modified','') and '再加一次' in native.get('modified','')
        and all(read_json_count(native.get(k,''))==2 for k in ['tap','afterEdit','rollback']))
    restart_ok = False
    if 'code' in native:
        report = cache/'NativeSmoke.json'; report.unlink(missing_ok=True)
        launch({'SIMCTL_CHILD_QWEN_NATIVE_SMOKE':native['id']},'restart')
        for _ in range(100):
            time.sleep(0.2)
            restored = read(report,{})
            if 'restored' in restored or 'error' in restored:
                (out/'restart.json').write_text(json.dumps(restored,ensure_ascii=False,indent=2)+'\n')
                restart_ok = read_json_count(restored.get('restored',''))==2
                break
    html, html_calls = stage('html','SIMCTL_CHILD_QWEN_AGENT_SMOKE','CodingSmoke.json','passed')
    for name, result in [('native',native),('html',html)]:
        if 'id' in result:
            folder = data/'Library/Application Support/Conversations'/result['id']
            transcript = folder/'conversation.json'
            if transcript.exists(): shutil.copyfile(transcript,out/f'{name}-conversation.json')
    summary = dict(model=spec['title'],quantization=spec['quant'],source='local',remoteFallbackAllowed=False,
        platform='iOS 17.2 Simulator on Apple M2 Pro',nativePassed=native_ok,restartPassed=restart_ok,
        htmlPassed=html.get('passed') is True,htmlFirstFileSaved=html.get('firstFileSaved'),
        calls=len(native_calls)+len(html_calls))
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    normal_env = {k:v for k,v in base_env.items() if not k.startswith('SIMCTL_CHILD_QWEN_')}
    if native_ok: normal_env['SIMCTL_CHILD_QWEN_STUDIO_OPEN'] = native['id']
    command(['xcrun','simctl','launch','--terminate-running-process',args.device,BUNDLE],env=normal_env)
    return native_ok and restart_ok and html.get('passed') is True

def read_json_count(text):
    try: return json.loads(text).get('count')
    except (ValueError,AttributeError): return None

if __name__=='__main__':
    if not main(): raise SystemExit(1)
