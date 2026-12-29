#!/usr/bin/env python3
"""Check different native app requests with the actual local Pi/Engine path."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
BUNDLE='com.example.Nuvex'

def call(args,**kwargs):
    return subprocess.run(args,check=True,capture_output=True,text=True,**kwargs).stdout.strip()

def read(path,default=None):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return default

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label',default='after')
    p.add_argument('--device',default=os.environ.get('SIMULATOR_ID','booted'))
    p.add_argument('--app',type=Path,default=ROOT/'.build/DD/Build/Products/Debug-iphonesimulator/Nuvex.app')
    p.add_argument('--cases',nargs='+',choices=['converter','converter_alt','note','split','textstats','settings'],default=['converter','converter_alt','note','split','textstats','settings'])
    a=p.parse_args();os.chdir(ROOT)
    out=ROOT/'.build/intent-validation'/a.label;out.mkdir(parents=True,exist_ok=True)
    call(['xcrun','simctl','install',a.device,str(a.app.resolve())])
    data=Path(call(['xcrun','simctl','get_app_container',a.device,BUNDLE,'data']))
    model='qwen2.5-coder-3b-instruct-q4_k_m.gguf'
    if not (data/'Documents'/model).exists():call(['cp','-c',str(ROOT/'Models'/model),str(data/'Documents'/model)])
    clean={k:v for k,v in os.environ.items() if not k.startswith('SIMCTL_CHILD_QWEN_')}
    results=[]
    for case in a.cases:
        report=data/'Library/Caches/NativeIntent.json';report.unlink(missing_ok=True)
        calls=data/'Library/Caches/LocalAgentCalls.json';calls.unlink(missing_ok=True)
        checks=data/'Library/Caches/NativeAuthoringChecks.json';checks.unlink(missing_ok=True)
        env={**clean,'SIMCTL_CHILD_QWEN_TEST_MODEL':'coder3','SIMCTL_CHILD_QWEN_LOCAL_AGENT_ONLY':'1',
             'SIMCTL_CHILD_QWEN_NATIVE_SMOKE':'intent','SIMCTL_CHILD_QWEN_NATIVE_INTENT':case}
        launch=call(['xcrun','simctl','launch','--terminate-running-process',
            '--stderr='+str(out/f'{case}.console.txt'),a.device,BUNDLE],env=env)
        pid=int(launch.rsplit(':',1)[1].strip())
        print('launch',a.label,case,launch,flush=True)
        started=time.monotonic();seen=0
        while time.monotonic()-started<600:
            time.sleep(2)
            measurements=read(calls,[])
            if len(measurements)>seen:
                for m in measurements[seen:]:
                    if m['file']!=model or m['backend']!='cpu':raise RuntimeError('Unexpected inference source')
                    u=m['usage'];print(case,'input',u['input'],'output',u['output'],flush=True)
                seen=len(measurements)
            result=read(report,{})
            try:os.kill(pid,0)
            except ProcessLookupError:
                if 'passed' not in result:raise RuntimeError('Test app exited or was replaced before producing a result')
            if 'passed' in result:
                if result.get('source')!='local':raise RuntimeError('Local provider was not used')
                (out/f'{case}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
                (out/f'{case}-calls.json').write_text(json.dumps(measurements,ensure_ascii=False,indent=2)+'\n')
                (out/f'{case}-checks.json').write_text(json.dumps(read(checks,[]),ensure_ascii=False,indent=2)+'\n')
                transcript=data/'Library/Application Support/Conversations'/result['id']/'agent.json'
                if transcript.exists():(out/f'{case}-agent.json').write_bytes(transcript.read_bytes())
                print(case,'PASS' if result['passed'] else 'FAIL',result.get('error',''),flush=True)
                results.append(result);break
        else:raise TimeoutError(case)
    (out/'summary.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
    call(['xcrun','simctl','launch','--terminate-running-process',a.device,BUNDLE],env=clean)
    return all(r['passed'] for r in results)

if __name__=='__main__':
    if not main():raise SystemExit(1)
