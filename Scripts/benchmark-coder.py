#!/usr/bin/env python3
"""Compare installed Qwen models with the same coding suite on a physical iPhone."""
import argparse,json,os,subprocess,time
from pathlib import Path

BUNDLE='com.example.Nuvex'

def copy_metrics(device,dest):
    r=subprocess.run(['xcrun','devicectl','device','copy','from','--device',device,'--domain-type','appDataContainer',
        '--domain-identifier',BUNDLE,'--source','Library/Caches/QwenBench.json','--destination',str(dest),'--timeout','12','-q'],
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=18)
    if r.returncode:return []
    try:return json.loads(dest.read_text())
    except (OSError,ValueError):return []

def run(device,out,n,rounds,model_id,threads):
    catalog=json.loads((Path(__file__).resolve().parents[1]/'Core/Resources/Weights.json').read_text())
    model=next(item['title'] for item in catalog if item['id']==model_id)
    launchers=[]
    for i in range(1,rounds+1):
        prefix=out/f'round{i}'
        prior=copy_metrics(device,out/'prior.json')
        old=prior[0]['id'] if prior else None
        env=dict(QWEN_TEST_MODEL=model_id,QWEN_BENCH='1',QWEN_MODE='metal',QWEN_THREADS=str(threads),
                 QWEN_TOKENS=str(n),QWEN_BENCH_SUITE='coder15',QWEN_BENCH_MTP='0')
        with prefix.with_suffix('.console.txt').open('w') as log:
            child=subprocess.Popen(['xcrun','devicectl','device','process','launch','--console','--terminate-existing',
                '--device',device,'--environment-variables',json.dumps(env),BUNDLE],stdout=log,stderr=subprocess.STDOUT)
        launchers.append(child)
        seen=0;start=time.monotonic()
        print(f'round {i} launched',flush=True)
        while time.monotonic()-start<1000:
            time.sleep(2)
            rows=copy_metrics(device,out/'latest.json')
            if not rows or rows[0]['id']==old:
                if child.poll() is not None:raise RuntimeError(f'App exited before producing results, see {prefix}.console.txt')
                continue
            if len(rows)>seen:
                for r in rows[seen:]:
                    if r.get('model')!=model or 'usage' not in r:raise RuntimeError(str(r.get('note','Incorrect model')))
                    if not r['note'].startswith('Metal'):raise RuntimeError('Metal was not selected')
                    u=r['usage'];rate=(u['output']-1)/u['decodeSeconds'] if u['output']>1 else None
                    print(f"{i} case {seen+1}: output={u['output']} decode={rate} thermal={r['resources']['thermal']}",flush=True)
                    seen+=1
                prefix.with_suffix('.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
            if any(r.get('resources',{}).get('thermal')==3 for r in rows):raise RuntimeError('Critical thermal state, stopping')
            if len(rows)==6:
                if rows[0]['answer']!='5':raise RuntimeError('Arithmetic control failed')
                break
        else:raise TimeoutError('Timed out waiting for App benchmark')
        if i<rounds:time.sleep(8)
    # Detach cleanly by launching the normal App after all results are saved.
    subprocess.run(['xcrun','devicectl','device','process','launch','--terminate-existing','--device',device,
        '--environment-variables',json.dumps(dict(QWEN_TEST_MODEL=model_id,QWEN_CODER_DEFAULTS='1')),BUNDLE],check=True,timeout=45)
    for child in launchers:
        try:child.wait(timeout=5)
        except subprocess.TimeoutExpired:pass

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device', default=os.environ.get('DEVICE_ID'), required=not bool(os.environ.get('DEVICE_ID')))
    p.add_argument('--output',type=Path,default=Path('.build/coder15/results'))
    p.add_argument('--model',default='coder15')
    p.add_argument('--threads',type=int,choices=range(1,9),default=4)
    p.add_argument('--rounds',type=int,choices=[1,2,3],default=3)
    p.add_argument('--tokens',type=int,choices=[512,768,1024,1536],default=768)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    run(a.device,a.output,a.tokens,a.rounds,a.model,a.threads)
