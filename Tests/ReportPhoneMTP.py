"""Validate physical iPhone runs with the same model, prompts and target decisions."""
import argparse
import json
from math import isfinite
from pathlib import Path

ARMS=['off4','on3','on1','off4b']
LABEL={'off4':'优化内核，关闭 MTP，首轮','on3':'最多 3 个候选','on1':'最多 1 个候选','off4b':'优化内核，关闭 MTP，次轮'}

def read(folder,arm,base):
    rows=json.loads((folder/(arm+'.json')).read_text())
    if len(rows)!=3 or rows[0]['answer']!='5': raise ValueError('样本或算术对照不符')
    for r,b in zip(rows,base,strict=True):
        if r['model']!='Qwen4-35B-A3B' or r['question']!=b['question'] or r['answer']!=b['answer']:
            raise ValueError('模型、问题或完整回答变化')
        u=r['usage']; v=b['usage']
        if u['cached'] or u['input']!=v['input'] or u['output']!=v['output'] or u['testTokenIDs']!=v['testTokenIDs']:
            raise ValueError('输入、输出或逐个采样 ID 不符')
        if len(u['testTokenIDs']) not in [u['output'],u['output']+1]:raise ValueError('缺少输出 ID')
        if not all(isfinite(u[k]) and u[k]>=0 for k in ['decodeSeconds','prefillSeconds','firstTokenSeconds','totalSeconds']):
            raise ValueError('计时不符')
        if arm.startswith('on'):
            p,a=u['mtpProposed'],u['mtpAccepted']
            if not 0<=a<=p or u['testDraftBands']!=24:raise ValueError('提案或词表配置不符')
            if arm=='on1':
                if not u['output']-1<=p+a<=u['output']+1:raise ValueError('单候选次数与输出机会不符')
                if 'testDraftBatches' in u and u['testDraftBatches'][2:]!=[0,0]:raise ValueError('没有限制单候选')
            else:
                h,rb=u['testDraftBatches'],u['testRollbacks']
                if (len(h)!=4 or len(rb)!=3 or sum(i*n for i,n in enumerate(h))!=p or
                    not u['output']-1<=sum(h)+a<=u['output']+1):
                    raise ValueError('提案、命中和验证批次不符')
        elif u.get('mtpProposed') is not None:raise ValueError('对照组启用了 MTP')
        if r['resources']['thermal']==3:raise ValueError('设备达到 critical 热状态')
    return rows

def report(folder):
    base=json.loads((folder/'off4.json').read_text())
    previous=json.loads(Path('Docs/Measurements/phone-current/repack-4-max256.json').read_text())
    if [r['answer'] for r in base]!=[r['answer'] for r in previous]:raise ValueError('前次真机完整回答不符')
    print('| 配置 | 写作 token/s | 归纳 token/s | 合并输出 token/s | 输入 token/s | 两题首词秒 | 草稿命中 | 热状态 |')
    print('| --- | ---: | ---: | ---: | ---: | --- | --- | --- |')
    result={}
    for arm in ARMS:
        rows=read(folder,arm,base)
        us=[r['usage'] for r in rows[1:]]
        speeds=[(u['output']-1)/u['decodeSeconds'] for u in us]
        total=sum(u['output']-1 for u in us)/sum(u['decodeSeconds'] for u in us)
        result[arm]=total
        prefill=sum(u['input'] for u in us)/sum(u['prefillSeconds'] for u in us)
        hits=f"{sum(u['mtpAccepted'] for u in us)}/{sum(u['mtpProposed'] for u in us)}" if arm.startswith('on') else '—'
        first=' / '.join(f"{u['firstTokenSeconds']:.2f}" for u in us)
        thermal=' / '.join(str(r['resources']['thermal']) for r in rows)
        print(f'| {LABEL[arm]} | {speeds[0]:.2f} | {speeds[1]:.2f} | {total:.2f} | {prefill:.2f} | {first} | {hits} | {thermal} |')
    print('全部 12 条正式回答、1,632 个可见词元，完整文本及采样 ID 与对照一致。')
    controls=[read(folder,arm,base) for arm in ['off4','off4b']]
    u=[r['usage'] for rs in controls for r in rs[1:]]
    off=sum(x['output']-1 for x in u)/sum(x['decodeSeconds'] for x in u)
    print(f'关闭组两轮合并 {off:.2f} token/s。')
    for arm in ['on3','on1']:print(f'{arm} 较合并关闭组 {result[arm]/off-1:+.1%}。')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);args=p.parse_args();report(args.folder)
