#!/usr/bin/env python3
"""Execute the phone's unedited coding answers against independent checks.

Review generated sources before running this tool. Execution is on the Mac;
generation and all timing data come from the physical iPhone App.
"""
import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

NAMES = ['merge_intervals', 'LRUCache', 'top_k_frequent', 'RingBuffer', 'binarySearch']
PY_CHECKS = [r'''
import copy, random
def reference(xs):
    result=[]
    for a,b in sorted(xs):
        if result and a<=result[-1][1]: result[-1][1]=max(result[-1][1],b)
        else: result.append([a,b])
    return result
cases=[[],[[1,2]],[[5,8],[1,3],[3,6]],[[1,10],[2,3]],[[1,1],[1,1]],
       [[-5,-2],[-3,0],[4,5]],[[8,9],[2,3],[5,6]]]
rng=random.Random(7319)
for _ in range(100):
    xs=[]
    for _ in range(rng.randrange(25)):
        a,b=sorted([rng.randrange(-20,21),rng.randrange(-20,21)])
        xs.append([a,b])
    cases.append(xs)
for xs in cases:
    original=copy.deepcopy(xs)
    result=merge_intervals(xs)
    check(result==reference(original), 'incorrect merge')
    check(xs==original, 'input mutated')
''',r'''
from collections import OrderedDict
import random
rng=random.Random(7319)
for capacity in [1,2,3,8]:
    cache=LRUCache(capacity)
    reference=OrderedDict()
    check(cache.get(100)==-1, 'initial miss')
    for _ in range(500):
        key=rng.randrange(12)
        if rng.random()<0.6:
            value=rng.randrange(-1,5)
            cache.put(key,value)
            if key in reference: del reference[key]
            reference[key]=value
            if len(reference)>capacity: reference.popitem(last=False)
        else:
            expected=reference.get(key,-1)
            if key in reference: reference.move_to_end(key)
            check(cache.get(key)==expected, 'LRU value/eviction/recency')
    for key in range(12):
        expected=reference.get(key,-1)
        if key in reference: reference.move_to_end(key)
        check(cache.get(key)==expected, 'final LRU contents')
''',r'''
from collections import Counter
import random
rng=random.Random(7319)
cases=[([],3),([1],0),([1],-1),([3,2,1],2),([-2,-1,-2,3,3],9)]
for _ in range(100):
    cases.append(([rng.randrange(-8,9) for _ in range(rng.randrange(50))],rng.randrange(-2,22)))
for nums,k in cases:
    original=list(nums)
    counts=Counter(nums)
    expected=sorted(counts,key=lambda n:(-counts[n],n))[:max(0,k)]
    check(top_k_frequent(nums,k)==expected, 'frequency/tie order')
    check(nums==original, 'input mutated')
''']

SWIFT_CHECKS = [r'''
for capacity in [1,2,3,8] {
    var ring=RingBuffer<Int>(capacity:capacity)
    var reference=[Int]()
    check(ring.count==0,"initial count")
    check(ring.pop()==nil,"empty pop")
    for i in 0..<400 {
        if i%4 != 3 {
            ring.push(i)
            reference.append(i)
            if reference.count>capacity { reference.removeFirst() }
        } else {
            let expected: Int? = reference.isEmpty ? nil : reference.removeFirst()
            check(ring.pop()==expected,"FIFO overwrite/wrap")
        }
        check(ring.count==reference.count,"count")
    }
    while !reference.isEmpty { check(ring.pop()==reference.removeFirst(),"drain") }
    check(ring.pop()==nil,"drained empty")
    check(ring.count==0,"drained count")
}
var strings=RingBuffer<String>(capacity:2)
strings.push("a"); strings.push("b"); strings.push("c")
check(strings.pop()=="b","generic overwrite")
check(strings.pop()=="c","generic FIFO")
check(strings.pop()==nil,"generic empty")
''',r'''
let fixed: [[Int]] = [[],[1],[1,1,1],[-3,-2,-2,0,4,4,9],[0,1,2,3,4]]
var cases=fixed
for length in 0..<100 { cases.append((0..<length).map { $0/3-10 }) }
for values in cases {
    for target in -15...40 {
        check(binarySearch(values,target:target)==(values.firstIndex(of:target) ?? -1),"first matching index")
    }
}
''']

def extract(answer):
    blocks=re.findall(r'```(?:python|python3|swift)?\s*\n(.*?)```',answer,re.S)
    return '\n\n'.join(blocks).strip()+'\n' if blocks else answer.strip()+'\n'

def run_check(source,index,directory):
    name=NAMES[index]
    ext='py' if index<3 else 'swift'
    path=directory/f'{name}.{ext}'
    path.write_text(source)
    result={'task':name,'source':str(path),'passed':False}
    try:
        if index<3:
            tree=ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node,(ast.Import,ast.ImportFrom)):
                    modules=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module or '']
                    if any(m.split('.')[0] not in {'collections','typing','dataclasses','functools','heapq','bisect','math'} for m in modules):
                        raise ValueError('Review required for import')
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in {'open','eval','exec','compile','__import__','input','breakpoint'}:
                    raise ValueError('Review required for call')
            harness="""
checks=0
def check(condition, message):
    global checks
    checks+=1
    if not condition: raise AssertionError(message)
"""
            # Keep reference imports out of the generated module's globals.
            # A missing OrderedDict/Counter import must remain a real failure.
            harness+="\nnamespace={'__name__':'candidate'}\nexec("+repr(source)+",namespace)\n"+name+"=namespace["+repr(name)+"]\n"+PY_CHECKS[index]+"\nprint(checks)\n"
            executable=[sys.executable,'-I','-B','-c',harness]
        else:
            main=directory/'main.swift'
            main.write_text('import Darwin\n'+'''
var checks=0
func check(_ condition: @autoclosure () -> Bool, _ message: String) {
    checks += 1
    if !condition() { print("FAIL: " + message); exit(1) }
}
'''+SWIFT_CHECKS[index-3]+'\nprint(checks)\n')
            binary=directory/name
            build=subprocess.run(['xcrun','swiftc','-O','-module-cache-path',str(directory/'module-cache'),str(path),str(main),'-o',str(binary)],capture_output=True,text=True,timeout=60)
            if build.returncode:
                result.update(stage='compile',error=build.stderr[:5000])
                return result
            executable=[str(binary.resolve())]
        policy='(version 1)(allow default)(deny network*)(deny file-write*)'
        run=subprocess.run(['/usr/bin/sandbox-exec','-p',policy,*executable],capture_output=True,text=True,timeout=8)
        if run.returncode:
            result.update(stage='execute',exitCode=run.returncode,error=(run.stderr or run.stdout)[-5000:])
        else:
            result.update(passed=True,checks=int(run.stdout.strip()))
    except (ValueError,SyntaxError,subprocess.TimeoutExpired) as e:
        result.update(stage='review/execute',error=str(e))
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('records',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    report=[]
    for record in args.records:
        rows=json.loads(record.read_text())
        if len(rows)!=6: raise ValueError(f'{record}: expected control plus five tasks')
        directory=args.output/record.stem
        directory.mkdir(parents=True,exist_ok=True)
        tasks=[run_check(extract(row['answer']),i,directory) for i,row in enumerate(rows[1:])]
        rates=[(r['usage']['output']-1)/r['usage']['decodeSeconds'] for r in rows[1:]]
        weighted=sum(r['usage']['output']-1 for r in rows[1:])/sum(r['usage']['decodeSeconds'] for r in rows[1:])
        report.append(dict(record=str(record),weightedDecodeTokensPerSecond=weighted,rates=rates,tasks=tasks))
    (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    for r in report:
        print(Path(r['record']).stem,round(r['weightedDecodeTokensPerSecond'],2),'tok/s',sum(t['passed'] for t in r['tasks']),'/5 tasks')
        for t in r['tasks']: print(t['task'], 'PASS' if t['passed'] else 'FAIL',t.get('checks',t.get('error',''))[:300] if isinstance(t.get('checks',t.get('error','')),str) else t['checks'])

if __name__=='__main__': main()
