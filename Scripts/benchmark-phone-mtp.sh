#!/bin/bash
# Compare the installed native MTP build, preserving each run in a fresh folder.
set -euo pipefail
cd "$(dirname "$0")/.."
resultdir=$(mktemp -d .build/phone-mtp-results.XXXXXXXX)
echo "本轮记录 $resultdir"
: "${DEVICE_ID:?Set DEVICE_ID to the target iPhone name or identifier}"
device="$DEVICE_ID"
for trial in off4 on3 on1 off4b; do
 threads=4
 mtp=0
 cap=3
 if [[ "$trial" == on1 ]]; then cap=1; fi
 if [[ "$trial" == on* ]]; then mtp=1; fi
 echo "$trial $(date)"
 DEVICECTL_CHILD_QWEN_PHONE_MAX_DRAFT=$cap DEVICECTL_CHILD_QWEN_BENCH_MTP=$mtp DEVICECTL_CHILD_QWEN_LIFT=1 Scripts/benchmark.sh "$device" qwen4 repack "$threads" 256 > "${resultdir}/$trial.log" 2>&1 || { tail -12 "${resultdir}/$trial.log";exit 1; }
 cp ".build/qwen4-repack-$threads-max256.json" "${resultdir}/$trial.json"
 tail -7 "${resultdir}/$trial.log"
 python3 - "$trial" "$resultdir" <<'PY'
import json,sys
from pathlib import Path
arm=sys.argv[1]
folder=Path(sys.argv[2])
r=json.loads((folder/(arm+'.json')).read_text())
b=json.loads(Path('Docs/Measurements/phone-current/repack-4-max256.json').read_text())
assert len(r)==3 and r[0]['answer']=='5'
for x,y in zip(r,b):
 assert x['model']=='Qwen4-35B-A3B'
 assert x['answer']==y['answer'],arm+' answer differs'
 assert x['usage']['input']==y['usage']['input']
 u=x['usage']
 if arm.startswith('on'):
  assert u.get('mtpProposed',-1)>=u.get('mtpAccepted',0)>=0
  assert u['testDraftBands']==24
  if arm=='on1':assert u['output']-1<=u['mtpProposed']+u['mtpAccepted']<=u['output']+1
 if arm!='off4':
  control=json.loads((folder/'off4.json').read_text())[r.index(x)]
  assert u['testTokenIDs']==control['usage']['testTokenIDs'], 'token IDs differ'
print('三题完整回答与真机基准一致')
PY
done

python3 -B Tests/ReportPhoneMTP.py "$resultdir"
