"""Build v24 graph kernels against exactly the measured v23 simulator source."""
import shlex
import subprocess
import sys
from pathlib import Path


linear, out = map(Path, sys.argv[1:3])
root = Path(__file__).parent
team, fold, sel = (linear/'sources').read_text().splitlines()
args = []
for line in Path('.build/lib-iphonesimulator/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make').read_text().splitlines():
    key, _, value = line.partition(' = ')
    if key in ('C_DEFINES', 'C_INCLUDES', 'C_FLAGS'):
        args.extend(shlex.split(value))
if not all(any(k in arg for arg in args) for k in ['iPhoneSimulator', '+i8mm']):
    sys.exit("请先准备 arm64 I8MM 模拟器库")
cc = ['xcrun','clang','-I',fold,'-I',team,'-I','Scripts/Native/Paging','-I','Scripts/Native/Expand',
      '-I','Scripts/Native/Depth','-I','Tests','-I','Scripts/Native/Fold',*args,
      '-DQWEN_EXTENDED_PAIR','-DQWEN_FOLD','-DQWEN_PAGING_DEFAULT="off"','-c']

def replace_once(s, anchor, replacement):
    if s.count(anchor) != 1:
        raise ValueError('Linear 源文件与预期不符 ' + anchor)
    return s.replace(anchor, replacement)

base = (linear/'ggml-cpu.c').read_text()
header = (root/'Gate.h').read_text().removeprefix('#pragma once\n')
header = replace_once(header, '#include "Exp.h"', (root/'Exp.h').read_text().removeprefix('#pragma once\n'))
anchor = 'typedef void (*qwen_v16_func)(const struct ggml_compute_params *, struct ggml_tensor *);'
s = replace_once(base, anchor, header+'\n'+anchor)
anchor = '        } else if (!cplan->use_ref && qwen_small_forward(node, &params)) {'
s = replace_once(s, anchor, '''        } else if (!cplan->use_ref && qg_dispatch(node, &params)) {
            // Single-node replacement, keeping the normal poll and barrier.
''' + anchor)
start = '    qp_start(threadpool->pager, cgraph, cplan);'
end = '    qp_end(threadpool->pager, ret);'
s = replace_once(s, start, start + '''
#ifdef QWEN_GATE_STATS
    memset(qg_counts, 0, sizeof(qg_counts));
#endif''')
s = replace_once(s, end, end + r'''
#ifdef QWEN_GATE_STATS
    if (threadpool->pager && threadpool->pager->rows && ret == GGML_STATUS_SUCCESS)
        fprintf(stderr,"GATE|%d|%d|%d|%d|%d|%d\n", qg_bits, threadpool->pager->rows,
                qg_counts[0], qg_counts[1], qg_counts[2], qg_counts[3]);
#endif''')
s = '#define QWEN_GATE_MODE 3\n'+s
(out/'ggml-cpu.c').write_text(s)
(out/'sources').write_bytes((linear/'sources').read_bytes())
(out/'linear').write_text(str(linear)+'\n')
(out/'Interface.h').write_text((linear/'Interface.h').read_text()+'\nvoid qwen_gate_switch(int mode);\n')
for target, flags in [('trial',['-DQWEN_GATE_TRIAL','-DQWEN_GATE_STATS']),
                      ('test',['-DQWEN_GATE_TRIAL','-DQWEN_GATE_TEST']),('cpu',[])]:
    subprocess.run(cc+flags+[out/'ggml-cpu.c','-o',out/(target+'.o')],check=True)
for label in ("before","after"):
    dest = out/(label+'.c')
    subprocess.run([sys.executable,'-B','Tests/TraceOther.py',
                    (linear if label=='before' else out)/'ggml-cpu.c',dest],check=True)
    subprocess.run(cc+[dest,'-o',out/(label+'.o')],check=True)
