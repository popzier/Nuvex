"""Build a temporary graph-counting worker object for the boundary test."""
from pathlib import Path
import shlex
import subprocess
import sys

depth, fold, out = map(Path,sys.argv[1:])
src = (fold/'ggml-cpu.c').read_text()
marker = 'static thread_ret_t ggml_graph_compute_thread(void * data) {'
loop = '    for (int node_n = 0; node_n < cgraph->n_nodes &&'
if src.count(marker) != 1 or src.count(loop) != 1:
    sys.exit('需要与本实验匹配的八线程构建')
src = src.replace(marker, '#include "SelectionAudit.h"\n' + marker)
src = src.replace(loop, '    if (state->ith == 0) selection_audit(cgraph);\n' + loop)
(out/'audit.c').write_text(src)
flags = Path('.build/lib-iphonesimulator/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make')
args = []
for line in flags.read_text().splitlines():
    key, _, value = line.partition(' = ')
    if key in ('C_DEFINES','C_INCLUDES','C_FLAGS'):
        args.extend(shlex.split(value))
if not all(any(s in a for a in args) for s in ('iPhoneSimulator', '+i8mm')):
    sys.exit('需要使用带 I8MM 的模拟器编译参数')
subprocess.run(['xcrun','clang','-I',fold,'-I',depth,'-I','Scripts/Native/Fold','-I','Scripts/Native/Expand',
                '-I','Scripts/Native/Depth','-I','Tests',*args,'-DQWEN_EXTENDED_PAIR','-DQWEN_FOLD',
                '-c',out/'audit.c','-o',out/'audit.o'],check=True)
