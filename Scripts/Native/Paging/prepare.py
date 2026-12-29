"""Isolated simulator build. Keep the verified Fold/Selection objects intact."""
from pathlib import Path
import shlex
import subprocess
import sys

profile = sys.argv[1:2] == ['--profile']
team, fold, out = map(Path, sys.argv[2:] if profile else sys.argv[1:])
src = (fold/'ggml-cpu.c').read_text()
def replace(old, new):
    global src
    if src.count(old) != 1:
        sys.exit('预取补丁与当前 CPU 源码不符 ' + old)
    src = src.replace(old, new)
replace('struct qwen_expansion *expansion;', 'struct qwen_expansion *expansion;\n    struct qwen_pager *pager;')
replace('threadpool->expansion = NULL;', 'threadpool->expansion = NULL;\n        threadpool->pager = NULL;')
replace('#include "ExpandCache.h"', '#include "ExpandCache.h"\n#include "ReadAhead.h"')
replace('    atomic_store_explicit(&pool->qwen_multi, on,', '    qp_enable(pool, on);\n    atomic_store_explicit(&pool->qwen_multi, on,')
replace('    qwen_expand_release(threadpool);', '    qp_stop(threadpool);\n    qwen_expand_release(threadpool);')
replace('    // Kick all threads to start the new graph', '''    qp_start(threadpool->pager, cgraph, cplan);
    // Kick all threads to start the new graph''')
replace('        const int n_fused = ggml_cpu_try_fuse_ops(', '''        if (state->ith == 0 && tp->pager && tp->pager->enabled)
            qp_node(tp->pager, node_n, node);
        const int n_fused = ggml_cpu_try_fuse_ops(''')
replace('    enum ggml_status ret = threadpool->ec;', '''    enum ggml_status ret = threadpool->ec;
    qp_end(threadpool->pager, ret);''')
if profile:
    import runpy
    src = runpy.run_path('Tests/TracePaging.py')['instrument'](src)
(out/'ggml-cpu.c').write_text(src)
flags = Path('.build/lib-iphonesimulator/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make')
args = []
for line in flags.read_text().splitlines():
    key, _, value = line.partition(' = ')
    if key in ('C_DEFINES', 'C_INCLUDES', 'C_FLAGS'):
        args += shlex.split(value)
if not all(any(tag in arg for arg in args) for tag in ('iPhoneSimulator', '+i8mm')):
    sys.exit('需要适配 I8MM 的 iOS 模拟器')
cmd = ['xcrun', 'clang', '-I', fold, '-I', team, '-I', 'Scripts/Native/Paging',
       '-I', 'Scripts/Native/Expand', '-I', 'Scripts/Native/Depth', '-I', 'Tests',
       '-I', 'Scripts/Native/Fold', *args, '-DQWEN_EXTENDED_PAIR', '-DQWEN_FOLD',
       '-DQWEN_PAGING_DEFAULT="off"', '-c', out/'ggml-cpu.c', '-o', out/'cpu.o']
subprocess.run(cmd, check=True)
